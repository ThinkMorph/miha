import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from PIL import Image

from tool_server.tf_eval.tasks.base_dataset.base_evaluation_dataset import BaseEvalDataset
from tool_server.tf_eval.tests.test_thinkmorph_batched_generation import _adapter, _StochasticInferencer
from tool_server.tf_eval.tool_inferencer.base_inferencer import BaseToolInferencer
from tool_server.tf_eval.utils.route_retry import ROUTES, RouteRetry, trajectory_route

CODE_ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location(
    "visual_search_sharded_retry", CODE_ROOT / "scripts/run_adaeval_visual_search_sharded.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)

CALL = '{"name": "Crop", "arguments": {"image": "img_1", "coordinates": [0, 0, 0.5, 0.5]}}'
TEXTS = {
    "direct": "<answer>A</answer>",
    "text": "<think>look</think><answer>B</answer>",
    "tool": f"<think>zoom</think>\n<tool_call>{CALL}</tool_call>",
    "image": "<think>draw</think><image_start>",
    "done": "<think>so</think><answer>C</answer>",
    "idle": "<think>hm</think>",
    "capped": "<think>on and on",
    "runaway": "<think>drifting",
}


class _Tokenizer:
    @staticmethod
    def encode(text, add_special_tokens=False):
        return [sum(map(ord, text))]


class _Inferencer(_StochasticInferencer):
    tokenizer = _Tokenizer()
    new_token_ids = {"bos_token_id": 0}

    def __init__(self, script):
        super().__init__(script)
        self.draws = []
        self.bans = []

    @staticmethod
    def forbidden_strings(strings):
        return ("ban", tuple(strings))

    @staticmethod
    def required_openings(openings):
        return ("required", tuple(openings))

    def gen_text(self, context, **kwargs):
        self.bans.append(kwargs.get("forbidden_text_sequences"))
        return super().gen_text(context, **kwargs)

    def reply(self, context, generator=None):
        question = [event[1] for event in context["events"] if event[0] == "text"][1]
        kind = self.script[question].pop(0)
        self.draws.append((question, kind, torch.rand(1, generator=generator).item()))
        return TEXTS[kind], {"capped": "length", "runaway": "runaway"}.get(kind, "eos")


class _Tools:
    def __init__(self, failures=0):
        self.calls, self.failures = 0, failures

    def call_tool(self, name, params):
        self.calls += 1
        if self.calls <= self.failures:
            return {"status": "failed", "text": "no"}
        return {"status": "success", "text": "ok"}


def _evaluate(results, meta_data):
    answers = {item["idx"]: item["answer"] for item in meta_data}
    assert len(results) == len(meta_data)
    logs = [{"idx": r["idx"], "score": int(r["results"]["final_answer"] == answers[r["idx"]])} for r in results]
    return {"overall_accuracy": sum(log["score"] for log in logs) / len(logs), "compare_logs": logs,
            "results": results}


def _data(script):
    return [{"idx": q, "text": q, "answer": "C", "images": [Image.new("RGB", (64, 64), "black")]} for q in script]


def _decode(script, root, routes=ROUTES, attempts=32, batched=False, redraws=0, abandon=False, tools=None,
            batch_size=4, fallback=False):
    adapter = _adapter({}, batched, redraws=redraws, abandon=abandon)
    adapter.tool_prompt_protocol = "four_mode_0917"
    adapter.inferencer = _Inferencer(script)
    adapter.model = SimpleNamespace(eval=lambda: None)
    adapter.system_prompt = "system"
    adapter.retry_routes, adapter.retry_attempts, adapter.retry_fallback = routes, attempts, fallback
    adapter.forced_route_rule = "decision"
    shard = Path(root) / "shard_0"
    dataset = BaseEvalDataset(
        load_data_function=lambda: _data(script), getitem_function=lambda data, index: data[index],
        evaluate_function=_evaluate, task_config={"task_name": "toy"},
        task_args=SimpleNamespace(max_samples=None, shard_index=0, num_shards=1,
                                  resume_from_ckpt={"toy": str(shard / "toy.checkpoint.jsonl")},
                                  save_to_ckpt={"toy": str(shard / "toy.checkpoint.jsonl")},
                                  middle_images_save_dir={"toy": str(shard / "images")},
                                  tool_selection_dict=None, tool_selection=None),
        model_args=SimpleNamespace(model="thinkmorph_bagel"))
    harness = BaseToolInferencer(tp_model=adapter, batch_size=batch_size, max_rounds=6, rl_mode=True)
    harness.tool_manager = tools or _Tools()
    harness.available_models = ["Crop"]
    torch.manual_seed(5)
    harness.batch_inference(dataset)
    return {row["idx"]: row["results"] for row in dataset.results}, adapter.inferencer, harness.tool_manager


def _log(result):
    return [(entry["route"], entry["status"]) for entry in result["route_retry"]["attempts"]]


class RouteRetryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_each_attempt_fills_whichever_route_it_takes(self):
        for batched in (False, True):
            with self.subTest(batched=batched):
                script = {"q": ["tool", "done", "text", "image", "done", "direct"]}
                results, inferencer, _ = _decode(script, self.root / str(batched), batched=batched)
                retry = results["q"]["route_retry"]
                self.assertEqual(_log(results["q"]), [("tool_only", "kept"), ("text_only", "kept"),
                                                      ("image_editing", "kept"), ("answer_only", "kept")])
                self.assertEqual({r: e["attempt"] for r, e in retry["kept"].items()},
                                 {"tool_only": 0, "text_only": 1, "image_editing": 2, "answer_only": 3})
                self.assertEqual(retry["missing"], [])
                self.assertEqual(inferencer.script["q"], [])
                self.assertNotIn("results", retry["kept"]["tool_only"])
                self.assertEqual(retry["kept"]["text_only"]["results"]["model_response"], [TEXTS["text"]])

    def test_a_filled_route_stops_before_its_tool_or_image(self):
        for batched in (False, True):
            with self.subTest(batched=batched):
                script = {"q": ["tool", "done", "tool", "image", "done", "image", "text", "tool", "direct"]}
                results, inferencer, tools = _decode(script, self.root / str(batched), batched=batched)
                self.assertEqual(tools.calls, 1)
                self.assertEqual([entry["status"] for entry in results["q"]["route_retry"]["attempts"]],
                                 ["kept", "stopped", "kept", "stopped", "kept", "stopped", "kept"])
                self.assertEqual(inferencer.script["q"], [])

    def test_the_first_attempt_is_the_plain_decode(self):
        script = {"q": ["tool", "done", "text"], "p": ["text", "tool", "done"]}
        plain, plain_inferencer, _ = _decode({k: list(v) for k, v in script.items()}, self.root / "plain", routes=None)
        retried, inferencer, _ = _decode(script, self.root / "retry", routes=("text_only", "tool_only"))
        for question in plain:
            self.assertNotIn("route_retry", plain[question])
            self.assertEqual(plain[question]["model_response"], retried[question]["model_response"])
        first = {}
        for question, kind, draw in inferencer.draws:
            first.setdefault((question, kind), draw)
        for question, kind, draw in plain_inferencer.draws:
            self.assertEqual(first[question, kind], draw)

    def test_attempts_draw_from_their_own_streams(self):
        script = {"q": ["direct"] * 6}
        _, inferencer, _ = _decode(script, self.root, routes=("text_only",), attempts=6)
        self.assertEqual(len({draw for _, _, draw in inferencer.draws}), 6)

    def test_a_question_ends_when_its_attempts_are_spent(self):
        for batched in (False, True):
            with self.subTest(batched=batched):
                script = {"q": ["direct"] * 5, "p": ["text", "direct", "tool", "done"]}
                results, _, _ = _decode(script, self.root / str(batched), batched=batched, attempts=5,
                                        routes=("answer_only", "text_only", "tool_only"))
                self.assertEqual(_log(results["q"]), [("answer_only", "kept")] + [("answer_only", "stopped")] * 4)
                self.assertEqual(results["q"]["route_retry"]["missing"], ["text_only", "tool_only"])
                self.assertEqual(results["q"]["final_answer"], "A")
                self.assertEqual(results["p"]["route_retry"]["missing"], [])

    def test_a_switch_counts_for_the_route_it_starts_with(self):
        script = {"q": ["tool", "image", "done", "image", "tool", "done"]}
        results, _, _ = _decode(script, self.root, routes=("tool_only", "image_editing"))
        self.assertEqual(_log(results["q"]), [("tool_only", "kept"), ("image_editing", "kept")])

    def test_an_attempt_without_a_route_is_not_credited(self):
        script = {"q": ["runaway", "idle", "done", "text"]}
        results, _, _ = _decode(script, self.root, routes=("text_only",), abandon=True)
        self.assertEqual(_log(results["q"]), [(None, "finished"), (None, "finished"), ("text_only", "kept")])

    def test_round_redraws_stay_inside_an_attempt(self):
        script = {"q": ["direct", "capped", "text"]}
        results, _, _ = _decode(script, self.root, routes=("text_only",), redraws=2, abandon=True, attempts=2)
        self.assertEqual(_log(results["q"]), [("answer_only", "finished"), ("text_only", "kept")])

    def test_a_round_redrawn_after_a_failed_tool_counts_for_its_new_route(self):
        script = {"q": ["tool", "text", "tool", "done"]}
        results, _, tools = _decode(script, self.root, routes=("tool_only", "text_only"), redraws=2,
                                    tools=_Tools(failures=1))
        self.assertEqual(tools.calls, 2)
        self.assertEqual(_log(results["q"]), [("text_only", "kept"), ("tool_only", "kept")])

    def test_a_route_retries_cannot_find_is_masked_once(self):
        script = {"q": ["direct", "direct", "direct", "tool", "done", "text"]}
        results, inferencer, tools = _decode(script, self.root, routes=("answer_only", "tool_only", "text_only"),
                                             attempts=3, fallback=True)
        self.assertEqual(_log(results["q"]), [("answer_only", "kept"), ("answer_only", "stopped"),
                                              ("answer_only", "stopped"), ("tool_only", "forced"),
                                              ("text_only", "forced")])
        retry = results["q"]["route_retry"]
        self.assertEqual({r: e.get("forced", False) for r, e in retry["kept"].items()},
                         {"answer_only": False, "tool_only": True, "text_only": True})
        self.assertEqual(tools.calls, 1)
        bans = [call for call in inferencer.bans if call]
        self.assertEqual(len(bans), 3)
        self.assertIn("<image", bans[0][-1][1])
        self.assertIn("<tool", bans[2][-1][1])
        self.assertEqual(inferencer.bans[:3], [None, None, None])

    def test_a_masked_attempt_off_its_route_leaves_the_route_missing(self):
        script = {"q": ["direct", "direct", "text"]}
        results, _, _ = _decode(script, self.root, routes=("answer_only", "tool_only"), attempts=2, fallback=True)
        self.assertEqual(_log(results["q"]), [("answer_only", "kept"), ("answer_only", "stopped"),
                                              ("text_only", "forced_off_route")])
        self.assertEqual(results["q"]["route_retry"]["missing"], ["tool_only"])

    def test_without_fallback_nothing_is_masked(self):
        script = {"q": ["direct"] * 3}
        results, inferencer, _ = _decode(script, self.root, routes=("answer_only", "tool_only"), attempts=3)
        self.assertEqual(inferencer.bans, [None, None, None])
        self.assertEqual(results["q"]["route_retry"]["missing"], ["tool_only"])

    def test_merge_writes_one_result_set_per_route(self):
        script = {"q": ["tool", "done", "image", "done"], "p": ["text", "tool", "done", "text", "text"]}
        _decode(script, self.root, routes=("tool_only", "image_editing"), attempts=4)
        functions = {"load_data_function": lambda: _data(script), "evaluate_function": _evaluate}
        with mock.patch("tool_server.tf_eval.tasks.get_task_functions", return_value=functions):
            metrics = RUNNER.merge_task(self.root, "toy", 1, None)
        self.assertEqual(metrics["overall_accuracy"], 0.5)
        tool, image = metrics["routes"]["tool_only"], metrics["routes"]["image_editing"]
        self.assertEqual((tool["questions"], tool["found"], tool["overall_accuracy"]), (2, 2, 1.0))
        self.assertEqual(tool["mean_attempt"], 1.5)
        self.assertEqual((image["questions"], image["found"]), (2, 1))
        root = self.root / "routes/toy/image_editing"
        self.assertEqual((root / "missing_ids.txt").read_text().strip(), "p")
        rows = RUNNER.read_shard_results(root / "toy.checkpoint.jsonl", "toy")
        self.assertEqual([row["idx"] for row in rows], ["q"])
        self.assertEqual(trajectory_route(rows[0]["results"]["conversation"]), "image_editing")
        self.assertTrue((self.root / "shard_0/images/q/attempt_1/img_2.png").is_file())
        main = [row["results"] for row in RUNNER.read_shard_results(self.root / "toy.checkpoint.jsonl", "toy")]
        self.assertTrue(all("results" not in entry for row in main for entry in row["route_retry"]["kept"].values()))

    def test_finished_questions_are_not_decoded_again(self):
        _decode({"q": ["text"]}, self.root, routes=("text_only",))
        results, inferencer, _ = _decode({"q": [], "p": ["text"]}, self.root, routes=("text_only",))
        self.assertEqual({question for question, _, _ in inferencer.draws}, {"p"})
        self.assertEqual(set(results), {"q", "p"})

    def test_generation_errors_have_no_route(self):
        turns = [{"role": "user", "type": "text", "content": "q"},
                 {"role": "assistant", "type": "text", "content": "<response>GENERATION_ERROR</response>"}]
        self.assertIsNone(trajectory_route(turns, final_answer="GENERATION_ERROR"))

    def test_settings_are_checked(self):
        for routes in ((), ("tool",), ("tool_only", "tool_only")):
            with self.assertRaises(ValueError):
                RouteRetry(routes)
        with self.assertRaises(ValueError):
            RouteRetry(ROUTES, 0)


class RunnerOptionTests(unittest.TestCase):
    BASE = ["--mode", "unified", "--tool-prompt-protocol", "four_mode_0917"]
    SAMPLED = ["--do-sample", "--temperature", "1.0", "--sampling-seed", "20260924"]

    def parse(self, *extra):
        return RUNNER.parse_args([*self.BASE, "--output-root", "/tmp/unused", *extra])

    def test_options_reach_the_model(self):
        args = self.parse(*self.SAMPLED, "--retry-routes", "tool_only,image_editing")
        model_args = RUNNER.mode_model_args(args, Path("/tmp/unused"))
        self.assertEqual(model_args["retry_routes"], ["tool_only", "image_editing"])
        self.assertEqual(model_args["retry_attempts"], 32)
        self.assertNotIn("retry_routes", RUNNER.mode_model_args(self.parse(*self.SAMPLED), Path("/tmp/unused")))
        self.assertNotIn("retry_fallback", model_args)
        args = self.parse(*self.SAMPLED, "--retry-routes", "tool_only", "--retry-fallback",
                          "--forced-route-rule", "jigsaw_1027")
        model_args = RUNNER.mode_model_args(args, Path("/tmp/unused"))
        self.assertEqual((model_args["retry_fallback"], model_args["forced_route_rule"]), (True, "jigsaw_1027"))
        self.assertNotIn("forced_route", model_args)

    def test_bad_combinations_are_refused(self):
        for extra in (["--retry-routes", "tool_only"],
                      [*self.SAMPLED, "--retry-routes", "tool"],
                      [*self.SAMPLED, "--retry-routes", "tool_only", "--forced-route", "tool_only"],
                      [*self.SAMPLED, "--retry-routes", "tool_only", "--retry-attempts", "0"],
                      [*self.SAMPLED, "--retry-attempts", "4"],
                      [*self.SAMPLED, "--retry-fallback"]):
            with self.subTest(extra=extra), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                self.parse(*extra)


if __name__ == "__main__":
    unittest.main()
