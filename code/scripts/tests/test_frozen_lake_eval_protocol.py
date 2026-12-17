"""CPU regression of the Frozen Lake 10-01 evaluation surface.

Checks that AdaEval-VSP reaches a frozen_lake_sft_1001 checkpoint in the form it
was trained on (system prompt, question text, tool observations), and the
strict scoring of its answers. No model or tool worker is started.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.tests.test_tool_only_protocol import parser_class, production_class
from scripts.tests.test_unlimited_tool_calls import ROOT, control_classes

for root in (ROOT / "AdaReasoner", ROOT / "AdaReasoner/tool_server", ROOT / "ThinkMorph"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

import prompt_protocol  # noqa: E402
from tool_server.tf_eval.tasks.vsp import task as vsp  # noqa: E402
from tool_server.tf_eval.utils import route_prompts  # noqa: E402

DATA = ROOT / "data/unified/frozen_lake/frozen_lake_sft_1001"
SYNTH = Path("/path/to/workspace/mllm/data_generation")
BUILD = SYNTH / "frozen_lake"
ADAEVAL_VSP = SYNTH / "runs/frozen_lake_1001/sources/AdaReasoner__AdaEval-VSP"
SUPERVISOR = ROOT / "scripts/run_adaeval_visual_search_sharded.py"

# Verbatim environment segments of frozen_lake_sft_1001 rows.
TRAINED_POINT = ('<tool_result>{"id":"call_001","name":"Point","status":"success","points":'
                 '[{"x":160.0,"y":160.0}],"image_dimensions_pixels":{"width":256,"height":256},'
                 '"error_code":0}</tool_result>')
TRAINED_EMPTY_POINT = ('<tool_result>{"id":"call_003","name":"Point","status":"success","points":[],'
                       '"message":"No valid points detected in the response.",'
                       '"image_dimensions_pixels":{"width":256,"height":256},"error_code":0}</tool_result>')
TRAINED_DRAW = ('<tool_result>{"id":"call_004","name":"Draw2DPath","status":"success",'
                '"message":"Path drawn successfully","error_code":0}</tool_result>')


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SystemPromptTest(unittest.TestCase):
    def test_prompt_is_the_training_system_text(self):
        prompt = prompt_protocol.build_frozen_lake_1001_prompt()
        self.assertEqual(prompt.encode(), (DATA / "system_prompt.txt").read_bytes())
        for parquet in sorted(DATA.glob("*/*/*.parquet")):
            import pyarrow.parquet as pq
            stored = pq.ParquetFile(parquet).schema_arrow.metadata[b"system_prompt_sha256"].decode()
            self.assertEqual(stored, prompt_protocol.FROZEN_LAKE_1001_PROMPT_SHA256, parquet)

    def test_changed_prompt_file_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / "system_prompt.txt"
            changed.write_bytes((DATA / "system_prompt.txt").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                prompt_protocol.build_frozen_lake_1001_prompt(changed)


class QuestionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.common = load_by_path("frozen_lake_common", BUILD / "common.py")
        env = {"ADAEVAL_VSP_DATASET": str(ADAEVAL_VSP), "ADAEVAL_VSP_QUESTION_FORMAT": "neutral"}
        with mock.patch.dict(os.environ, env):
            cls.meta = vsp.load_data_function()

    def test_neutral_questions_are_the_training_questions(self):
        self.assertEqual(len(self.meta), 1100)
        for item in self.meta:
            if item["task_type"] == "navigation":
                expected = self.common.nav_question()
            else:
                actions = item["original_text"].rsplit("The action sequence is:\n\n", 1)[1].strip()
                expected = self.common.verify_question(actions)
            self.assertEqual(item["text"], expected, item["idx"])
            self.assertNotIn("\\boxed", item["text"])
            self.assertIn("\\boxed", item["original_text"])

    def test_original_format_is_the_default_and_unchanged(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ADAEVAL_VSP_QUESTION_FORMAT", None)
            self.assertEqual(vsp.question_format(), "original")
        with mock.patch.dict(os.environ, {"ADAEVAL_VSP_QUESTION_FORMAT": "boxed"}):
            with self.assertRaises(ValueError):
                vsp.question_format()

    def test_reworded_upstream_question_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly once"):
            vsp.neutral_question("Answer in \\boxed{}.", "navigation")

    def test_shortest_paths_score_under_every_rule(self):
        # AdaEval ships no reference path (astar_path is empty); a BFS shortest
        # path stays on the map and avoids holes, so both rules must accept it.
        def shortest(rows):
            start = next((r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "S")
            paths, frontier = {start: []}, [start]
            for r, c in frontier:
                if rows[r][c] == "G":
                    return paths[(r, c)]
                for move, (dr, dc) in vsp.MOVES.items():
                    nxt = (r + dr, c + dc)
                    if (0 <= nxt[0] < len(rows) and 0 <= nxt[1] < len(rows[0])
                            and rows[nxt[0]][nxt[1]] != "H" and nxt not in paths):
                        paths[nxt] = paths[(r, c)] + [move]
                        frontier.append(nxt)
            return None
        navigation = [item for item in self.meta if item["task_type"] == "navigation"]
        self.assertEqual(len(navigation), 600)
        for item in navigation:
            moves = shortest(item["map_text_list"])
            self.assertIsNotNone(moves, item["idx"])
            self.assertEqual(vsp.simulate_frozen_lake(moves, item["map_text_list"])[0], 1, item["idx"])
            self.assertEqual(vsp.thinkmorph_rule(moves, item["map_text_list"]), 1, item["idx"])


class AdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Adapter = production_class(
            ROOT / "AdaReasoner/tool_server/tf_eval/models/thinkmorph_bagel.py",
            "ThinkMorphBagel",
            {"set_tool_system_prompt", "format_tool_observation", "final_answer_only_prompt",
             "generate_conversation_fn", "append_conversation_fn"},
        )
        cls.Adapter.final_answer_only_prompt.__globals__[
            "build_free_form_final_answer_prompt"
        ] = route_prompts.final_answer_only_prompt_free_form

    def setUp(self):
        self.adapter = self.Adapter()
        self.adapter.tool_prompt_protocol = "frozen_lake_1001"
        self.adapter.enable_image_generation = True
        self.adapter.set_tool_system_prompt({"Point": "", "Draw2DPath": ""}, ["Point", "Draw2DPath"])

    def test_system_prompt_and_tool_surface(self):
        self.assertEqual(self.adapter.system_prompt.encode(), (DATA / "system_prompt.txt").read_bytes())
        with self.assertRaisesRegex(ValueError, "frozen into its text"):
            self.adapter.set_tool_system_prompt({"Crop": ""}, ["Crop"])

    def test_observations_match_training_bytes(self):
        def cfg(call_id, name):
            return [{"API_name": name, "call_id": call_id}]
        point = {"tool_response_from": "Point", "status": "success", "points": [{"x": 160.0, "y": 160.0}],
                 "image_dimensions_pixels": {"width": 256, "height": 256}, "error_code": 0}
        empty = {"tool_response_from": "Point", "status": "success", "points": [],
                 "message": "No valid points detected in the response.",
                 "image_dimensions_pixels": {"width": 256, "height": 256}, "error_code": 0}
        draw = {"status": "success", "message": "Path drawn successfully", "error_code": 0}
        render = self.adapter.format_tool_observation
        self.assertEqual(render(cfg("call_001", "Point"), point), TRAINED_POINT)
        self.assertEqual(render(cfg("call_003", "Point"), empty), TRAINED_EMPTY_POINT)
        self.assertEqual(render(cfg("call_004", "Draw2DPath"), draw), TRAINED_DRAW)
        self.adapter.tool_prompt_protocol = "unified"
        self.assertTrue(render(cfg("call_004", "Draw2DPath"), draw).endswith("</tool_result>\n"))

    def test_forced_final_turn_does_not_ask_for_an_option_letter(self):
        text = self.adapter.final_answer_only_prompt()
        self.assertIn("<answer>...</answer>", text)
        self.assertNotIn("option letter", text)

    def test_boxed_question_is_refused(self):
        with self.assertRaisesRegex(ValueError, "QUESTION_FORMAT=neutral"):
            self.adapter.generate_conversation_fn("formatted as \\boxed{L,R,U,D}.", ["img"])
        conversation = self.adapter.generate_conversation_fn("Answer with Yes or No.", ["img"])
        self.assertEqual([s["type"] for s in conversation], ["text", "image", "text"])

    def test_point_observation_reaches_conversation_as_trained(self):
        # Production parser, executor and observation path; only the Molmo
        # worker is replaced by its recorded response.
        controller = parser_class()()
        _, Item, _ = control_classes()
        raw = ('<think>Locate the elf.</think>\n<tool_call>{"id":"call_001","name":"Point",'
               '"arguments":{"image":"img_1","description":"Elf"}}</tool_call>')
        item = Item(max_rounds=12, current_round=1, status="processing", model_response=[raw],
                    image_history={"img_1": "maze"}, meta_data={"idx": "t", "text": "Q"},
                    conversation=[])
        controller.model_mode = "general"
        controller.available_models = ["Point", "Draw2DPath"]
        controller.image_keys = ["image"]
        controller.tp_model = self.adapter
        controller.manager = SimpleNamespace(get_current_batch=lambda: [item])
        controller.append_conversation_fn = self.adapter.append_conversation_fn
        controller.tool_manager = SimpleNamespace(call_tool=lambda name, params: {
            "tool_response_from": "Point", "status": "success", "points": [{"x": 160.0, "y": 160.0}],
            "edited_image": "starred", "image_dimensions_pixels": {"width": 256, "height": 256},
            "error_code": 0, "tool_reward": 1.0})
        controller.batch_parse_tool_config()
        controller.batch_get_tool_response()
        controller.batch_tool_response_to_next_round_input()
        self.assertEqual(item.conversation, [
            {"role": "user", "type": "text", "content": TRAINED_POINT},
            {"role": "user", "type": "image", "content": "starred"},
        ])
        self.assertEqual(list(item.image_history), ["img_1", "img_2"])


class StrictScoreTest(unittest.TestCase):
    MAP = ["SFF", "FHF", "FFG"]

    def meta(self, idx, task_type, answer):
        return {"idx": idx, "task_type": task_type, "level": 3, "answer": answer,
                "map_text_list": self.MAP}

    def run_cases(self, cases):
        metas, results = [], []
        for idx, (task_type, answer, final) in enumerate(cases):
            metas.append(self.meta(str(idx), task_type, answer))
            if final is None:
                continue
            manager = control_classes()[0](batch_size=1, max_rounds=12)
            results.append({"idx": str(idx), "results": {
                "model_response": ["<think>x</think>", final], "tool_cfg": [],
                "final_answer": manager.extract_final_answer(final, "vsp")}})
        return vsp.evaluate_function(results, metas)

    def test_strict_needs_one_parseable_answer_tag(self):
        logs = self.run_cases([
            ("navigation", "R,R,D,D", "<think>ok</think><answer>R,R,D,D</answer>"),  # 0 both
            ("navigation", "R,R,D,D", "R,R,D,D"),                                      # 1 no tag
            ("navigation", "R,R,D,D", "<answer>The path is R,R,D,D</answer>"),         # 2 prose; official drops the first R
            ("navigation", "R,R,D,D", "<answer>R, R, D, D</answer>"),                  # 3 spaces ok
            ("navigation", "R,R,D,D", "<answer>R</answer><answer>R,R,D,D</answer>"),   # 4 two tags
            ("verify", "Y", "<answer>Yes</answer>"),                                   # 5
            ("verify", "Y", "<answer>yes, it is safe</answer>"),                       # 6 prose
            ("verify", "N", "<response>GENERATION_ERROR</response>"),                  # 7
            ("verify", "N", None),                                                     # 8 missing
        ])["compare_logs"]
        self.assertEqual([log["strict"] for log in logs], [1, 0, 0, 1, 0, 1, 0, 0, 0])
        self.assertEqual([log["score"] for log in logs], [1, 1, 0, 1, 1, 1, 1, 0, 0])

    def test_edge_and_goal_rules(self):
        result = self.run_cases([
            ("navigation", "R,R,D,D", "<answer>U,R,R,D,D</answer>"),  # bumps the top edge
            ("navigation", "R,R,D,D", "<answer>R,R,D,D,L</answer>"),  # passes the goal
            ("navigation", "R,R,D,D", "<answer>D,R</answer>"),        # hole
        ])
        logs = result["compare_logs"]
        self.assertEqual([log["strict"] for log in logs], [1, 1, 0])
        self.assertEqual([log["thinkmorph_rule"] for log in logs], [0, 0, 0])
        self.assertEqual(result["navigation_thinkmorph_rule"]["overall"], {"correct": 0, "total": 3, "accuracy": 0.0})
        self.assertEqual(result["task_results"]["navigation"]["strict_correct"], 2)
        self.assertAlmostEqual(result["strict_overall_accuracy"], 2 / 3)


class SupervisorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_by_path("visual_search_sharded_fl", SUPERVISOR)

    def args(self, *extra):
        return ["--mode", "unified", "--output-root", "/tmp/fl-test", "--tasks", "vsp",
                "--tool-prompt-protocol", "frozen_lake_1001", "--tool-selection", "Point,Draw2DPath",
                "--required-online-tools", "Point", "--checkpoint", "/tmp/x", *extra]

    def test_valid_configuration(self):
        with mock.patch.dict(os.environ, {"ADAEVAL_VSP_QUESTION_FORMAT": "neutral"}):
            args = self.module.parse_args(self.args())
        cfg = self.module.build_shard_config(args, 0, Path("/tmp/fl-test/shard_0"))
        self.assertEqual(cfg["model_args"]["model_args"]["tool_prompt_protocol"], "frozen_lake_1001")
        self.assertTrue(cfg["model_args"]["model_args"]["enable_image_generation"])
        self.assertEqual(cfg["task_args"]["tool_selection"], "Point,Draw2DPath")

    def test_guards(self):
        bad = {
            "question format": ([], {}),
            "tools": (["--tool-selection", "Point"], {"ADAEVAL_VSP_QUESTION_FORMAT": "neutral"}),
            "online Point": (["--required-online-tools", "OCR"], {"ADAEVAL_VSP_QUESTION_FORMAT": "neutral"}),
            "task": (["--tasks", "vstar"], {"ADAEVAL_VSP_QUESTION_FORMAT": "neutral"}),
        }
        for name, (extra, env) in bad.items():
            with self.subTest(name), mock.patch.dict(os.environ, env, clear=False):
                if not env:
                    os.environ.pop("ADAEVAL_VSP_QUESTION_FORMAT", None)
                with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                    self.module.parse_args(self.args(*extra))


if __name__ == "__main__":
    unittest.main()
