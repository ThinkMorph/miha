"""CPU regression of the HR-Bench 4K / 8K evaluation (tasks hrbench_4k, hrbench_8k; tool_server/hrbench_eval.py).

ThinkMorph-Pro evaluates HR-Bench with VLMEvalKit's HRBenchDataset; hrbench_eval ports its question layout, its
rule-based letter matching and report_acc_hrbench, without the judge model (an answer no rule resolves is Z).
MatchingTest, ReportTest, EvaluateTest and PromptTest pin that port; PoolTest, SupervisorTest and PoolNodeTest the
launch path; LocalCopyTest reads hr_bench_{4k,8k}.parquet when a local copy exists. No model is loaded.
"""
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts.tests.test_unlimited_tool_calls import ROOT

for root in (ROOT / "AdaReasoner", ROOT / "AdaReasoner/tool_server", ROOT / "ThinkMorph"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from tool_server import hrbench_eval  # noqa: E402
from tool_server.tf_eval.utils import route_prompts  # noqa: E402

SUPERVISOR = ROOT / "scripts/run_adaeval_visual_search_sharded.py"
POOL = ROOT / "scripts/run_adaeval_vstar_pool.py"
POOL_NODE = ROOT / "ThinkMorph/scripts/eval_pool_node.sh"
SNAPSHOT = (Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
            / f"hub/datasets--DreamMr--HR-Bench/snapshots/{hrbench_eval.REVISION}")
COPIES = {split: Path(os.environ.get(f"ADAEVAL_HRBENCH_{split.upper()}_DATASET",
                                     SNAPSHOT / f"hr_bench_{split}.parquet")) for split in ("4k", "8k")}
CHOICES = {"A": "red", "B": "blue", "C": "green", "D": "yellow"}


class MatchingTest(unittest.TestCase):
    def test_rules(self):
        cases = {
            "": ("Z", "no_output"),
            "[ThinkMorphInterleaved] OOM on this row": ("Z", "no_output"),
            "<think>x</think><answer>B</answer>": ("B", "after_think"),
            "<think>a</think>Final answer: **C**": ("C", "after_think"),
            "<think>a</think>B<think>maybe A": ("B", "after_think"),  # an unclosed later <think> is not read
            "<answer>C</answer>": ("C", "answer_tag"),
            "\\boxed{D}": ("D", "answer_tag"),
            "<answer>A or B</answer>": ("Z", "unmatched"),  # names two options: Pro asks its judge
            "The answer is B.": ("B", "can_infer"),
            "blue": ("B", "can_infer"),
            "<think>hmm": ("Z", "unmatched"),  # reasoning only: can_infer is not tried
        }
        for prediction, expected in cases.items():
            with self.subTest(prediction):
                self.assertEqual(hrbench_eval.extract_option(prediction, CHOICES), expected)

    def test_letter_must_be_an_option(self):
        self.assertEqual(hrbench_eval.extract_option("<answer>C</answer>", {"A": "red", "B": "blue"}),
                         ("Z", "unmatched"))

    def test_choices_are_not_modified(self):
        choices = {"A": "Red", "B": "Blue"}
        self.assertEqual(hrbench_eval.extract_option("red", choices), ("A", "can_infer"))
        self.assertEqual(choices, {"A": "Red", "B": "Blue"})


class ReportTest(unittest.TestCase):
    def test_average_over_cycles(self):
        rows = [{"cycle_category": cycle, "category": category, "score": score} for cycle, category, score in [
            (0, "x", 1), (0, "x", 0), (0, "y", 1), (1, "x", 1), (1, "y", 0), (1, "y", 0), (1, "y", 0)]]
        table = hrbench_eval.report(rows)
        self.assertEqual([(r["cycle"], r["type"]) for r in table[:3]], [(0, "all"), (0, "x"), (0, "y")])
        average = {r["type"]: r["accuracy"] for r in table if r["cycle"] == "Average"}
        self.assertEqual(list(average), ["all", "x", "y"])
        self.assertAlmostEqual(average["all"], 11 / 24)  # (2/3 + 1/4) / 2, not the pooled 3/7
        self.assertAlmostEqual(average["x"], 0.75)
        self.assertAlmostEqual(average["y"], 0.5)


class EvaluateTest(unittest.TestCase):
    def test_scores(self):
        meta = [{"idx": f"q{i}", "index": i, "image": b"jpeg", "answer": "B", "options": dict(CHOICES),
                 "category": "single", "cycle_category": i % 4} for i in range(6)]
        payloads = {
            "q0": {"model_response": ["<think>a</think><tool_call>crop</tool_call>", "<answer>B</answer>"],
                   "final_answer": "B"},
            "q1": {"model_response": ["<answer>A</answer>"], "final_answer": "A"},
            "q2": {"model_response": ["<answer>B</answer>"], "final_answer": "GENERATION_ERROR"},
            "q4": {"model_response": ["I think it is blue"], "final_answer": "I think it is blue"},
            "q5": {"model_response": ["<think>still thinking"], "final_answer": "<think>still thinking"},
        }  # q3 has no result
        results = [{"idx": idx, "results": payload} for idx, payload in payloads.items()]
        metrics = hrbench_eval.evaluate(results, meta)
        self.assertEqual([log["score"] for log in metrics["compare_logs"]], [1, 0, 0, 0, 1, 0])
        self.assertEqual(metrics["rules"], {"answer_tag": 2, "can_infer": 1, "no_output": 2, "unmatched": 1})
        self.assertEqual(metrics["unmatched"], 1)
        self.assertEqual((metrics["correct"], metrics["total"]), (2, 6))
        self.assertAlmostEqual(metrics["overall_accuracy"], 0.25)  # cycles 1.0, 0, 0, 0
        self.assertEqual(metrics["category_res"], {"single": 0.25})
        self.assertNotIn("image", metrics["meta_data"]["q0"])
        self.assertEqual(metrics["compare_logs"][0]["pred"], "B")


class PromptTest(unittest.TestCase):
    def test_vlmevalkit_layout(self):
        self.assertEqual(route_prompts.vlmevalkit_mcq_prompt("Q?", {"A": "x", "B": "y"}),
                         "Question: Q?\nOptions:\nA. x\nB. y\n"
                         "Please select the correct answer from the options above. \n")


class PoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("hrbench_pool_under_test", POOL)
        cls.pool = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.pool  # dataclasses resolve annotations through sys.modules
        spec.loader.exec_module(cls.pool)

    def test_one_task_per_run(self):
        for task in ("vstar", "hrbench_4k", "hrbench_8k"):
            args = SimpleNamespace(tool_prompt_protocol="four_mode_0917", tasks=[task])
            self.assertEqual(self.pool.pool_task(args), task)
        with self.assertRaisesRegex(ValueError, "evaluates --tasks vstar or hrbench_4k or hrbench_8k"):
            self.pool.pool_task(SimpleNamespace(tool_prompt_protocol="four_mode_0917",
                                                tasks=["hrbench_4k", "hrbench_8k"]))


class SupervisorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("visual_search_sharded_hrbench", SUPERVISOR)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_shard_config_and_manifest(self):
        for task in ("hrbench_4k", "hrbench_8k"):
            with self.subTest(task):
                args = self.module.parse_args([
                    "--mode", "unified", "--output-root", "/tmp/hrbench-test", "--tasks", task,
                    "--tool-prompt-protocol", "four_mode_0917", "--tool-selection", "Crop",
                    "--crop-coordinate-mode", "relative_0_1", "--checkpoint", "/tmp/x"])
                cfg = self.module.build_shard_config(args, 0, Path("/tmp/hrbench-test/shard_0"))
                self.assertEqual(cfg["task_args"]["task_name"], task)
                self.assertEqual(cfg["model_args"]["model_args"]["tool_prompt_protocol"], "four_mode_0917")
                self.assertTrue(cfg["model_args"]["model_args"]["enable_image_generation"])
                var = f"ADAEVAL_HRBENCH_{task[-2:].upper()}_DATASET"
                with unittest.mock.patch.dict(os.environ, {var: "/data/copy.parquet"}):
                    self.assertEqual(self.module.depth_manifest(args), {f"{task}_dataset": "/data/copy.parquet"})


class PoolNodeTest(unittest.TestCase):
    def run_pool(self, tmp, task, **extra):
        plan = Path(tmp) / "plan.json"
        plan.write_text("{}")
        env = dict(os.environ, PASSK_CODE_ROOT=str(ROOT), PASSK_PLAN=str(plan), PASSK_LOG_DIR=tmp,
                   PASSK_BASE_MODEL=tmp, PASSK_PYTHON_BIN=sys.executable, PASSK_TASK=task)
        env.pop("ADAEVAL_HRBENCH_4K_DATASET", None)
        env.pop("ADAEVAL_HRBENCH_8K_DATASET", None)
        env.update(extra)
        return subprocess.run(["bash", str(POOL_NODE)], env=env, capture_output=True, text=True)

    def test_missing_copy(self):
        subprocess.run(["bash", "-n", str(POOL_NODE)], check=True)
        self.assertIn(hrbench_eval.REVISION, POOL_NODE.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            named = self.run_pool(tmp, "hrbench_4k", ADAEVAL_HRBENCH_4K_DATASET=str(Path(tmp) / "none.parquet"))
            cached = self.run_pool(tmp, "hrbench_8k", HF_HOME=tmp)
        self.assertEqual(named.returncode, 2)
        self.assertIn("Missing HR-Bench 4k copy", named.stderr)
        self.assertEqual(cached.returncode, 2)
        self.assertIn(f"{tmp}/hub/datasets--DreamMr--HR-Bench/snapshots/{hrbench_eval.REVISION}/hr_bench_8k.parquet",
                      cached.stderr)


class LocalCopyTest(unittest.TestCase):
    def check(self, split, images):
        meta = hrbench_eval.load(split, str(COPIES[split]))
        self.assertEqual(len(meta), 800)
        self.assertEqual(len({m["idx"] for m in meta}), 800)
        self.assertEqual([m["index"] for m in meta], sorted(m["index"] for m in meta))
        self.assertTrue(all(m["image"][:2] == b"\xff\xd8" for m in meta))
        self.assertEqual(len({id(m["image"]) for m in meta}), images)  # each image is held once
        self.assertTrue(all(m["cycle_category"] == m["index"] % 4 for m in meta))
        self.assertTrue(all(m["answer"] in m["options"] for m in meta))
        self.assertEqual(Counter(m["cycle_category"] for m in meta), {0: 200, 1: 200, 2: 200, 3: 200})
        metrics = hrbench_eval.evaluate([], meta)
        self.assertEqual((metrics["total"], metrics["rules"]), (800, {"no_output": 800}))

    @unittest.skipUnless(COPIES["4k"].is_file(), "no local hr_bench_4k.parquet")
    def test_4k(self):
        self.check("4k", 177)

    @unittest.skipUnless(COPIES["8k"].is_file(), "no local hr_bench_8k.parquet")
    def test_8k(self):
        self.check("8k", 151)


if __name__ == "__main__":
    unittest.main()
