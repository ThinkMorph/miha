"""CPU regression of the Uni-MMMU Jigsaw and Maze, TreeBench and CV-Bench 3D Depth evaluations (tasks unimmmu_jigsaw,
unimmmu_maze, treebench, cvbench_depth).

treebench_eval ports how ThinkMorph-Pro asks and scores TreeBench (VLMEvalKit's layout, extract_characters_regex,
evaluate_box_iou, get_dimension_rating). unimmmu_eval asks Uni-MMMU Jigsaw with Pro's task description in the Jigsaw
10-06 wording and scores it strictly, as BLINK Jigsaw is, and Uni-MMMU Maze with Pro's task description in the Frozen
Lake 10-01 wording, scored on the whole path as Pro does (plus the share of steps right) with the moves read by
AdaEval-VSP's strict rule; cvbench_depth asks CV-Bench's prompt in the AURORA Depth 10-13 wording and scores it as the
other depth tasks. QuestionTest, TreeBenchScoringTest, UniMMMUTest and CVBenchTest pin the questions, the scoring and
the loaders (on small files written here); PoolTest, SupervisorTest and PoolNodeTest the launch path; LocalCopyTest
reads the four datasets when local copies exist. No model is loaded.
"""
import base64
import contextlib
import importlib
import importlib.util
import io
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

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from tool_server import aurora_depth_eval, treebench_eval, unimmmu_eval  # noqa: E402
from tool_server.tf_eval.tasks.vsp import task as vsp  # noqa: E402
from tool_server.tf_eval.utils import route_prompts  # noqa: E402

cvbench_task = importlib.import_module("tool_server.tf_eval.tasks.cvbench_depth.task")
maze_task = importlib.import_module("tool_server.tf_eval.tasks.unimmmu_maze.task")

SUPERVISOR = ROOT / "scripts/run_adaeval_visual_search_sharded.py"
POOL = ROOT / "scripts/run_adaeval_vstar_pool.py"
POOL_NODE = ROOT / "ThinkMorph/scripts/eval_pool_node.sh"
HUB = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
SNAPSHOT_FILES = {
    "unimmmu_jigsaw": f"datasets--lmms-lab-eval--UniMMMU/snapshots/{unimmmu_eval.REVISION}/{unimmmu_eval.JIGSAW_FILE}",
    "unimmmu_maze": f"datasets--lmms-lab-eval--UniMMMU/snapshots/{unimmmu_eval.REVISION}/{unimmmu_eval.MAZE_FILE}",
    "treebench": f"datasets--HaochenWang--TreeBench/snapshots/{treebench_eval.REVISION}/{treebench_eval.FILENAME}",
    "cvbench_depth": f"datasets--nyu-visionx--CV-Bench/snapshots/{cvbench_task.REVISION}/test_3d.parquet",
}
DATASET_VARS = {"unimmmu_jigsaw": "ADAEVAL_UNIMMMU_JIGSAW_DATASET", "unimmmu_maze": "ADAEVAL_UNIMMMU_MAZE_DATASET",
                "treebench": "ADAEVAL_TREEBENCH_DATASET", "cvbench_depth": "ADAEVAL_CVBENCH_DATASET"}
COPIES = {task: Path(os.environ.get(DATASET_VARS[task], HUB / path)) for task, path in SNAPSHOT_FILES.items()}
FORMAT_SENTENCE = "Answer with the letter of your choice, for example A."  # the Jigsaw and Depth corpora's


class QuestionTest(unittest.TestCase):
    def test_treebench_layout(self):
        instruction = route_prompts.TREEBENCH_MCQ_INSTRUCTION
        self.assertEqual(route_prompts.vlmevalkit_mcq_prompt("Q?", {"A": "x", "B": "y"}, instruction),
                         "Question: Q?\nOptions:\nA. x\nB. y\nAnswer with the correct option's letter. \n")
        # The rows whose options are shown in the image: no options block, no format line, as in Pro.
        self.assertEqual(route_prompts.vlmevalkit_mcq_prompt("Q?", {}, instruction), "Question: Q?\n")

    def test_unimmmu_jigsaw(self):
        prompt = route_prompts.UNIMMMU_JIGSAW_PROMPT
        # lmms-eval's JIGSAW_PROMPT up to its output block, verbatim
        self.assertTrue(prompt.startswith(
            'You are given:\n(1) a 2x2 reference image with the bottom-right cell hidden\n'
            '(2) two candidate patches ("Candidate 0" and "Candidate 1")\n\n'
            'Compare which candidate correctly completes the puzzle based on seam continuity,\n'
            'color/texture gradient, structural alignment, and global semantics.\n\n'))
        # then the choices and format sentence laid out as the neutral BLINK Jigsaw question
        self.assertTrue(prompt.endswith(
            "global semantics.\n\nSelect from the following choices.\n\n(A) Candidate 0\n(B) Candidate 1\n"
            + FORMAT_SENTENCE))
        self.assertEqual(aurora_depth_eval.FORMAT_SENTENCE, FORMAT_SENTENCE)
        for word in ("FINAL_ANSWER_JSON", "analysis", "\\boxed", "directly", "<think>"):
            self.assertNotIn(word, prompt)

    def test_unimmmu_maze(self):
        prompt = route_prompts.UNIMMMU_MAZE_PROMPT
        # lmms-eval's MAZE_PROMPT up to its output block, verbatim
        self.assertTrue(prompt.startswith(
            "You are a maze solver.\n\nSemantics:\n- Black squares: walls (impassable)\n"
            "- White squares: path (walkable)\n- Blue dot: start position\n- Green frame: goal area\n\n"
            "Find the path from start to goal. Legal moves: up, down, left, right only.\n\n"))
        # then the move letters and the format sentence of the neutral AdaEval-VSP navigation question
        self.assertTrue(prompt.endswith(
            "only.\n\nWrite the moves up, down, left and right as U, D, L and R.\n"
            + vsp.BOXED_TO_NEUTRAL["navigation"][1]))
        for word in ("ANSWER_JSON", "\\boxed", "directly", "<think>", "Point", "Draw2DPath"):
            self.assertNotIn(word, prompt)


class TreeBenchScoringTest(unittest.TestCase):
    def test_extract_characters_regex(self):
        cases = {
            "B": "B",
            "(D)": "D",
            "The answer is C.": "C",
            "Clearly B": "C",  # the first capital A-E anywhere, as in Pro
            "e": "E",
            "f": "",
            "this reply runs past ten words and never names one of the option letters": "",
            "": "A",  # Pro's reading of an empty string; evaluate() rejects empty predictions first
        }
        for prediction, expected in cases.items():
            with self.subTest(prediction):
                self.assertEqual(treebench_eval.extract_characters_regex(prediction), expected)

    def test_box_iou(self):
        iou = treebench_eval.evaluate_box_iou
        self.assertEqual(iou("<box>[0,0,10,10]</box>", [[0, 0, 10, 10]]), 1.0)
        self.assertEqual(iou("<box>[0,0,10,10]</box>", [[0, 0, 10, 10], [20, 20, 30, 30]]), 0.5)
        self.assertAlmostEqual(iou("<box>[0,0,10,10]</box><box>[1,1,2,2]</box>", [[5, 0, 15, 10]]), 1 / 3)
        self.assertEqual(iou("no box", [[0, 0, 1, 1]]), 0)
        # Pro reads integer boxes without spaces only, with x1 < x2 and y1 < y2.
        self.assertEqual(iou("<box>[0, 0, 10, 10]</box><box>[10,0,0,10]</box><box>[0.5,0,9,9]</box>",
                             [[0, 0, 10, 10]]), 0)

    def test_evaluate(self):
        def row(idx, answer, category, options=None):
            return {"idx": idx, "index": int(idx[1:]), "image": b"jpeg", "answer": answer,
                    "options": {"A": "x", "B": "y", "C": "z"} if options is None else options,
                    "category": category, "target_instances": [[0, 0, 10, 10]]}

        meta = [row("t1", "B", "Perception/Attributes"), row("t2", "C", "Reasoning/Ordering"),
                row("t3", "A", "Perception/OCR", {}), row("t4", "A", "Reasoning/Ordering"),
                row("t5", "A", "Reasoning/Comparison")]
        payloads = {
            "t1": {"model_response": ["<think>it is <box>[0,0,10,10]</box></think><answer>b</answer>"],
                   "final_answer": "b"},
            "t2": {"model_response": ["<think>a</think><tool_call>crop</tool_call>", "The answer is C"],
                   "final_answer": "The answer is C"},
            "t3": {"model_response": [""], "final_answer": ""},
            "t4": {"model_response": ["<answer>A</answer>"], "final_answer": "GENERATION_ERROR"},
        }  # t5 has no result
        results = [{"idx": idx, "results": payload} for idx, payload in payloads.items()]
        metrics = treebench_eval.evaluate(results, meta)
        logs = metrics["compare_logs"]
        self.assertEqual([log["score"] for log in logs], [1, 1, 0, 0, 0])
        self.assertEqual([log["extracted"] for log in logs], ["B", "C", "", "", ""])
        self.assertEqual([log["iou"] for log in logs], [1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual((metrics["correct"], metrics["total"], metrics["rejected"]), (2, 5, 3))
        rating = metrics["treebench_rating"]
        self.assertEqual(list(rating), ["Overall", "Perception", "Reasoning", "mIoU"])
        self.assertAlmostEqual(metrics["overall_accuracy"], 0.4)  # pooled over rows
        self.assertAlmostEqual(metrics["miou"], 0.2)
        self.assertEqual(rating["Perception"]["Attributes"], 1.0)
        self.assertEqual(rating["Perception"]["OCR"], 0.0)
        self.assertEqual(rating["Reasoning"]["Ordering"], 0.5)
        self.assertEqual(rating["Reasoning"]["Spatial Containment"], 0)  # no rows
        self.assertNotIn("image", metrics["meta_data"]["t1"])
        self.assertEqual(logs[0]["pred"], "b")

    def test_load(self):
        image_a, image_b = b"\xff\xd8 first", b"\xff\xd8 second"
        rows = [
            {"index": 7, "image": base64.b64encode(image_b).decode(), "question": "Which one?", "answer": "B",
             "category": "Reasoning/Ordering", "target_instances": "[[1.0, 2.0, 3.0, 4.0]]", "A": "left", "B": "right"},
            {"index": 3, "image": base64.b64encode(image_a).decode(), "question": "What does it say?", "answer": "A",
             "category": "Perception/OCR", "target_instances": "[[0.5, 0.5, 2.5, 2.5]]", "A": None, "B": None},
            {"index": 5, "image": base64.b64encode(image_a).decode(), "question": "Which colour?", "answer": "A",
             "category": "Perception/Attributes", "target_instances": "[[0, 0, 1, 1], [2, 2, 3, 3]]", "A": "red",
             "B": "blue"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "TreeBench.tsv"
            pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
            meta = treebench_eval.load(str(path))
            first = treebench_eval.load(str(path), num_sample=1)
        self.assertEqual([m["idx"] for m in meta], ["treebench_3", "treebench_5", "treebench_7"])
        self.assertEqual([m["idx"] for m in first], ["treebench_3"])
        self.assertEqual(meta[0]["options"], {})
        self.assertEqual(meta[0]["text"], "Question: What does it say?\n")
        self.assertEqual(meta[1]["text"], "Question: Which colour?\nOptions:\nA. red\nB. blue\n"
                                          "Answer with the correct option's letter. \n")
        self.assertEqual(meta[1]["target_instances"], [[0, 0, 1, 1], [2, 2, 3, 3]])
        self.assertEqual((meta[0]["image"], meta[2]["image"]), (image_a, image_b))
        self.assertIs(meta[0]["image"], meta[1]["image"])  # the same image is held once


class UniMMMUTest(unittest.TestCase):
    def test_strict_letter(self):
        cases = {"A": "A", "(B)": "B", "\\boxed{A}": "A", "B.": "B", "Candidate 1": "B", "candidate 0.": "A",
                 "A or B": None, "The answer is A": None, "GENERATION_ERROR": None, None: None}
        for prediction, expected in cases.items():
            with self.subTest(prediction):
                self.assertEqual(unimmmu_eval.extract_letter_strict(prediction), expected)

    def test_evaluate(self):
        meta = [{"idx": f"u{i}", "images": [b"png"] * 3, "text": "q", "answer": answer, "category": "jigsaw",
                 "split": "test"} for i, answer in enumerate("ABA")]
        results = [{"idx": "u0", "results": {"final_answer": "A"}},
                   {"idx": "u1", "results": {"final_answer": "Candidate 0"}}]  # u2 has no result
        metrics = unimmmu_eval.evaluate(results, meta)
        self.assertEqual([log["score"] for log in metrics["compare_logs"]], [1, 0, 0])
        self.assertTrue(all(log["score"] == log["strict_score"] for log in metrics["compare_logs"]))
        self.assertAlmostEqual(metrics["strict_overall_accuracy"], 1 / 3)
        self.assertEqual(metrics["overall_accuracy"], metrics["strict_overall_accuracy"])
        self.assertNotIn("images", metrics["meta_data"]["u0"])

    def test_load(self):
        def image(name):
            return {"bytes": name.encode(), "path": f"{name}.png"}

        ids = ["ex_2", "ex_10", "ex_1"]
        table = pa.table({"id": ids, "ref_image": [image(f"ref {i}") for i in ids],
                          "cand0_image": [image(f"c0 {i}") for i in ids],
                          "cand1_image": [image(f"c1 {i}") for i in ids], "label": [1, 0, 1]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jigsaw.parquet"
            pq.write_table(table, path)
            meta = unimmmu_eval.load_jigsaw(str(path))
        self.assertEqual([m["idx"] for m in meta],
                         ["unimmmu_jigsaw_ex_1", "unimmmu_jigsaw_ex_10", "unimmmu_jigsaw_ex_2"])  # Pro's order, by id
        self.assertEqual([m["answer"] for m in meta], ["B", "A", "B"])
        self.assertEqual(meta[0]["images"], [b"ref ex_1", b"c0 ex_1", b"c1 ex_1"])
        self.assertTrue(all(m["text"] == route_prompts.UNIMMMU_JIGSAW_PROMPT for m in meta))

    def test_strict_moves(self):
        cases = {"<answer>R,D,D</answer>": ["R", "D", "D"],
                 "<think>U?</think><answer> R, D ,D </answer>": ["R", "D", "D"],
                 "<answer>\nR,\nD\n</answer>": ["R", "D"],  # a body over several lines (ANSWER_SPAN's DOTALL)
                 "<answer>r,d,d</answer>": None, "<answer>right,down</answer>": None, "<answer>RDD</answer>": None,
                 "<answer>R</answer><answer>D</answer>": None, "<answer>R,D": None, "R,D,D": None, "": None}
        for final, expected in cases.items():
            with self.subTest(final):
                result = {"model_response": ["<tool_call>x</tool_call>", final]}
                moves, message = unimmmu_eval.strict_moves(result)
                self.assertEqual(moves, expected)
                self.assertEqual(message is None, expected is not None)
                # AdaEval-VSP's navigation rule reaches the same verdict
                body, _ = vsp.strict_answer_body(result)
                self.assertEqual(body is not None and bool(vsp.STRICT_MOVES.fullmatch(body)), expected is not None)
        # only the final response counts
        self.assertEqual(unimmmu_eval.strict_moves({"model_response": ["<answer>R</answer>", "no answer"]})[0], None)
        self.assertEqual(unimmmu_eval.strict_moves(None), (None, "No final response"))
        # the same rule as AdaEval-VSP's, flags included
        for name in ("ANSWER_SPAN", "STRICT_MOVES"):
            ours, theirs = getattr(unimmmu_eval, name), getattr(vsp, name)
            self.assertEqual((ours.pattern, ours.flags), (theirs.pattern, theirs.flags), name)

    def test_evaluate_maze(self):
        meta = [{"idx": f"m{i}", "images": [b"png"], "text": "q", "answer": answer, "category": "maze",
                 "level": len(answer.split(",")), "split": "test"}
                for i, answer in enumerate(["R,D,D", "U,L", "D", "L,L,U,R", "R"])]
        responses = {"m0": ("<answer>R,D,D</answer>", "R,D,D"), "m1": ("<answer>U,R</answer>", "U,R"),
                     "m2": ("<answer>D,D</answer>", "D,D"), "m4": ("R", "R")}  # m3 has no result
        results = [{"idx": idx, "results": {"model_response": [response], "final_answer": final}}
                   for idx, (response, final) in responses.items()]
        metrics = unimmmu_eval.evaluate_maze(results, meta)
        logs = metrics["compare_logs"]
        self.assertEqual([log["score"] for log in logs], [1, 0, 0, 0, 0])
        self.assertEqual([log["frame_acc"] for log in logs], [1.0, 0.5, 1.0, 0.0, 0.0])
        self.assertEqual([log["strict_extracted"] for log in logs], ["R,D,D", "U,R", "D,D", None, None])
        self.assertEqual([log["pred"] for log in logs], ["R,D,D", "U,R", "D,D", None, "R"])
        self.assertEqual([log["strict_message"] for log in logs],
                         ["Correct", "Wrong moves", "Wrong moves", "No final response",
                          "Final response needs exactly one closed <answer>...</answer>"])
        self.assertTrue(all(log["score"] == log["strict_score"] for log in logs))
        self.assertAlmostEqual(metrics["maze_exact"], 0.2)
        self.assertEqual(metrics["strict_overall_accuracy"], metrics["maze_exact"])
        self.assertEqual(metrics["overall_accuracy"], metrics["maze_exact"])
        self.assertEqual(metrics["maze_frame_acc"], 0.5)
        self.assertEqual(metrics["level_summary"], {1: {"exact": 0.0, "frame_acc": 0.5, "total": 2},
                                                    2: {"exact": 0.0, "frame_acc": 0.5, "total": 1},
                                                    3: {"exact": 1.0, "frame_acc": 1.0, "total": 1},
                                                    4: {"exact": 0.0, "frame_acc": 0.0, "total": 1}})
        self.assertEqual(list(metrics["level_summary"]), [1, 2, 3, 4])
        self.assertNotIn("images", metrics["meta_data"]["m0"])

    def test_load_maze(self):
        ids = ["maze_2", "maze_10", "maze_1"]
        table = pa.table({"id": ids, "initial_image": [{"bytes": f"png {i}".encode(), "path": i} for i in ids],
                          "steps": ['["right", "down"]', '["up"]', '["left", "left", "down"]'], "n_steps": [2, 1, 3]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "maze.parquet"
            pq.write_table(table, path)
            meta = unimmmu_eval.load_maze(str(path))
            first = unimmmu_eval.load_maze(str(path), num_sample=1)
            with unittest.mock.patch.dict(os.environ, {"ADAEVAL_UNIMMMU_MAZE_DATASET": str(path)}):
                self.assertEqual(maze_task.load_data_function(), meta)
            pq.write_table(table.set_column(3, "n_steps", pa.array([2, 2, 3])), path)
            with self.assertRaisesRegex(ValueError, "maze_10: 1 steps, n_steps 2"):
                unimmmu_eval.load_maze(str(path))
        self.assertEqual([m["idx"] for m in meta],
                         ["unimmmu_maze_maze_1", "unimmmu_maze_maze_10", "unimmmu_maze_maze_2"])  # by id
        self.assertEqual([m["idx"] for m in first], ["unimmmu_maze_maze_1"])
        self.assertEqual([m["answer"] for m in meta], ["L,L,D", "U", "R,D"])
        self.assertEqual([m["level"] for m in meta], [3, 1, 2])
        self.assertEqual(meta[0]["images"], [b"png maze_1"])
        self.assertTrue(all(m["text"] == route_prompts.UNIMMMU_MAZE_PROMPT for m in meta))


class CVBenchTest(unittest.TestCase):
    def test_load(self):
        def row(idx, task, answer, source):
            return {"idx": idx, "task": task, "image": {"bytes": f"jpeg {idx}".encode(), "path": f"{idx}.jpg"},
                    "prompt": f"Which object is closer, {idx}?\n(A) lamp\n(B) chair", "answer": answer,
                    "source_dataset": source}

        rows = [row(9, "Depth", "(B)", "Omni3D_SUNRGBD"), row(1, "Distance", "(A)", "Omni3D_SUNRGBD"),
                row(4, "Depth", "(A)", "Omni3D_Hypersim")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_3d.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path)
            with unittest.mock.patch.dict(os.environ, {"ADAEVAL_CVBENCH_DATASET": str(path)}):
                meta = cvbench_task.load_data_function()
        self.assertEqual([m["idx"] for m in meta], ["cvbench_depth_4", "cvbench_depth_9"])
        self.assertEqual([m["answer"] for m in meta], ["A", "B"])
        self.assertEqual(meta[0]["text"], f"Which object is closer, 4?\n(A) lamp\n(B) chair\n{FORMAT_SENTENCE}")
        self.assertEqual(meta[0]["images"], [b"jpeg 4"])
        self.assertEqual((meta[0]["k"], meta[0]["category"]), (2, "Omni3D_Hypersim"))
        metrics = cvbench_task.evaluate_function([{"idx": "cvbench_depth_9", "results": {"final_answer": "(B)"}}], meta)
        self.assertEqual(metrics["strict_total_correct"], 1)
        self.assertEqual(set(metrics["strict_by_subset"]), {"points=2", "part=Omni3D_Hypersim", "part=Omni3D_SUNRGBD"})


class PoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("small_benchmarks_pool_under_test", POOL)
        cls.pool = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.pool  # dataclasses resolve annotations through sys.modules
        spec.loader.exec_module(cls.pool)

    def test_one_task_per_run(self):
        for protocol, task in (("four_mode_0917", "treebench"), ("jigsaw_1006", "unimmmu_jigsaw"),
                               ("aurora_depth_1013", "cvbench_depth"), ("frozen_lake_1001", "unimmmu_maze")):
            args = SimpleNamespace(tool_prompt_protocol=protocol, tasks=[task])
            self.assertEqual(self.pool.pool_task(args), task)
        with self.assertRaisesRegex(ValueError, "jigsaw_1006 evaluates --tasks vispuzzle or jigsaw_blink or "
                                                "unimmmu_jigsaw, not treebench"):
            self.pool.pool_task(SimpleNamespace(tool_prompt_protocol="jigsaw_1006", tasks=["treebench"]))
        with self.assertRaisesRegex(ValueError, "frozen_lake_1001 evaluates --tasks vsp or unimmmu_maze, "
                                                "not vsp,unimmmu_maze"):
            self.pool.pool_task(SimpleNamespace(tool_prompt_protocol="frozen_lake_1001", tasks=["vsp", "unimmmu_maze"]))

    def test_protocol_tasks_agree(self):
        import prompt_protocol

        self.assertEqual(self.pool.PROTOCOL_TASKS["jigsaw_1006"], prompt_protocol.JIGSAW_1006_TASKS)
        self.assertEqual(self.pool.PROTOCOL_TASKS["aurora_depth_1013"], prompt_protocol.AURORA_DEPTH_1013_TASKS)
        self.assertEqual(self.pool.PROTOCOL_TASKS["frozen_lake_1001"], prompt_protocol.FROZEN_LAKE_1001_TASKS)


class SupervisorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("visual_search_sharded_small_benchmarks", SUPERVISOR)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_shard_config_and_manifest(self):
        cases = [
            ("treebench", "four_mode_0917", ["Crop", "--crop-coordinate-mode", "relative_0_1"], "depth_manifest"),
            ("unimmmu_jigsaw", "jigsaw_1006", ["none"], "jigsaw_manifest"),
            ("cvbench_depth", "aurora_depth_1013", ["EstimateDepth"], "depth_manifest"),
            ("unimmmu_maze", "frozen_lake_1001", ["Point,Draw2DPath", "--required-online-tools", "Point"],
             "depth_manifest"),
        ]
        for task, protocol, tools, manifest in cases:
            with self.subTest(task):
                args = self.module.parse_args([
                    "--mode", "unified", "--output-root", "/tmp/bench-test", "--tasks", task,
                    "--tool-prompt-protocol", protocol, "--tool-selection", *tools, "--checkpoint", "/tmp/x"])
                cfg = self.module.build_shard_config(args, 0, Path("/tmp/bench-test/shard_0"))
                self.assertEqual(cfg["task_args"]["task_name"], task)
                self.assertEqual(cfg["model_args"]["model_args"]["tool_prompt_protocol"], protocol)
                self.assertTrue(cfg["model_args"]["model_args"]["enable_image_generation"])
                with unittest.mock.patch.dict(os.environ, {DATASET_VARS[task]: "/data/copy"}):
                    self.assertEqual(getattr(self.module, manifest)(args), {f"{task}_dataset": "/data/copy"})

    def test_frozen_lake_tasks(self):
        def parse(tasks):
            return self.module.parse_args([
                "--mode", "unified", "--output-root", "/tmp/bench-test", "--tasks", tasks,
                "--tool-prompt-protocol", "frozen_lake_1001", "--tool-selection", "Point,Draw2DPath",
                "--required-online-tools", "Point", "--checkpoint", "/tmp/x"])

        def error(tasks):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as stderr:
                parse(tasks)
            return stderr.getvalue()

        with unittest.mock.patch.dict(os.environ, {"ADAEVAL_VSP_QUESTION_FORMAT": "neutral"}):
            for tasks in ("vstar", "vsp,unimmmu_maze"):
                with self.subTest(tasks):
                    self.assertIn("frozen_lake_1001 evaluates one of --tasks vsp,unimmmu_maze", error(tasks))
        # Only AdaEval-VSP's question has a wording switch; the maze has one wording (UNIMMMU_MAZE_PROMPT).
        with unittest.mock.patch.dict(os.environ):
            os.environ.pop("ADAEVAL_VSP_QUESTION_FORMAT", None)
            self.assertIn("set ADAEVAL_VSP_QUESTION_FORMAT=neutral", error("vsp"))
            self.assertEqual(parse("unimmmu_maze").tasks, ["unimmmu_maze"])


class PoolNodeTest(unittest.TestCase):
    def test_missing_copy(self):
        subprocess.run(["bash", "-n", str(POOL_NODE)], check=True)
        messages = {"unimmmu_jigsaw": "Missing Uni-MMMU Jigsaw copy", "treebench": "Missing TreeBench copy",
                    "cvbench_depth": "Missing CV-Bench 3D copy", "unimmmu_maze": "Missing Uni-MMMU Maze copy"}
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text("{}")
            for task, message in messages.items():
                with self.subTest(task):
                    env = dict(os.environ, PASSK_CODE_ROOT=str(ROOT), PASSK_PLAN=str(plan), PASSK_LOG_DIR=tmp,
                               PASSK_BASE_MODEL=tmp, PASSK_PYTHON_BIN=sys.executable, PASSK_TASK=task, HF_HOME=tmp)
                    for var in DATASET_VARS.values():
                        env.pop(var, None)
                    result = subprocess.run(["bash", str(POOL_NODE)], env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(f"{message}: {tmp}/hub/{SNAPSHOT_FILES[task]}", result.stderr)


class LocalCopyTest(unittest.TestCase):
    @unittest.skipUnless(COPIES["unimmmu_jigsaw"].is_file(), "no local Uni-MMMU jigsaw parquet")
    def test_unimmmu_jigsaw(self):
        meta = unimmmu_eval.load_jigsaw(str(COPIES["unimmmu_jigsaw"]))
        self.assertEqual(len({m["idx"] for m in meta}), 150)
        self.assertEqual(Counter(m["answer"] for m in meta), {"A": 73, "B": 77})
        self.assertTrue(all(len(m["images"]) == 3 for m in meta))
        self.assertTrue(all(image[:4] == b"\x89PNG" for m in meta for image in m["images"]))
        metrics = unimmmu_eval.evaluate([], meta)
        self.assertEqual((metrics["total_samples"], metrics["total_correct"]), (150, 0))

    @unittest.skipUnless(COPIES["unimmmu_maze"].is_file(), "no local Uni-MMMU maze parquet")
    def test_unimmmu_maze(self):
        meta = unimmmu_eval.load_maze(str(COPIES["unimmmu_maze"]))
        self.assertEqual(len({m["idx"] for m in meta}), 150)
        self.assertEqual({m["level"] for m in meta}, set(range(1, 9)))
        self.assertTrue(all(unimmmu_eval.STRICT_MOVES.fullmatch(m["answer"]) for m in meta))
        self.assertTrue(all(len(m["answer"].split(",")) == m["level"] for m in meta))
        self.assertTrue(all(len(m["images"]) == 1 and m["images"][0][:4] == b"\x89PNG" for m in meta))
        metrics = unimmmu_eval.evaluate_maze([], meta)
        self.assertEqual((metrics["total_samples"], metrics["total_correct"], metrics["maze_frame_acc"]), (150, 0, 0.0))

    @unittest.skipUnless(COPIES["treebench"].is_file(), "no local TreeBench.tsv")
    def test_treebench(self):
        meta = treebench_eval.load(str(COPIES["treebench"]))
        self.assertEqual(len({m["idx"] for m in meta}), 405)
        self.assertEqual([m["index"] for m in meta], sorted(m["index"] for m in meta))
        self.assertTrue(all(m["image"][:2] == b"\xff\xd8" for m in meta))
        self.assertEqual(len({id(m["image"]) for m in meta}), 395)  # each image is held once
        bare = [m for m in meta if not m["options"]]
        self.assertEqual((len(bare), {m["category"] for m in bare}), (68, {"Perception/OCR"}))
        self.assertTrue(all("Options:" not in m["text"] for m in bare))
        instruction = route_prompts.TREEBENCH_MCQ_INSTRUCTION + "\n"
        self.assertTrue(all(m["text"].endswith(instruction) for m in meta if m["options"]))
        subtasks = set(treebench_eval.P_SUBTASKS) | set(treebench_eval.R_SUBTASKS)
        self.assertTrue(all(m["category"].split("/")[1] in subtasks for m in meta))
        self.assertEqual(sum(m["answer"] not in "ABCDE" for m in meta), 4)  # never read: A-E only
        self.assertEqual(sum(bool(m["options"]) and m["answer"] not in m["options"] for m in meta), 1)
        metrics = treebench_eval.evaluate([], meta)
        self.assertEqual((metrics["total"], metrics["rejected"], metrics["overall_accuracy"]), (405, 405, 0.0))

    @unittest.skipUnless(COPIES["cvbench_depth"].is_file(), "no local CV-Bench test_3d.parquet")
    def test_cvbench_depth(self):
        with unittest.mock.patch.dict(os.environ, {"ADAEVAL_CVBENCH_DATASET": str(COPIES["cvbench_depth"])}):
            meta = cvbench_task.load_data_function()
        self.assertEqual(len({m["idx"] for m in meta}), 600)
        self.assertEqual(Counter(m["answer"] for m in meta), {"A": 300, "B": 300})
        self.assertEqual(Counter(m["category"] for m in meta),
                         {"Omni3D_Hypersim": 200, "Omni3D_SUNRGBD": 200, "Omni3D_nuScenes": 200})
        self.assertTrue(all(m["images"][0][:2] == b"\xff\xd8" for m in meta))
        self.assertTrue(all(m["text"].endswith("\n" + FORMAT_SENTENCE) for m in meta))


if __name__ == "__main__":
    unittest.main()
