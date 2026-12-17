"""CPU regression of the Counting 10-12 evaluation surface (counting_1012, task countbenchqa).

The corpus (data/unified/counting/counting_sft_1012) trains MarkPoints calls whose points are [0,1] coordinates of
img_1; the observation is {id, name, status, message, error_code} and the returned image is the marked original.
These tests check that the runtime reaches a counting_sft_1012 checkpoint as it was trained: system prompt, the
observation text, the returned image, the final-answer turn and the question guard. ReplayTest pushes every recorded
MarkPoints call of the validation tool_only rows through the production parser, in-process ToolManager and
observation formatter: the observation text and the returned image must equal the corpus bytes (counting_1012
sets lossless_tool_images, so base_inferencer hands MarkPoints a PNG of the referenced image instead of the default
JPEG re-encode, which perturbed the returned image by up to 4/255 on average). CountBenchQATaskTest covers the task
(local copy, wording, strict integer scoring); SupervisorTest and CountingPoolNodeTest the launch guards. No model
is loaded.
"""
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

from scripts.tests.test_tool_only_protocol import parser_class, production_class
from scripts.tests.test_unlimited_tool_calls import ROOT, control_classes

for root in (ROOT / "AdaReasoner", ROOT / "AdaReasoner/tool_server", ROOT / "ThinkMorph"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

import prompt_protocol  # noqa: E402
from tool_server import counting_protocol  # noqa: E402
from tool_server.tf_eval.utils import route_prompts  # noqa: E402
from tool_server.tool_workers.offline_workers.counting_marking import MarkPoints  # noqa: E402
from tool_server.utils import utils as tool_utils  # noqa: E402

DATA = ROOT / "data/unified/counting/counting_sft_1012"
SUPERVISOR = ROOT / "scripts/run_adaeval_visual_search_sharded.py"
BAGEL = ROOT / "AdaReasoner/tool_server/tf_eval/models/thinkmorph_bagel.py"
POOL_NODE = ROOT / "ThinkMorph/scripts/eval_pool_node.sh"
COUNTBENCHQA = Path(os.environ.get(
    "ADAEVAL_COUNTBENCHQA_DATASET",
    "/path/to/home/.cache/huggingface/hub/datasets--vikhyatk--CountBenchQA/snapshots/"
    "76d600309e9d6147bd3713b4cd431518ac1206c8/data/test-00000-of-00001.parquet"))


def counting_adapter():
    Adapter = production_class(BAGEL, "ThinkMorphBagel", {
        "set_tool_system_prompt", "normalize_tool_call", "format_tool_observation",
        "final_answer_only_prompt", "generate_conversation_fn", "append_conversation_fn"})
    glb = Adapter.normalize_tool_call.__globals__
    from tool_server.visual_search_protocol import normalize_crop_tool_call
    glb.update(load_image=tool_utils.load_image, normalize_crop_tool_call=normalize_crop_tool_call,
               counting_observation_payload=counting_protocol.counting_observation_payload,
               build_free_form_final_answer_prompt=route_prompts.final_answer_only_prompt_free_form)
    adapter = Adapter()
    adapter.tool_prompt_protocol = "counting_1012"
    adapter.enable_image_generation = True
    adapter.crop_coordinate_mode = "absolute_pixels"   # the production default; MarkPoints calls pass through
    adapter.set_tool_system_prompt({}, list(prompt_protocol.COUNTING_1012_TOOLS))
    return adapter


class SystemPromptTest(unittest.TestCase):
    def test_prompt_is_the_training_system_text(self):
        prompt = prompt_protocol.build_counting_1012_prompt()
        self.assertEqual(prompt.encode(), (DATA / "system_prompt.txt").read_bytes())
        for parquet in sorted(DATA.glob("*/*/*.parquet")):
            if "four_mode" in str(parquet):
                continue
            stored = pq.ParquetFile(parquet).schema_arrow.metadata[b"system_prompt_sha256"].decode()
            self.assertEqual(stored, prompt_protocol.COUNTING_1012_PROMPT_SHA256, parquet)

    def test_changed_prompt_file_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / "system_prompt.txt"
            changed.write_bytes((DATA / "system_prompt.txt").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                prompt_protocol.build_counting_1012_prompt(changed)


class WorkerTest(unittest.TestCase):
    def test_original_pixels_render_the_corpus_bytes(self):
        run = Path("/path/to/workspace/mllm/data_generation/runs/counting_1012")
        raw = ROOT / "data/raw/pixmo_counting_1012/images"
        cid = "pxc_8276b077c4b77675"
        row = next(json.loads(line) for line in open(run / "traj/tool.jsonl") if cid in line)
        path = raw / row["segments"][0]["image"].split(":", 1)[1]
        out = MarkPoints().generate({"image": str(path), "points": row["provenance"]["attempt_points"]})
        self.assertEqual(base64.b64decode(out["edited_image"]), (run / f"images/{cid}/tool_attempt.jpg").read_bytes())

    def test_rejections(self):
        b64 = tool_utils.pil_to_base64(Image.new("RGB", (120, 80), (240, 240, 240)))
        for points in ([[1.2, 0.5]], [[0.5]], "not json", [[0.1, 0.1]] * 61):
            with self.subTest(points=str(points)[:30]):
                self.assertEqual(MarkPoints().generate({"image": b64, "points": points})["status"], "failed")


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.adapter = counting_adapter()

    def test_system_prompt_and_tool_surface(self):
        self.assertEqual(self.adapter.system_prompt.encode(), (DATA / "system_prompt.txt").read_bytes())
        self.adapter.set_tool_system_prompt({}, [])   # image-editing checkpoints: no tool served
        with self.assertRaisesRegex(ValueError, "frozen into its text"):
            self.adapter.set_tool_system_prompt({}, ["Crop"])

    def test_observation_layout(self):
        cfg = [{"API_name": "MarkPoints", "call_id": "call_002"}]
        response = {"tool_response_from": "MarkPoints", "status": "success", "edited_image": "x",
                    "message": "Marked 5 points, numbered 1 to 5 in the given order.",
                    "image_dimensions_pixels": {"width": 10, "height": 10}, "error_code": 0, "execution_time": 0.1}
        self.assertEqual(self.adapter.format_tool_observation(cfg, response),
                         '<tool_result>{"id":"call_002","name":"MarkPoints","status":"success","message":"Marked 5 '
                         'points, numbered 1 to 5 in the given order.","error_code":0}</tool_result>')

    def test_final_turn_and_question_guard(self):
        self.assertIn("<answer>...</answer>", self.adapter.final_answer_only_prompt())
        with self.assertRaisesRegex(ValueError, "boxed"):
            self.adapter.generate_conversation_fn("Answer in \\boxed{}.", ["img"])
        conversation = self.adapter.generate_conversation_fn("How many cats? Answer with a single integer.", ["img"])
        self.assertEqual([s["type"] for s in conversation], ["text", "image", "text"])


class ReplayTest(unittest.TestCase):
    """Recorded corpus calls through the production parse -> execute -> observe path."""

    @classmethod
    def setUpClass(cls):
        from tool_server.tool_workers.tool_manager.base_manager_randomize import ToolManager

        cls.tool_manager = ToolManager(controller_url_location=None, tools=list(prompt_protocol.COUNTING_1012_TOOLS))
        assert cls.tool_manager.available_tools == list(prompt_protocol.COUNTING_1012_TOOLS)
        cls.Controller = parser_class()
        glb = cls.Controller.batch_get_tool_response.__globals__
        glb.update(load_image=tool_utils.load_image, pil_to_base64=tool_utils.pil_to_base64,
                   base64_to_pil=tool_utils.base64_to_pil)
        _, cls.Item, _ = control_classes()
        cls.adapter = counting_adapter()

    def replay(self, row):
        """Every MarkPoints call of the row: (observation equal, max and mean pixel difference)."""
        segs = row["segments"]
        original = Image.open(io.BytesIO(segs[1]["image"]["bytes"]))   # the input image as the task loads it
        out = []
        envs = [i for i, s in enumerate(segs) if s["type"] == "environment" and s["text"]]
        calls = [i for i, s in enumerate(segs) if s["type"] == "assistant_text" and "<tool_call>" in s["text"]]
        self.assertEqual(len(envs), len(calls))
        for call, env in zip(calls, envs):
            item = self.Item(max_rounds=12, current_round=1, status="processing",
                             model_response=[segs[call]["text"]], image_history={"img_1": original},
                             meta_data={"idx": row["pid"], "text": "Q"}, conversation=[])
            controller = self.Controller()
            controller.model_mode = "general"
            controller.available_models = list(prompt_protocol.COUNTING_1012_TOOLS)
            controller.image_keys = ["image"]
            controller.tp_model = self.adapter
            controller.manager = SimpleNamespace(get_current_batch=lambda: [item])
            controller.append_conversation_fn = self.adapter.append_conversation_fn
            controller.tool_manager = self.tool_manager
            controller.min_image_size = 0
            controller._redraw_failed_round = lambda item: False
            controller.batch_parse_tool_config()
            controller.batch_get_tool_response()
            controller.batch_tool_response_to_next_round_input()
            got_text = item.conversation[0]["content"]
            x = np.asarray(Image.open(io.BytesIO(base64.b64decode(item.conversation[1]["content"]))).convert("RGB"),
                           dtype=np.int16)
            y = np.asarray(Image.open(io.BytesIO(segs[env + 1]["image"]["bytes"])).convert("RGB"), dtype=np.int16)
            d = np.abs(x - y) if x.shape == y.shape else np.full((1,), 255)
            out.append((got_text == segs[env]["text"], int(d.max()), float(d.mean()), float((d > 8).mean()),
                        got_text, segs[env]["text"]))
        return out

    def test_corpus_calls_replay(self):
        splits = os.environ.get("COUNTING_REPLAY_SPLITS", "validation").split(",")
        n, failures, means = 0, [], []
        for split in splits:
            for parquet in sorted((DATA / "tool_only" / split).glob("*.parquet")):
                for rg in range(pq.ParquetFile(parquet).num_row_groups):
                    for row in pq.ParquetFile(parquet).read_row_group(rg).to_pylist():
                        for text_ok, dmax, dmean, over, got, want in self.replay(row):
                            n += 1
                            means.append(dmean)
                            if not text_ok or dmax > 0:
                                failures.append((row["pid"], text_ok, dmax, round(dmean, 3), got, want))
        print(f"replayed {n} corpus MarkPoints calls ({','.join(splits)}): {len(failures)} differ",
              file=sys.stderr)
        self.assertGreater(n, 0)
        self.assertEqual(failures[:3], [])


class SupervisorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util

        spec = importlib.util.spec_from_file_location("visual_search_sharded_counting", SUPERVISOR)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def args(self, *extra):
        return ["--mode", "unified", "--output-root", "/tmp/counting-test", "--tasks", "countbenchqa",
                "--tool-prompt-protocol", "counting_1012", "--tool-selection", "MarkPoints",
                "--checkpoint", "/tmp/x", *extra]

    def test_valid_configuration(self):
        args = self.module.parse_args(self.args())
        cfg = self.module.build_shard_config(args, 0, Path("/tmp/counting-test/shard_0"))
        self.assertEqual(cfg["model_args"]["model_args"]["tool_prompt_protocol"], "counting_1012")
        self.assertTrue(cfg["model_args"]["model_args"]["enable_image_generation"])
        self.assertEqual(cfg["task_args"]["tool_selection"], "MarkPoints")

    def test_guards(self):
        bad = {"tools": ["--tool-selection", "Crop"], "online": ["--required-online-tools", "MarkPoints"]}
        for name, extra in bad.items():
            with self.subTest(name), self.assertRaises(SystemExit), unittest.mock.patch("sys.stderr"):
                self.module.parse_args(self.args(*extra))
        with self.assertRaises(SystemExit), unittest.mock.patch("sys.stderr"):
            self.module.parse_args([a if a != "countbenchqa" else "vstar" for a in self.args()])


class CountBenchQATaskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tool_server.tf_eval.tasks.countbenchqa import task
        cls.task = task

    @unittest.skipUnless(COUNTBENCHQA.is_file(), "no local CountBenchQA copy")
    def test_local_copy(self):
        meta = self.task.load_data_function()
        self.assertEqual(len(meta), 491)
        self.assertEqual(sorted({m["answer"] for m in meta}), list(range(2, 11)))
        self.assertTrue(all(m["text"].endswith("? Answer with a single integer.") for m in meta))
        self.assertIsInstance(meta[0]["images"][0], Image.Image)
        self.assertEqual(len({m["idx"] for m in meta}), 491)

    def test_strict_integer_scoring(self):
        answers = [5, 5, 5, 5, 5, 5, 7]
        meta = [{"idx": f"q{i}", "answer": a, "k": a, "category": "countbenchqa"} for i, a in enumerate(answers)]
        preds = ["5", " 5 ", "\\boxed{5}", "five", "5.", "4", "GENERATION_ERROR"]
        results = [{"idx": f"q{i}", "results": {"final_answer": p}} for i, p in enumerate(preds)]
        metrics = self.task.evaluate_function(results, meta)
        self.assertEqual([log["strict_score"] for log in metrics["compare_logs"]], [1, 1, 1, 0, 0, 0, 0])
        self.assertAlmostEqual(metrics["strict_overall_accuracy"], 3 / 7)
        self.assertEqual(metrics["strict_by_subset"]["count=5"]["correct"], 3)
        self.assertEqual(list(metrics["strict_by_subset"]), ["count=5", "count=7"])


class CountingPoolNodeTest(unittest.TestCase):
    def run_pool(self, tmp, **extra):
        plan = Path(tmp) / "plan.json"
        plan.write_text("{}")
        env = dict(os.environ, PASSK_CODE_ROOT=str(ROOT), PASSK_PLAN=str(plan), PASSK_LOG_DIR=tmp,
                   PASSK_BASE_MODEL=tmp, PASSK_TASK="countbenchqa", **extra)
        return subprocess.run(["bash", str(POOL_NODE)], env=env, capture_output=True, text=True)

    def test_counting_tools_switch(self):
        subprocess.run(["bash", "-n", str(POOL_NODE)], check=True)
        text = POOL_NODE.read_text()
        self.assertIn('COUNTING_TOOLS="${PASSK_COUNTING_TOOLS:-none}"', text)
        self.assertIn('--tool-prompt-protocol counting_1012 --tool-selection "${COUNTING_TOOLS}"', text)
        with tempfile.TemporaryDirectory() as tmp:
            bad_tools = self.run_pool(tmp, PASSK_COUNTING_TOOLS="Crop", ADAEVAL_COUNTBENCHQA_DATASET=str(POOL_NODE))
            missing = self.run_pool(tmp, ADAEVAL_COUNTBENCHQA_DATASET=str(Path(tmp) / "none.parquet"))
        self.assertEqual(bad_tools.returncode, 2)
        self.assertIn("PASSK_COUNTING_TOOLS must be none or MarkPoints", bad_tools.stderr)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("Missing CountBenchQA test copy", missing.stderr)


if __name__ == "__main__":
    unittest.main()
