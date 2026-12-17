"""CPU regression of the Chart Refocus 10-06 evaluation surface (chart_1006).

The corpus (data/unified/chart/chart_sft_1006) trains HighlightBox / DrawShape calls whose bboxes are a string of [0,1]
boxes; AdaReasoner's workers take absolute pixels in other structures and draw in another style. These tests check
that the runtime reaches a chart_sft_1006 checkpoint exactly as it was trained: system prompt, call conversion,
ReFocus rendering, and the observation bytes. ReplayTest pushes recorded calls of the corpus through the production
parser, converter, in-process ToolManager and observation formatter, and requires the observation text and the
returned image to equal the corpus bytes. By default it replays the validation split (150 tool rows + 14 switch
rows); CHART_REPLAY_SPLITS=train,validation replays everything. ChartQATaskTest and ChartPoolNodeTest cover the
chartqa task (local test copy, strict and official scoring) and its pool launcher switch. No model is loaded.
"""
import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.tests.test_tool_only_protocol import parser_class, production_class
from scripts.tests.test_unlimited_tool_calls import ROOT, control_classes

for root in (ROOT / "AdaReasoner", ROOT / "AdaReasoner/tool_server", ROOT / "ThinkMorph"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

import prompt_protocol  # noqa: E402
from tool_server import chart_protocol  # noqa: E402
from tool_server.tf_eval.utils import route_prompts  # noqa: E402
from tool_server.tool_workers.offline_workers.chart_marking import DrawShape, HighlightBox  # noqa: E402
from tool_server.utils import utils as tool_utils  # noqa: E402

DATA = ROOT / "data/unified/chart/chart_sft_1006"
SUPERVISOR = ROOT / "scripts/run_adaeval_visual_search_sharded.py"
BAGEL = ROOT / "AdaReasoner/tool_server/tf_eval/models/thinkmorph_bagel.py"

# Verbatim environment segment of chart:tm_chart:03383 (tool_only/train).
TRAINED_03383 = ('<tool_result>{"id":"call_001","name":"HighlightBox","status":"success","message":"Highlighted 2 '
                 'regions on the referenced image.","coordinate_mode":"relative_0_1","requested_coordinates":'
                 '[[0.1437,0.0808,0.2975,0.8241],[0.3337,0.0808,0.5,0.8241]],"executed_coordinates_pixels":'
                 '[[115,45,238,459],[267,45,400,459]],"source_image":"img_1","image_dimensions_pixels":'
                 '{"width":800,"height":557},"error_code":0}</tool_result>')


def adapter_class():
    Adapter = production_class(BAGEL, "ThinkMorphBagel", {
        "set_tool_system_prompt", "normalize_tool_call", "format_tool_observation",
        "final_answer_only_prompt", "generate_conversation_fn", "append_conversation_fn"})
    glb = Adapter.normalize_tool_call.__globals__
    glb.update(load_image=tool_utils.load_image,
               normalize_chart_tool_call=chart_protocol.normalize_chart_tool_call,
               chart_observation_payload=chart_protocol.chart_observation_payload,
               build_free_form_final_answer_prompt=route_prompts.final_answer_only_prompt_free_form)
    return Adapter


def chart_adapter():
    adapter = adapter_class()()
    adapter.tool_prompt_protocol = "chart_1006"
    adapter.enable_image_generation = True
    adapter.set_tool_system_prompt({}, list(prompt_protocol.CHART_1006_TOOLS))
    return adapter


class SystemPromptTest(unittest.TestCase):
    def test_prompt_is_the_training_system_text(self):
        prompt = prompt_protocol.build_chart_1006_prompt()
        self.assertEqual(prompt.encode(), (DATA / "system_prompt.txt").read_bytes())
        for parquet in sorted(DATA.glob("*/*/*.parquet")):
            stored = pq.ParquetFile(parquet).schema_arrow.metadata[b"system_prompt_sha256"].decode()
            self.assertEqual(stored, prompt_protocol.CHART_1006_PROMPT_SHA256, parquet)
            row = pq.ParquetFile(parquet).read_row_group(0, columns=["segments"]).to_pylist()[0]
            self.assertEqual(row["segments"][0]["text"], prompt, parquet)

    def test_changed_prompt_file_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / "system_prompt.txt"
            changed.write_bytes((DATA / "system_prompt.txt").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                prompt_protocol.build_chart_1006_prompt(changed)


class NormalizeTest(unittest.TestCase):
    SIZES = {"img_1": (800, 557)}

    def call(self, name, bboxes, image="img_1", **extra):
        return {"id": "call_001", "name": name, "parameters": {"image": image, "bboxes": bboxes, **extra}}

    def test_highlight_and_draw_structures(self):
        boxes = "[[0.1437,0.0808,0.2975,0.8241],[0.3337,0.0808,0.5,0.8241]]"
        pixels = [[115, 45, 238, 459], [267, 45, 400, 459]]
        hb = chart_protocol.normalize_chart_tool_call(self.call("HighlightBox", boxes), self.SIZES)
        self.assertEqual(hb["parameters"], {"image": "img_1", "bboxes": pixels})
        ds = chart_protocol.normalize_chart_tool_call(self.call("DrawShape", boxes), self.SIZES)
        self.assertEqual(ds["parameters"]["bboxes"], [{"shape": "rectangle", "coords": b} for b in pixels])
        conv = hb["coordinate_conversion"]
        self.assertEqual(conv["requested_coordinates"], [[0.1437, 0.0808, 0.2975, 0.8241], [0.3337, 0.0808, 0.5, 0.8241]])
        self.assertEqual(conv["executed_coordinates_pixels"], pixels)
        # Integer and list forms are accepted; requested coordinates stay floats, as in the corpus.
        whole = chart_protocol.normalize_chart_tool_call(self.call("HighlightBox", [[0, 0, 1, 1]]), self.SIZES)
        self.assertEqual(json.dumps(whole["coordinate_conversion"]["requested_coordinates"]), "[[0.0, 0.0, 1.0, 1.0]]")

    def test_other_tools_pass_through(self):
        crop = {"name": "Crop", "parameters": {"image": "img_1", "coordinates": "[1,2,3,4]"}}
        self.assertIs(chart_protocol.normalize_chart_tool_call(crop, self.SIZES), crop)

    def test_invalid_calls(self):
        bad = {
            "pixels": "[[115,45,238,459]]",
            "inverted": "[[0.5,0.1,0.2,0.9]]",
            "three numbers": "[[0.1,0.2,0.3]]",
            "empty": "[]",
            "not json": "[[0.1,0.2,0.3,0.4]",
            "bool": [[True, 0.1, 0.5, 0.9]],
            "collapses": "[[0.1,0.1,0.1001,0.9]]",
        }
        for name, boxes in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                chart_protocol.normalize_chart_tool_call(self.call("HighlightBox", boxes), self.SIZES)
        with self.assertRaisesRegex(ValueError, "missing image"):
            chart_protocol.normalize_chart_tool_call(self.call("DrawShape", "[[0.1,0.1,0.5,0.5]]", "img_2"), self.SIZES)
        with self.assertRaisesRegex(ValueError, "exactly the parameters"):
            chart_protocol.normalize_chart_tool_call(
                self.call("DrawShape", "[[0.1,0.1,0.5,0.5]]", shape="ellipse"), self.SIZES)


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (120, 80), (240, 240, 240))
        self.b64 = tool_utils.pil_to_base64(self.image)

    def test_rendering_and_response(self):
        for worker, param, render in (
                (HighlightBox(), [[10, 10, 60, 50]], chart_protocol.highlight_boxes),
                (DrawShape(), [{"shape": "rectangle", "coords": [10, 10, 60, 50]}], chart_protocol.draw_boxes)):
            with self.subTest(worker.model_name):
                out = worker.generate({"image": self.b64, "bboxes": param})
                self.assertEqual(out["status"], "success")
                self.assertEqual(out["message"], chart_protocol.success_message(worker.model_name, 1))
                expected = tool_utils.pil_to_base64(render(tool_utils.load_image(self.b64).convert("RGB"),
                                                           [[10, 10, 60, 50]]))
                self.assertEqual(out["edited_image"], expected)
                self.assertEqual(out["image_dimensions_pixels"], {"width": 120, "height": 80})

    def test_rejections(self):
        cases = [(HighlightBox(), [[0.1, 0.1, 0.5, 0.5]]), (HighlightBox(), [[10, 10, 500, 50]]),
                 (DrawShape(), [{"shape": "ellipse", "coords": [10, 10, 60, 50]}]), (DrawShape(), [[10, 10, 60, 50]])]
        for worker, param in cases:
            with self.subTest(worker.model_name, param=param):
                self.assertEqual(worker.generate({"image": self.b64, "bboxes": param})["status"], "failed")


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.adapter = chart_adapter()

    def test_system_prompt_and_tool_surface(self):
        self.assertEqual(self.adapter.system_prompt.encode(), (DATA / "system_prompt.txt").read_bytes())
        self.adapter.set_tool_system_prompt({}, [])   # image-editing checkpoints: no tool served
        with self.assertRaisesRegex(ValueError, "frozen into its text"):
            self.adapter.set_tool_system_prompt({}, ["Crop"])

    def test_observation_matches_training_bytes(self):
        call = chart_protocol.normalize_chart_tool_call(
            {"id": "call_001", "name": "HighlightBox",
             "parameters": {"image": "img_1", "bboxes": "[[0.1437,0.0808,0.2975,0.8241],[0.3337,0.0808,0.5,0.8241]]"}},
            {"img_1": (800, 557)})
        cfg = [{"API_name": "HighlightBox", "call_id": "call_001",
                "coordinate_conversion": call["coordinate_conversion"]}]
        response = {"tool_response_from": "HighlightBox", "status": "success", "message": "Highlighted 2 regions on "
                    "the referenced image.", "image_dimensions_pixels": {"width": 800, "height": 557},
                    "error_code": 0, "execution_time": 0.01}
        self.assertEqual(self.adapter.format_tool_observation(cfg, response), TRAINED_03383)
        failed = self.adapter.format_tool_observation(cfg, {"status": "failed", "message": "bad box", "error_code": 201})
        self.assertEqual(failed, '<tool_result>{"id":"call_001","name":"HighlightBox","status":"failed",'
                                 '"message":"bad box","error_code":201}</tool_result>')

    def test_final_turn_and_question_guard(self):
        self.assertIn("<answer>...</answer>", self.adapter.final_answer_only_prompt())
        with self.assertRaisesRegex(ValueError, "boxed"):
            self.adapter.generate_conversation_fn("Answer in \\boxed{}.", ["img"])
        conversation = self.adapter.generate_conversation_fn("What was X in 2019?", ["img"])
        self.assertEqual([s["type"] for s in conversation], ["text", "image", "text"])


class ReplayTest(unittest.TestCase):
    """Recorded corpus calls through the production parse -> convert -> execute -> observe path."""

    @classmethod
    def setUpClass(cls):
        from tool_server.tool_workers.tool_manager.base_manager_randomize import ToolManager

        cls.tool_manager = ToolManager(controller_url_location=None, tools=list(prompt_protocol.CHART_1006_TOOLS))
        assert cls.tool_manager.available_tools == list(prompt_protocol.CHART_1006_TOOLS)
        cls.Controller = parser_class()
        glb = cls.Controller.batch_get_tool_response.__globals__
        glb.update(load_image=tool_utils.load_image, pil_to_base64=tool_utils.pil_to_base64,
                   base64_to_pil=tool_utils.base64_to_pil)
        _, cls.Item, _ = control_classes()
        cls.adapter = chart_adapter()

    def replay(self, row):
        segs = row["segments"]
        texts = [s["text"] for s in segs if s["type"] == "assistant_text"]
        calls = [i for i, t in enumerate(texts) if "<tool_call>" in t]
        self.assertEqual(len(calls), 1)
        env = next(i for i, s in enumerate(segs) if s["type"] == "environment" and s["text"])
        trained_text, trained_image = segs[env]["text"], segs[env + 1]["image"]["bytes"]
        original = Image.open(io.BytesIO(segs[1]["image"]["bytes"]))   # the input image as the task loads it
        item = self.Item(max_rounds=12, current_round=1, status="processing",
                         model_response=[texts[calls[0]].split("<image_end>")[-1]],
                         image_history={"img_1": original}, meta_data={"idx": row["pid"], "text": "Q"},
                         conversation=[])
        controller = self.Controller()
        controller.model_mode = "general"
        controller.available_models = list(prompt_protocol.CHART_1006_TOOLS)
        controller.image_keys = ["image"]
        controller.tp_model = self.adapter
        controller.manager = SimpleNamespace(get_current_batch=lambda: [item])
        controller.append_conversation_fn = self.adapter.append_conversation_fn
        controller.tool_manager = self.tool_manager
        controller.min_image_size = 0
        controller._redraw_failed_round = lambda item: False   # redraws are a sampling feature, not exercised here
        controller.batch_parse_tool_config()
        controller.batch_get_tool_response()
        controller.batch_tool_response_to_next_round_input()
        got_text = item.conversation[0]["content"]
        got_image = base64.b64decode(item.conversation[1]["content"])
        return got_text == trained_text, got_image == trained_image, (got_text, trained_text)

    def test_corpus_calls_replay_byte_for_byte(self):
        splits = os.environ.get("CHART_REPLAY_SPLITS", "validation").split(",")
        n, failures = 0, []
        for view in ("tool_only", "tool_generation_switch"):
            for split in splits:
                for parquet in sorted((DATA / view / split).glob("*.parquet")):
                    for rg in range(pq.ParquetFile(parquet).num_row_groups):
                        for row in pq.ParquetFile(parquet).read_row_group(rg).to_pylist():
                            text_ok, image_ok, detail = self.replay(row)
                            n += 1
                            if not (text_ok and image_ok):
                                failures.append((row["pid"], view, text_ok, image_ok, detail))
        print(f"replayed {n} corpus calls ({','.join(splits)}): {len(failures)} differ", file=sys.stderr)
        self.assertGreater(n, 0)
        self.assertEqual(failures[:3], [])


class SupervisorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util

        spec = importlib.util.spec_from_file_location("visual_search_sharded_chart", SUPERVISOR)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def args(self, *extra):
        return ["--mode", "unified", "--output-root", "/tmp/chart-test", "--tasks", "chartqa",
                "--tool-prompt-protocol", "chart_1006", "--tool-selection", "HighlightBox,DrawShape",
                "--checkpoint", "/tmp/x", *extra]

    def test_valid_configuration(self):
        args = self.module.parse_args(self.args())
        cfg = self.module.build_shard_config(args, 0, Path("/tmp/chart-test/shard_0"))
        self.assertEqual(cfg["model_args"]["model_args"]["tool_prompt_protocol"], "chart_1006")
        self.assertTrue(cfg["model_args"]["model_args"]["enable_image_generation"])
        self.assertEqual(cfg["task_args"]["tool_selection"], "HighlightBox,DrawShape")

    def test_guards(self):
        bad = {
            "tools": ["--tool-selection", "Crop"],
            "online": ["--required-online-tools", "HighlightBox"],
        }
        for name, extra in bad.items():
            with self.subTest(name), self.assertRaises(SystemExit), unittest.mock.patch("sys.stderr"):
                self.module.parse_args(self.args(*extra))
        with self.assertRaises(SystemExit), unittest.mock.patch("sys.stderr"):
            self.module.parse_args([a if a != "chartqa" else "vstar" for a in self.args()])


CHARTQA_TEST = Path(os.environ.get("ADAEVAL_CHARTQA_DATASET",
                                   "/path/to/workspace/mllm/hf_cache/datasets_raw/ChartQA/test-00000-of-00001.parquet"))
POOL_NODE = ROOT / "ThinkMorph/scripts/eval_pool_node.sh"


class ChartQATaskTest(unittest.TestCase):
    """The chartqa task: the local test copy and the strict / official scores."""

    @classmethod
    def setUpClass(cls):
        from tool_server.tf_eval.tasks.chartqa import task
        cls.task = task

    def result(self, idx, response, final_answer):
        return {"idx": idx, "results": {"model_response": [response], "final_answer": final_answer}}

    @unittest.skipUnless(CHARTQA_TEST.is_file(), "no local ChartQA test copy")
    def test_local_test_split(self):
        with unittest.mock.patch.dict(os.environ, {"ADAEVAL_CHARTQA_DATASET": str(CHARTQA_TEST)}):
            meta = self.task.load_data_function()
        self.assertEqual(len(meta), 2500)
        self.assertEqual(sum(m["category"] == "human" for m in meta), 1250)
        self.assertIsInstance(meta[0]["image"], Image.Image)
        self.assertNotIn("\\boxed", meta[0]["text"])

    def test_relaxed_correctness(self):
        rc = self.task.relaxed_correctness
        self.assertTrue(rc("33.72", "33.72"))
        self.assertTrue(rc("34", "33"))          # within 5%
        self.assertFalse(rc("36", "33"))
        self.assertTrue(rc("12%", "0.12"))
        self.assertTrue(rc(" yes ", "Yes"))
        self.assertFalse(rc("Yes.", "Yes"))      # no punctuation repair
        self.assertTrue(rc("0", "0"))
        self.assertFalse(rc("33.72 million", "33.72"))

    def test_strict_and_official(self):
        meta = [{"idx": f"chartqa_{i}", "text": "q", "answer": a, "category": c}
                for i, (a, c) in enumerate([("14", "human"), ("Yes", "human"), ("0.57", "augmented"),
                                            ("7", "augmented"), ("3", "human")])]
        results = [
            self.result("chartqa_0", "<think>count</think><answer>14</answer>", "14"),
            self.result("chartqa_1", "Yes", "Yes"),                                    # no <answer>: official only
            self.result("chartqa_2", "<answer>0.5</answer>", "0.5"),                   # off by 12%
            self.result("chartqa_3", "<answer>7</answer><answer>7</answer>", "7"),     # two answers: official only
            self.result("chartqa_4", "", "GENERATION_ERROR"),
        ]
        metrics = self.task.evaluate_function(results, meta)
        self.assertEqual([log["strict_score"] for log in metrics["compare_logs"]], [1, 0, 0, 0, 0])
        self.assertEqual([log["score"] for log in metrics["compare_logs"]], [1, 1, 0, 1, 0])
        self.assertAlmostEqual(metrics["strict_overall_accuracy"], 0.2)
        self.assertAlmostEqual(metrics["overall_accuracy"], 0.6)
        self.assertEqual(metrics["strict_category_accuracy"], {"augmented": 0.0, "human": 1 / 3})
        self.assertEqual(metrics["total_samples"], 5)


class ChartPoolNodeTest(unittest.TestCase):
    def run_pool(self, tmp, **extra):
        plan = Path(tmp) / "plan.json"
        plan.write_text("{}")
        env = dict(os.environ, PASSK_CODE_ROOT=str(ROOT), PASSK_PLAN=str(plan), PASSK_LOG_DIR=tmp,
                   PASSK_BASE_MODEL=tmp, PASSK_TASK="chartqa", **extra)
        return subprocess.run(["bash", str(POOL_NODE)], env=env, capture_output=True, text=True)

    def test_chart_tools_switch(self):
        subprocess.run(["bash", "-n", str(POOL_NODE)], check=True)
        text = POOL_NODE.read_text()
        self.assertIn('CHART_TOOLS="${PASSK_CHART_TOOLS:-none}"', text)
        self.assertIn('--tool-prompt-protocol chart_1006 --tool-selection "${CHART_TOOLS}"', text)
        with tempfile.TemporaryDirectory() as tmp:
            bad_tools = self.run_pool(tmp, PASSK_CHART_TOOLS="Crop", ADAEVAL_CHARTQA_DATASET=str(POOL_NODE))
            missing = self.run_pool(tmp, ADAEVAL_CHARTQA_DATASET=str(Path(tmp) / "none.parquet"))
        self.assertEqual(bad_tools.returncode, 2)
        self.assertIn("PASSK_CHART_TOOLS must be none or HighlightBox,DrawShape", bad_tools.stderr)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("Missing ChartQA test copy", missing.stderr)


import subprocess  # noqa: E402
import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()
