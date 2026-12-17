"""CPU regression of the Jigsaw 10-06 evaluation surface with tools (jigsaw_1006).

The corpus (data/unified/jigsaw since 10-25; first jigsaw_sft_1006_expanded) trains DetectBlackArea / InsertImage / RearrangeTiles calls whose
observations are compact JSON with the fields id, name, status, [bounding_boxes,] message, error_code. The offline
workers also return execution_time, which the model never saw. These tests check that the runtime reaches a
jigsaw_sft_1006 tool or unified checkpoint as it was trained: system prompt, observation bytes, and the recorded corpus
calls replayed through the production parser, in-process ToolManager and observation formatter.

ReplayTest replays every call of the first JIGSAW_REPLAY_ROWS rows (default 100; "all" replays everything) of each
tool_only and switch file of data/unified/jigsaw (thinkmorph, adareasoner; one train split since 10-25). InsertImage and RearrangeTiles observations must equal the corpus text; the
RearrangeTiles image must equal the corpus pixels and the InsertImage image must be within JPEG noise (the corpus
stores re-encoded inputs). DetectBlackArea is checked for its layout only: the corpus boxes come from the original
images and include AdaReasoner's injected distractor and bad-location boxes, so they are not reproducible
(2026-10-07 replay: 401 of 1,070 exact, 271 within 8 px, the rest augmentation). No model is loaded.
"""
import base64
import io
import json
import math
import os
import re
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

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

import prompt_protocol  # noqa: E402
from tool_server import jigsaw_protocol  # noqa: E402
from tool_server.tf_eval.utils import route_prompts  # noqa: E402
from tool_server.utils import utils as tool_utils  # noqa: E402

DATA = ROOT / "data/unified/jigsaw"
SUPERVISOR = ROOT / "scripts/run_adaeval_visual_search_sharded.py"
BAGEL = ROOT / "AdaReasoner/tool_server/tf_eval/models/thinkmorph_bagel.py"
POOL_NODE = ROOT / "ThinkMorph/scripts/eval_pool_node.sh"
TOOLS = list(prompt_protocol.JIGSAW_1006_TOOLS)

# Verbatim environment segments of jigsaw_sft_1006_expanded rows (tool_only/train; the same rows are in data/unified/jigsaw).
TRAINED_DETECT = ('<tool_result>{"id":"call_001","name":"DetectBlackArea","status":"success",'
                  '"bounding_boxes":["[0, 106, 166, 222]"],"message":"Found 1 black areas","error_code":0}</tool_result>')
TRAINED_INSERT = ('<tool_result>{"id":"call_002","name":"InsertImage","status":"success",'
                  '"message":"Image inserted successfully","error_code":0}</tool_result>')
TRAINED_REARRANGE = ('<tool_result>{"id":"call_001","name":"RearrangeTiles","status":"success",'
                     '"message":"Parts rearranged successfully","error_code":0}</tool_result>')
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def jigsaw_adapter():
    Adapter = production_class(BAGEL, "ThinkMorphBagel", {
        "set_tool_system_prompt", "format_tool_observation", "final_answer_only_prompt",
        "generate_conversation_fn", "append_conversation_fn"})
    Adapter.format_tool_observation.__globals__.update(
        jigsaw_observation_payload=jigsaw_protocol.jigsaw_observation_payload,
        build_final_answer_only_prompt=route_prompts.final_answer_only_prompt)
    adapter = Adapter()
    adapter.tool_prompt_protocol = "jigsaw_1006"
    adapter.enable_image_generation = True
    adapter.set_tool_system_prompt({}, TOOLS)
    return adapter


def psnr(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    mse = ((a - b) ** 2).mean()
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.adapter = jigsaw_adapter()

    def test_system_prompt_and_tool_surface(self):
        self.assertEqual(self.adapter.system_prompt.encode(), (DATA / "thinkmorph/system_prompt.txt").read_bytes())
        self.adapter.set_tool_system_prompt({}, [])   # image-editing checkpoints: no tool served
        self.assertEqual(self.adapter.system_prompt.encode(), (DATA / "thinkmorph/system_prompt.txt").read_bytes())
        with self.assertRaisesRegex(ValueError, "DetectBlackArea"):
            self.adapter.set_tool_system_prompt({}, ["Crop"])

    def test_worker_responses_render_as_trained(self):
        def cfg(call_id, name):
            return [{"API_name": name, "call_id": call_id}]
        render = self.adapter.format_tool_observation
        # As the offline workers return them, after the inferencer drops tool_reward and edited_image.
        detect = {"status": "success", "bounding_boxes": ["[0, 106, 166, 222]"], "message": "Found 1 black areas",
                  "error_code": 0, "tool_response_from": "DetectBlackArea", "execution_time": 0.004}
        insert = {"status": "success", "message": "Image inserted successfully", "error_code": 0,
                  "tool_response_from": "InsertImage", "execution_time": 0.02}
        rearrange = {"tool_response_from": "RearrangeTiles", "status": "success",
                     "message": "Parts rearranged successfully", "error_code": 0, "execution_time": 0.01}
        self.assertEqual(render(cfg("call_001", "DetectBlackArea"), detect), TRAINED_DETECT)
        self.assertEqual(render(cfg("call_002", "InsertImage"), insert), TRAINED_INSERT)
        self.assertEqual(render(cfg("call_001", "RearrangeTiles"), rearrange), TRAINED_REARRANGE)

    def test_failures_keep_status_message_and_code(self):
        render = self.adapter.format_tool_observation
        cfg = [{"API_name": "RearrangeTiles", "call_id": "call_003"}]
        failed = {"status": "failed", "message": "Error rearranging tiles: bad layout", "error_code": 4,
                  "execution_time": 0.001, "tool_response_from": "RearrangeTiles"}
        self.assertEqual(render(cfg, failed), '<tool_result>{"id":"call_003","name":"RearrangeTiles","status":'
                                              '"failed","message":"Error rearranging tiles: bad layout",'
                                              '"error_code":4}</tool_result>')
        unknown = render([{"API_name": "Crop", "call_id": "call_001"}], {"text": "Tool Crop not found.",
                                                                        "error_code": 1})
        self.assertEqual(unknown, '<tool_result>{"id":"call_001","name":"Crop","status":"failed",'
                                  '"message":"Tool Crop not found.","error_code":1}</tool_result>')

    def test_final_turn_and_question_guard(self):
        self.assertIn("<answer>A</answer>", self.adapter.final_answer_only_prompt())
        with self.assertRaisesRegex(ValueError, "boxed"):
            self.adapter.generate_conversation_fn("Answer in \\boxed{}.", ["img"])


class ReplayTest(unittest.TestCase):
    """Recorded corpus calls through the production parse -> execute -> observe path, round after round."""

    @classmethod
    def setUpClass(cls):
        from tool_server.tool_workers.tool_manager.base_manager_randomize import ToolManager

        cls.tool_manager = ToolManager(controller_url_location=None, tools=TOOLS)
        assert cls.tool_manager.available_tools == TOOLS
        cls.Controller = parser_class()
        cls.Controller.batch_get_tool_response.__globals__.update(
            load_image=tool_utils.load_image, pil_to_base64=tool_utils.pil_to_base64,
            base64_to_pil=tool_utils.base64_to_pil)
        _, cls.Item, _ = control_classes()
        cls.adapter = jigsaw_adapter()

    def replay(self, row, counts, failures):
        segs = row["segments"]
        inputs = [Image.open(io.BytesIO(s["image"]["bytes"])) for s in segs if s["type"] == "input_image"]
        item = self.Item(max_rounds=12, current_round=0, status="processing", model_response=[],
                         image_history={f"img_{i + 1}": im for i, im in enumerate(inputs)},
                         meta_data={"idx": row["pid"], "text": "Q"}, conversation=[])
        controller = self.Controller()
        controller.model_mode = "general"
        controller.available_models = TOOLS
        controller.image_keys = ["image", "base_image", "image_to_insert"]
        controller.tp_model = self.adapter
        controller.manager = SimpleNamespace(get_current_batch=lambda: [item])
        controller.append_conversation_fn = self.adapter.append_conversation_fn
        controller.tool_manager = self.tool_manager
        controller.min_image_size = 0
        controller._redraw_failed_round = lambda item: False   # redraws are a sampling feature, not exercised here
        for i, seg in enumerate(segs):
            if seg["type"] != "assistant_text" or not CALL.search(seg["text"] or ""):
                continue
            trained_text = segs[i + 1]["text"]
            trained_image = segs[i + 2]["image"] if i + 2 < len(segs) and segs[i + 2]["type"] == "environment" \
                and segs[i + 2]["image"] else None
            item.model_response.append(seg["text"].split("<image_end>")[-1])
            item.current_round += 1
            before = len(item.conversation)
            controller.batch_parse_tool_config()
            controller.batch_get_tool_response()
            controller.batch_tool_response_to_next_round_input()
            new = item.conversation[before:]
            name = json.loads(CALL.search(seg["text"]).group(1))["name"]
            counts[name] = counts.get(name, 0) + 1
            got_text = new[0]["content"]
            if name == "DetectBlackArea":
                got, want = json.loads(got_text[len("<tool_result>"):-len("</tool_result>")]), \
                    json.loads(trained_text[len("<tool_result>"):-len("</tool_result>")])
                ok = list(got) == list(want) and got["id"] == want["id"] and got["status"] == "success" \
                    and len(new) == 1 and trained_image is None
            else:
                ok = got_text == trained_text and len(new) == 2 and trained_image is not None
                if ok:
                    got_im = Image.open(io.BytesIO(base64.b64decode(new[1]["content"]))).convert("RGB")
                    want_im = Image.open(io.BytesIO(trained_image["bytes"])).convert("RGB")
                    ok = got_im.size == want_im.size and (
                        psnr(got_im, want_im) == math.inf if name == "RearrangeTiles"
                        else psnr(got_im, want_im) >= 35)
            if not ok:
                failures.append((row["pid"], row["variant"], name, got_text[:200], trained_text[:200]))

    def test_corpus_calls_replay(self):
        limit = os.environ.get("JIGSAW_REPLAY_ROWS", "100")
        counts, failures, rows = {}, [], 0
        for stem in ("tool_only", "switch"):
            for parquet in sorted(DATA.glob(f"*/{stem}_train.parquet")):
                table = pq.read_table(parquet, columns=["pid", "variant", "segments"])
                for row in table.slice(0, None if limit == "all" else int(limit)).to_pylist():
                    rows += 1
                    self.replay(row, counts, failures)
        print(f"replayed {rows} rows (JIGSAW_REPLAY_ROWS={limit}), calls {counts}: {len(failures)} differ", file=sys.stderr)
        self.assertEqual(set(counts), set(TOOLS))
        self.assertEqual(failures[:3], [])


class SupervisorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util

        spec = importlib.util.spec_from_file_location("visual_search_sharded_jigsaw", SUPERVISOR)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def args(self, task="vispuzzle", tools=",".join(TOOLS)):
        return ["--mode", "unified", "--output-root", "/tmp/jigsaw-test", "--tasks", task,
                "--tool-prompt-protocol", "jigsaw_1006", "--tool-selection", tools, "--checkpoint", "/tmp/x"]

    def test_tools_or_none(self):
        with mock.patch.dict(os.environ, {"ADAEVAL_JIGSAW_QUESTION_FORMAT": "neutral"}):
            for task in ("vispuzzle", "jigsaw_blink"):
                args = self.module.parse_args(self.args(task))
                self.assertEqual(args.tool_selection, TOOLS)
                cfg = self.module.build_shard_config(args, 0, Path("/tmp/jigsaw-test/shard_0"))
                self.assertEqual(cfg["task_args"]["tool_selection"], ",".join(TOOLS))
                self.assertTrue(cfg["model_args"]["model_args"]["enable_image_generation"])
                self.assertEqual(self.module.parse_args(self.args(task, "none")).tool_selection, [])

    def test_guards(self):
        with mock.patch.dict(os.environ, {"ADAEVAL_JIGSAW_QUESTION_FORMAT": "neutral"}):
            for tools in ("Crop", "RearrangeTiles", "InsertImage,DetectBlackArea,RearrangeTiles"):
                with self.subTest(tools), self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                    self.module.parse_args(self.args("vispuzzle", tools))


class LauncherTest(unittest.TestCase):
    def test_pool_node_jigsaw_tools_switch(self):
        subprocess.run(["bash", "-n", str(POOL_NODE)], check=True)
        text = POOL_NODE.read_text()
        self.assertIn('JIGSAW_TOOLS="${PASSK_JIGSAW_TOOLS:-none}"', text)
        self.assertIn('--tool-selection "${JIGSAW_TOOLS}"', text)
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text("{}")
            env = dict(os.environ, PASSK_CODE_ROOT=str(ROOT), PASSK_PLAN=str(plan), PASSK_LOG_DIR=tmp,
                       PASSK_BASE_MODEL=tmp, PASSK_TASK="vispuzzle", PASSK_JIGSAW_TOOLS="Crop")
            result = subprocess.run(["bash", str(POOL_NODE)], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("PASSK_JIGSAW_TOOLS must be none or DetectBlackArea,InsertImage,RearrangeTiles", result.stderr)


if __name__ == "__main__":
    unittest.main()
