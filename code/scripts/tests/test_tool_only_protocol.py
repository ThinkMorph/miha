"""CPU regression of production parser, protocol and controller methods.

AST extraction avoids importing Torch/CUDA extensions, but executes the actual
methods rather than a copy of the implementation. No model or tool is started.
"""
import ast
import copy
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
import unittest

from scripts.tests.test_unlimited_tool_calls import control_classes, INFERENCER, ROOT

for root in (ROOT / "AdaReasoner", ROOT / "ThinkMorph"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
from tool_server.visual_search_protocol import (
    CROP_COORDINATE_MODE_ABSOLUTE, CROP_COORDINATE_MODE_RELATIVE,
    normalize_crop_tool_call,
)


def route_prompts():
    """Load the harness reply texts the way production does, minus the package.

    The texts moved out of base_inferencer into a shared module, so the AST
    trick can no longer pick them up as top-level assignments. That module is
    deliberately stdlib-only, so loading it by path keeps this suite free of
    Torch while still exercising the real strings.
    """
    path = ROOT / "AdaReasoner/tool_server/tf_eval/utils/route_prompts.py"
    spec = importlib.util.spec_from_file_location("route_prompts_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def module_constants(path):
    """Real module-level constants, without importing the module.

    The methods under test read module globals (the continuation prompt, for
    one), and the AST trick exists precisely to avoid importing Torch to get
    them.  Executing just the top-level assignments keeps the values sourced
    from production rather than restated in the test, so an env-var default
    resolves here exactly as it does in a run.
    """
    ns = {"os": os}
    for node in ast.parse(path.read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
        except NameError:
            continue  # assignment needs an import the AST trick deliberately skips
    return {k: v for k, v in ns.items() if not k.startswith("__") and k != "os"}


def production_class(path, class_name, methods):
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == class_name)
    node.body = [n for n in node.body if isinstance(n, ast.FunctionDef)
                 and n.name in methods]
    node.bases = []  # Adapter methods under test do not use their GPU base class.
    ns = dict(ast=ast, copy=copy, json=json, os=os, re=re, time=time,
              logger=logging.getLogger(__name__),
              load_image=lambda image: image, pil_to_base64=lambda image: 'test-image-bytes',
              CROP_COORDINATE_MODE_ABSOLUTE=CROP_COORDINATE_MODE_ABSOLUTE,
              CROP_COORDINATE_MODE_RELATIVE=CROP_COORDINATE_MODE_RELATIVE)
    prompts = route_prompts()
    ns.update(
        continuation_prompt=prompts.continuation_prompt,
        tool_call_not_executed_message=prompts.tool_call_not_executed_message,
        build_final_answer_only_prompt=prompts.final_answer_only_prompt,
    )
    ns.update(module_constants(path))
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[class_name]


def parser_class():
    return production_class(INFERENCER, "BaseToolInferencer", {
        "extract_tool_call", "batch_parse_tool_config",
        "batch_tool_response_to_next_round_input", "_tool_signature",
        "_final_answer_prompt_reason", "batch_get_tool_response", "_record_tool_result",
    })


class ToolOnlyProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Controller = parser_class()
        cls.Manager, cls.Item, _ = control_classes()
        cls.Adapter = production_class(
            ROOT / "AdaReasoner/tool_server/tf_eval/models/thinkmorph_bagel.py",
            "ThinkMorphBagel", {"set_tool_system_prompt", "format_tool_observation",
                                "final_answer_only_prompt"},
        )

    def setUp(self):
        self.call = {"id": "call_001", "name": "Crop", "arguments": {
            "image": "img_1", "coordinates": [0.1, 0.2, 0.6, 0.8]}}
        self.adapter = self.Adapter()
        self.adapter.tool_prompt_protocol = "unified"
        self.adapter.enable_image_generation = False
        self.adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_RELATIVE
        self.adapter.normalize_tool_call = lambda call, image_history: normalize_crop_tool_call(
            call, image_sizes=image_history, coordinate_mode=CROP_COORDINATE_MODE_RELATIVE)

    def raw(self, call=None, close=False):
        return ("<think>Inspect the object.</think><tool_call>"
                + json.dumps(self.call if call is None else call)
                + ("</tool_call>" if close else ""))

    def controller(self, raw):
        item = self.Item(max_rounds=12, current_round=1, status="processing",
                         model_response=[raw], image_history={"img_1": (200, 100)},
                         meta_data={"idx": "test", "text": "Question"}, conversation=[])
        controller = self.Controller()
        controller.model_mode = "general"
        controller.available_models = ["Crop", "Point"]
        controller.tp_model = self.adapter
        controller.manager = SimpleNamespace(get_current_batch=lambda: [item])
        controller.append_conversation_fn = lambda conversation, **turn: conversation + [turn]
        return controller, item

    def test_canonical_and_legacy_missing_close_recover_without_rewriting_raw(self):
        for field in ("arguments", "parameters"):
            call = copy.deepcopy(self.call)
            call[field] = call.pop("arguments")
            raw = self.raw(call) + "\n"
            controller, item = self.controller(raw)
            controller.batch_parse_tool_config()
            self.assertEqual(item.model_response, [raw])
            self.assertEqual(item.tool_cfg[0][0]["API_name"], "Crop")
            self.assertEqual(item.tool_cfg[0][0]["call_id"], "call_001")
            self.assertEqual(json.loads(item.tool_cfg[0][0]["API_params"]["coordinates"]),
                             [20, 20, 120, 80])
            event = item.event_trace[-1]
            self.assertTrue(event["parse_success"])
            self.assertIn("missing_tool_call_close_tag", event["parser_repairs"])
            self.assertIsNone(event["parse_error"])

    def test_closed_calls_have_no_missing_close_repair(self):
        result = self.Controller().extract_tool_call(self.raw(close=True))[0]
        self.assertNotIn("missing_tool_call_close_tag", result.get("_parser_repairs", []))

    def test_repaired_call_reaches_tool_manager_and_returns_real_observation(self):
        # Fake only the external worker/image transport; use production parser,
        # coordinate conversion, executor, trace recording and prompt formatter.
        controller, item = self.controller(self.raw())
        invoked = []
        def worker(name, params):
            invoked.append((name, params))
            return {"status": "success", "text": "worker observation"}
        controller.tool_manager = SimpleNamespace(call_tool=worker)
        controller.image_keys = ["image"]
        controller.batch_parse_tool_config()
        controller.batch_get_tool_response()
        controller.batch_tool_response_to_next_round_input()
        self.assertEqual(invoked, [("Crop", {
            "image": "test-image-bytes", "coordinates": "[20,20,120,80]"})])
        self.assertEqual(item.tool_cfg[0][0]["API_params"]["image"], "img_1")
        self.assertEqual(item.event_trace[-1]["type"], "tool_result")
        self.assertEqual(item.event_trace[-1]["status"], "success")
        self.assertIn("worker observation", item.new_round_input[-1]["text"])
        self.assertTrue(item.new_round_input[-1]["text"].startswith("<tool_result>"))

    def test_legacy_closed_python_literal_fenced_calls_still_work(self):
        raw = "<tool_call>```json\n{'name':'Crop','parameters':{'image':'img_1'}}\n```</tool_call>"
        result = self.Controller().extract_tool_call(raw)[0]
        self.assertEqual(result["_parser_repairs"],
                         ["python_literal_tool_call", "markdown_code_fence"])

    def test_missing_close_rejects_ambiguous_or_incomplete_payload(self):
        payload = json.dumps(self.call)
        bad = [payload[:-1], payload + " continuing", payload + payload,
               "[" + payload + "]", "```json\n" + payload + "\n```",
               payload + "<tool_call>", payload + "<answer>A</answer>",
               payload.replace('"name": "Crop"', '"name":"Crop","name":"Point"'),
               payload.replace("0.1", "NaN"), payload.replace("0.1", "Infinity"),
               payload.replace("0.1", "1e999"),
               json.dumps(dict(self.call, parameters={})),
               json.dumps(dict(self.call, arguments=json.dumps(self.call["arguments"]))),
               json.dumps(dict(self.call, id=12)), json.dumps(dict(self.call, extra=True)),
               json.dumps({"function": self.call})]
        for value in bad:
            with self.subTest(payload=value):
                self.assertIsNone(self.Controller().extract_tool_call("<tool_call>" + value))
        for prefix in ("<think>quoted example:", "<answer>A</answer>", "<image_start>"):
            with self.subTest(prefix=prefix):
                self.assertIsNone(self.Controller().extract_tool_call(prefix + "<tool_call>" + payload))

    def test_repaired_calls_cannot_guess_tools_images_or_coordinates(self):
        calls = [dict(self.call, name="NotAvailable")]
        for override in ({"image": "img_2"}, {"image": ["img_1"]},
                         {"coordinates": [0, 0, 2, 1]}, {"coordinates": None}):
            calls.append(dict(self.call, arguments=dict(self.call["arguments"], **override)))
        for call in calls:
            with self.subTest(call=call):
                controller, item = self.controller(self.raw(call))
                controller.batch_parse_tool_config()
                self.assertEqual(item.tool_cfg, [None])
                self.assertFalse(item.event_trace[-1]["parse_success"])
                self.assertTrue(item.event_trace[-1]["parse_error"])
                self.assertIn("missing_tool_call_close_tag", item.event_trace[-1]["parser_repairs"])

    def test_failed_parse_is_explicit_error_not_imaginary_tool_observation(self):
        controller, item = self.controller(self.raw()[:-1])
        controller.batch_parse_tool_config()
        item.tool_response = [None]
        controller.batch_tool_response_to_next_round_input()
        text = item.new_round_input[-1]["text"]
        payload = json.loads(text.split("<tool_result>")[1].split("</tool_result>")[0])
        self.assertEqual(payload["status"], "error")
        self.assertEqual(payload["error_code"], "TOOL_CALL_NOT_EXECUTED")
        self.assertEqual(payload["available_images"], ["img_1"])
        self.assertIn("no new image was added", payload["message"])
        self.assertIn("</tool_call>", payload["message"])
        self.assertIsNone(item.new_round_input[-1]["image"])
        self.assertEqual(item.image_history, {"img_1": (200, 100)})
        self.assertEqual(item.event_trace[-1]["action"], "tool_call_not_executed")
        self.assertEqual(item.current_round, 1)  # No free retry / budget reset.

    def test_no_attempt_offers_generation_when_enabled(self):
        # A response with no tool attempt draws a continuation rather than a
        # failure observation. In unified mode it must keep generation available.
        self.adapter.enable_image_generation = True
        expected = route_prompts().continuation_prompt(True)
        controller, item = self.controller("I am considering the answer.")
        controller.batch_parse_tool_config()
        item.tool_response = [None]
        controller.batch_tool_response_to_next_round_input()
        self.assertEqual(item.new_round_input[-1]["text"], expected)
        self.assertIn("<image_start>", item.new_round_input[-1]["text"])
        self.assertEqual(item.event_trace, [])

    def test_no_attempt_omits_generation_when_disabled(self):
        controller, item = self.controller("I am considering the answer.")
        controller.batch_parse_tool_config()
        item.tool_response = [None]
        controller.batch_tool_response_to_next_round_input()
        prompt = item.new_round_input[-1]["text"]
        self.assertEqual(prompt, route_prompts().continuation_prompt(False))
        self.assertIn("<tool_call>", prompt)
        self.assertNotIn("<image_start>", prompt)

    def test_default_continuation_offers_all_routes(self):
        # The nudge must not point only at tools after an untagged answer: all
        # three actions have to be named, and answering has to read as one of
        # them rather than as a failure to continue. Asserting the tags rather
        # than one fixed sentence keeps this about the contract, not the
        # wording. Archived runs retain their own recorded text.
        prompt = route_prompts().continuation_prompt(True)
        self.assertIn("<answer>", prompt)
        self.assertIn("<tool_call>", prompt)
        self.assertIn("<image_start>", prompt)
        self.assertIn("complete action", prompt)

    def test_recovery_does_not_disable_twelve_round_budget(self):
        controller, item = self.controller(self.raw())
        item.current_round = 12
        self.assertEqual(controller._final_answer_prompt_reason(item), "tool_round_budget_exhausted")

    def test_canonical_prompt_answer_and_tool_result_with_generation_disabled(self):
        definitions = {"Crop": "Crop description", "Point": "Point description"}
        self.adapter.set_tool_system_prompt(definitions, list(definitions))
        prompt = self.adapter.system_prompt
        self.assertIn('<answer>...</answer>', prompt)
        self.assertIn('"id":"call_NNN","name":"ToolName","arguments":{...}', prompt)
        self.assertIn("close with </tool_call>", prompt)
        self.assertIn("Internal image generation is disabled", prompt)
        self.assertIn("<tool_result>...</tool_result>", prompt)
        self.assertIn("Available tool definitions:\n\n", prompt)
        self.assertIn("<answer>A</answer>", self.adapter.final_answer_only_prompt())

    def test_both_final_tags_finish_and_extract_same_answer(self):
        for tag in ("answer", "response"):
            raw = f"<think>Evidence checked.</think><{tag}>\\boxed{{B}}</{tag}>"
            manager = self.Manager(batch_size=1, max_rounds=12)
            item = self.Item(max_rounds=12, current_round=1, status="processing",
                             model_response=[raw], meta_data={"idx": "test"})
            manager.dynamic_batch = [item]
            manager.update_item_status()
            self.assertEqual(item.status, "finished")
            self.assertEqual(manager.extract_final_answer(raw, "vstar"), "B")


if __name__ == "__main__":
    unittest.main()
