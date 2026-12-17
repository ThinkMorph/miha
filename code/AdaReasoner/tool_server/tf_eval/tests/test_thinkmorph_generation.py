import json
import unittest

from PIL import Image

from inferencer import InterleaveInferencer
from tool_server.utils.prompts import crop_instruction, one_tool_call_wo_toollist
from tool_server.visual_search_protocol import (
    CROP_COORDINATE_MODE_ABSOLUTE,
    CROP_COORDINATE_MODE_RELATIVE,
)
from prompt_protocol import (
    build_joint_visual_search_sft_prompt,
    build_unified_system_prompt,
)
from tool_server.tf_eval.models.thinkmorph_bagel import ThinkMorphBagel
from tool_server.tf_eval.tasks.vsp.task import evaluate_function
from tool_server.tf_eval.tool_inferencer.base_inferencer import BaseToolInferencer
from tool_server.tf_eval.tool_inferencer.dynamic_batch_manager.dynamic_batch_manager import (
    DynamicBatchItem,
    DynamicBatchManager,
)


class _IdentityVaeTransform:
    @staticmethod
    def resize_transform(image):
        return image


class _FakeInterleaveInferencer:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.vae_transform = _IdentityVaeTransform()
        self.generated_image = Image.new("RGB", (32, 24), "white")
        self.gen_image_calls = []
        self.text_updates = []
        self.gen_text_calls = []

    @staticmethod
    def init_gen_context():
        return {"events": []}

    def update_context_text(self, text, context):
        self.text_updates.append(text)
        context["events"].append(("text", text))
        return context

    @staticmethod
    def update_context_image(image, context, vae=True, vit=True):
        context["events"].append(("image", image.size, vae, vit))
        return context

    def gen_text(self, context, **kwargs):
        del context
        self.gen_text_calls.append(kwargs)
        return self.outputs.pop(0)

    def gen_image(self, image_shape, context, **kwargs):
        del context
        self.gen_image_calls.append((image_shape, kwargs))
        return self.generated_image


class ThinkMorphGenerationTests(unittest.TestCase):
    def _make_adapter(self, outputs):
        adapter = object.__new__(ThinkMorphBagel)
        adapter.enable_image_generation = True
        adapter.tool_prompt_protocol = "unified"
        adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_ABSOLUTE
        adapter.inferencer = _FakeInterleaveInferencer(outputs)
        adapter.generation_config = {
            "max_new_tokens": 64,
            "do_sample": False,
            "temperature": 1.0,
        }
        adapter.generation_timeout_seconds = 0
        adapter.max_internal_image_rounds = 2
        adapter.image_seed_base = 42
        adapter.image_generation_config = {
            "num_timesteps": 4,
            "timestep_shift": 3.0,
            "cfg_text_scale": 3.0,
            "cfg_img_scale": 1.5,
            "cfg_interval": (0.4, 1.0),
            "cfg_renorm_min": 0.0,
            "cfg_renorm_type": "global",
        }
        return adapter

    def test_only_unclosed_image_start_requests_generation(self):
        self.assertTrue(
            ThinkMorphBagel._requests_image_generation(
                "<think>visualize</think><image_start>"
            )
        )
        self.assertFalse(
            ThinkMorphBagel._requests_image_generation(
                "<image_start><image_end><answer>done</answer>"
            )
        )
        self.assertFalse(ThinkMorphBagel._requests_image_generation("plain text"))

    def test_generate_resolves_image_and_keeps_it_in_adaeval_history(self):
        adapter = self._make_adapter(
            [
                "<think>visualize</think><image_start>",
                "<image_end><answer>R,R,D</answer>",
            ]
        )
        source_image = Image.new("RGB", (40, 30), "black")
        item = DynamicBatchItem(
            max_rounds=3,
            current_round=0,
            meta_data={"idx": "sample-1"},
            conversation=[
                {"role": "system", "type": "text", "content": "system"},
                {"role": "user", "type": "image", "content": source_image},
                {"role": "user", "type": "text", "content": "question"},
            ],
            image_history={"img_1": source_image},
        )

        adapter.generate([item])

        self.assertEqual(
            item.model_response,
            [
                "<think>visualize</think><image_start>"
                "<image_end><answer>R,R,D</answer>"
            ],
        )
        self.assertEqual(item.generated_image_keys, ["img_2"])
        self.assertIs(item.image_history["img_2"], adapter.inferencer.generated_image)
        self.assertEqual(
            [segment["type"] for segment in item.conversation[-3:]],
            ["text", "generated_image", "text"],
        )
        self.assertEqual(len(adapter.inferencer.gen_image_calls), 1)
        self.assertEqual(item.event_trace[0]["type"], "generation_attempt")
        self.assertEqual(item.event_trace[1]["type"], "generation_result")
        self.assertEqual(item.event_trace[1]["status"], "success")
        self.assertEqual(item.event_trace[0]["seed"], item.event_trace[1]["seed"])

    def test_final_answer_turn_forbids_tool_and_image_control_sequences(self):
        adapter = self._make_adapter(
            ["<think>done</think><response>\\boxed{A}</response>"]
        )
        item = DynamicBatchItem(
            max_rounds=6,
            current_round=4,
            meta_data={"idx": "forced-final"},
            conversation=[
                {"role": "system", "type": "text", "content": "system"},
                {"role": "user", "type": "text", "content": "final now"},
            ],
            model_response=["tool"] * 4,
            final_answer_prompted_after_response_count=4,
            final_answer_prompt_reason="repeated_crop_call",
        )

        adapter.generate([item])

        self.assertEqual(
            adapter.inferencer.gen_text_calls[-1]["forbidden_text_sequences"],
            ["<tool_call>", "<image_start>"],
        )
        self.assertEqual(
            item.event_trace[-1]["action"], "constrain_final_decoding"
        )

    def test_native_thinkmorph_and_adaeval_use_same_prompt_and_result(self):
        tool_definitions = {
            "Point": '{"type":"function","function":{"name":"Point"}}',
            "Draw2DPath": (
                '{"type":"function","function":{"name":"Draw2DPath"}}'
            ),
        }
        system_prompt = build_unified_system_prompt(
            tool_definitions=tool_definitions,
            enable_tools=True,
            enable_image_generation=True,
        )
        dataset_sample = {
            "image": Image.new("RGB", (40, 30), "black"),
            "text": "Find a safe route.",
        }
        decoded_text = [
            "<think>visualize</think><image_start>",
            "<image_end><think>done</think><answer>R,R,D</answer>",
        ]

        native_inferencer = _FakeInterleaveInferencer(decoded_text)
        native_outputs = InterleaveInferencer.interleave_inference(
            native_inferencer,
            [dataset_sample["image"], dataset_sample["text"]],
            system_prompt=system_prompt,
            max_think_token_n=64,
            do_sample=False,
            text_temperature=1.0,
            cfg_text_scale=3.0,
            cfg_img_scale=1.5,
            cfg_interval=(0.4, 1.0),
            timestep_shift=3.0,
            num_timesteps=4,
            cfg_renorm_min=0.0,
            cfg_renorm_type="global",
            max_rounds=2,
        )

        adaeval_adapter = self._make_adapter(decoded_text)
        adaeval_adapter.set_tool_system_prompt(
            tool_definitions=tool_definitions,
            tool_names=list(tool_definitions),
        )
        self.assertEqual(adaeval_adapter.system_prompt, system_prompt)
        self.assertNotIn("Available tools:", system_prompt)
        self.assertTrue(
            system_prompt.endswith("\n".join(tool_definitions.values()))
        )
        self.assertIn("Available tool definitions:\n\n", system_prompt)
        conversation = adaeval_adapter.generate_conversation_fn(
            dataset_sample["text"], [dataset_sample["image"]]
        )
        item = DynamicBatchItem(
            max_rounds=3,
            current_round=0,
            meta_data={"idx": "parity-sample"},
            conversation=conversation,
            image_history={"img_1": dataset_sample["image"]},
        )
        adaeval_adapter.generate([item])

        native_text = "".join(
            output for output in native_outputs if isinstance(output, str)
        )
        native_images = [
            output for output in native_outputs if isinstance(output, Image.Image)
        ]
        self.assertEqual(item.model_response[-1], native_text)
        self.assertEqual(len(native_images), 1)
        self.assertEqual(
            item.image_history["img_2"].tobytes(), native_images[0].tobytes()
        )
        self.assertIn(system_prompt, native_inferencer.text_updates)
        self.assertIn(system_prompt, adaeval_adapter.inferencer.text_updates)

    def test_answer_tag_finishes_and_extracts_like_response_tag(self):
        manager = DynamicBatchManager(batch_size=1, if_use_tool=True)
        item = DynamicBatchItem(
            max_rounds=3,
            current_round=0,
            status="pending",
            meta_data={"idx": "sample-2"},
            model_response=["<answer>\\boxed{Yes}</answer>"],
        )
        manager.dynamic_batch = [item]

        manager.update_item_status()

        self.assertEqual(item.status, "finished")
        self.assertEqual(
            manager.extract_final_answer(item.model_response[-1], "vsp"), "Yes"
        )

    def test_direct_vstar_option_finishes_without_an_extra_tool_round(self):
        manager = DynamicBatchManager(
            batch_size=1,
            if_use_tool=True,
            accept_direct_option_answers=True,
        )
        item = DynamicBatchItem(
            max_rounds=6,
            current_round=0,
            status="pending",
            meta_data={"idx": "direct-option"},
            model_response=["<think>I can answer directly.</think> (b)."],
        )
        manager.dynamic_batch = [item]

        manager.update_item_status()

        self.assertEqual(item.status, "finished")
        self.assertEqual(
            manager.extract_final_answer(item.model_response[-1], "vstar"), "B"
        )
        self.assertEqual(
            item.event_trace[-1]["action"], "accept_direct_option_answer"
        )

    def test_forced_final_attempt_stops_even_if_model_calls_tool_again(self):
        manager = DynamicBatchManager(
            batch_size=1,
            if_use_tool=True,
            accept_direct_option_answers=True,
        )
        item = DynamicBatchItem(
            max_rounds=6,
            current_round=2,
            status="processing",
            meta_data={"idx": "noncompliant-final"},
            model_response=[
                "<tool_call>{}</tool_call>",
                "<tool_call>{}</tool_call>",
                "<tool_call>{}</tool_call>",
            ],
            final_answer_prompted_after_response_count=2,
            final_answer_prompt_reason="repeated_crop_call",
        )
        manager.dynamic_batch = [item]

        manager.update_item_status()

        self.assertEqual(item.status, "finished")
        self.assertEqual(
            item.event_trace[-1],
            {
                "round": 2,
                "type": "controller",
                "action": "stop_after_final_answer_prompt",
                "reason": "repeated_crop_call",
                "status": "noncompliant",
            },
        )

    def test_controller_detects_exact_repeated_crop_and_forces_final_prompt(self):
        inferencer = object.__new__(BaseToolInferencer)
        adapter = object.__new__(ThinkMorphBagel)
        adapter.tool_prompt_protocol = "ada_native_crop"
        inferencer.tp_model = adapter
        inferencer.model_mode = "general"
        inferencer.min_image_size = 30
        inferencer.max_image_size = 9000
        inferencer.max_ratio = 150
        inferencer.append_conversation_fn = adapter.append_conversation_fn

        repeated_call = [
            {
                "API_name": "Crop",
                "API_params": {
                    "image": "img_1",
                    "coordinates": "[0,0,40,30]",
                },
            }
        ]
        item = DynamicBatchItem(
            max_rounds=6,
            current_round=2,
            status="processing",
            meta_data={"idx": "repeat-crop", "text": "question"},
            conversation=[],
            model_response=["call one", "call two"],
            tool_cfg=[repeated_call, repeated_call],
            tool_response=[None, None],
        )
        manager = DynamicBatchManager(batch_size=1)
        manager.dynamic_batch = [item]
        inferencer.manager = manager

        inferencer.batch_tool_response_to_next_round_input()

        self.assertEqual(
            item.final_answer_prompt_reason, "repeated_crop_call"
        )
        self.assertIn("Do not call any tool", item.new_round_input[-1]["text"])
        self.assertIn("<response>\\boxed{A}</response>", item.new_round_input[-1]["text"])
        self.assertEqual(item.event_trace[-1]["action"], "force_final_answer")

    def test_controller_forces_final_after_full_tool_budget(self):
        inferencer = object.__new__(BaseToolInferencer)
        item = DynamicBatchItem(
            max_rounds=6,
            current_round=6,
            tool_cfg=[None] * 6,
        )

        self.assertEqual(
            inferencer._final_answer_prompt_reason(item),
            "tool_round_budget_exhausted",
        )

    def test_tool_parser_accepts_unified_and_legacy_argument_fields(self):
        parser = object.__new__(BaseToolInferencer)
        unified = parser.extract_tool_call(
            '<tool_call>{"id":"call_001","name":"Point",'
            '"arguments":{"image":"img_1"}}</tool_call>'
        )
        legacy = parser.extract_tool_call(
            '<tool_call>{"name":"Point",'
            '"parameters":{"image":"img_1"}}</tool_call>'
        )

        self.assertEqual(unified[0]["id"], "call_001")
        self.assertEqual(unified[0]["parameters"], {"image": "img_1"})
        self.assertEqual(legacy[0]["parameters"], {"image": "img_1"})

    def test_tool_parser_audits_safe_format_repairs(self):
        parser = object.__new__(BaseToolInferencer)
        repaired = parser.extract_tool_call(
            "<tool_call>```json\n"
            "{'name':'Crop','arguments':'{\"image\":\"img_1\","
            "\"coordinates\":[1,2,20,30]}'}\n"
            "```</tool_call>"
        )

        self.assertEqual(repaired[0]["name"], "Crop")
        self.assertEqual(
            repaired[0]["parameters"],
            {"image": "img_1", "coordinates": [1, 2, 20, 30]},
        )
        self.assertEqual(
            repaired[0]["_parser_repairs"],
            [
                "arguments_to_parameters",
                "json_string_parameters",
                "python_literal_tool_call",
                "markdown_code_fence",
            ],
        )

    def test_ada_native_crop_uses_exact_sft_prompt_and_observation(self):
        adapter = object.__new__(ThinkMorphBagel)
        adapter.enable_image_generation = False
        adapter.tool_prompt_protocol = "ada_native_crop"
        adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_ABSOLUTE
        adapter.set_tool_system_prompt(
            tool_definitions={"Crop": "unused-runtime-definition"},
            tool_names=["Crop"],
        )

        self.assertEqual(
            adapter.system_prompt,
            one_tool_call_wo_toollist.replace(
                "{tool_list}", crop_instruction
            ).strip(),
        )
        observation = adapter.format_tool_observation(
            tool_cfg=[{"API_name": "Crop"}],
            tool_response={
                "tool_response_from": "Crop",
                "status": "success",
                "message": "Image cropped successfully using absolute coordinates.",
                "image_dimensions_pixels": {"width": 20, "height": 10},
                "error_code": 0,
            },
        )
        self.assertNotIn("<tool_result>", observation)
        self.assertEqual(json.loads(observation)["tool_response_from"], "Crop")

    def test_joint_sft_crop_uses_training_prompt_and_plain_observation(self):
        adapter = object.__new__(ThinkMorphBagel)
        adapter.enable_image_generation = True
        adapter.tool_prompt_protocol = "joint_sft_crop"
        adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_ABSOLUTE
        adapter.set_tool_system_prompt(
            tool_definitions={"Crop": "unused-runtime-definition"},
            tool_names=["Crop"],
        )

        self.assertEqual(
            adapter.system_prompt, build_joint_visual_search_sft_prompt()
        )
        self.assertIn("<image_start>", adapter.system_prompt)
        self.assertIn('"name":"Crop","parameters"', adapter.system_prompt)
        observation = adapter.format_tool_observation(
            tool_cfg=[{"API_name": "Crop"}],
            tool_response={"status": "success", "error_code": 0},
        )
        self.assertNotIn("<tool_result>", observation)
        self.assertEqual(json.loads(observation)["tool_response_from"], "Crop")

    def test_legacy_minio3_grounding_is_normalized_to_crop(self):
        source_image = Image.new("RGB", (200, 100), "black")
        adapter = object.__new__(ThinkMorphBagel)
        adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_ABSOLUTE
        normalized = adapter.normalize_tool_call(
            {
                "id": "call_001",
                "name": "grounding",
                "parameters": {
                    "bbox_2d": [0.1, 0.2, 0.5, 0.8],
                    "source": "original_image",
                },
            },
            image_history={"img_1": source_image},
        )

        self.assertEqual(normalized["name"], "Crop")
        self.assertEqual(normalized["normalized_from"], "grounding")
        self.assertEqual(
            normalized["parameters"],
            {"image": "img_1", "coordinates": "[20,20,100,80]"},
        )

    def test_legacy_grounding_can_reference_previous_observation(self):
        adapter = object.__new__(ThinkMorphBagel)
        adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_ABSOLUTE
        normalized = adapter.normalize_tool_call(
            {
                "name": "grounding",
                "parameters": {
                    "bbox_2d": [0.0, 0.0, 1.0, 1.0],
                    "source": "observation_1",
                },
            },
            image_history={
                "img_1": Image.new("RGB", (200, 100), "black"),
                "img_2": Image.new("RGB", (80, 40), "white"),
            },
        )

        self.assertEqual(
            normalized["parameters"],
            {"image": "img_2", "coordinates": "[0,0,80,40]"},
        )

    def test_relative_crop_prompt_and_adapter_use_referenced_image(self):
        adapter = object.__new__(ThinkMorphBagel)
        adapter.enable_image_generation = True
        adapter.tool_prompt_protocol = "joint_sft_crop"
        adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_RELATIVE
        adapter.set_tool_system_prompt(
            tool_definitions={"Crop": "unused-runtime-definition"},
            tool_names=["Crop"],
        )

        self.assertIn("normalized decimals relative", adapter.system_prompt)
        self.assertNotIn(
            "Crop coordinates are absolute integer pixel coordinates",
            adapter.system_prompt,
        )
        normalized = adapter.normalize_tool_call(
            {
                "id": "call_002",
                "name": "Crop",
                "parameters": {
                    "image": "img_2",
                    "coordinates": "[0.25,0.1,0.75,0.9]",
                },
            },
            image_history={
                "img_1": Image.new("RGB", (1933, 1500), "black"),
                "img_2": Image.new("RGB", (200, 100), "white"),
            },
        )
        self.assertEqual(
            normalized["parameters"],
            {"image": "img_2", "coordinates": "[50,10,150,90]"},
        )

    def test_tool_observation_matches_unified_sft_envelope(self):
        adapter = object.__new__(ThinkMorphBagel)
        adapter.tool_prompt_protocol = "unified"
        observation = adapter.format_tool_observation(
            tool_cfg=[{"call_id": "call_001", "API_name": "Point"}],
            tool_response={
                "tool_response_from": "Point",
                "status": "success",
                "point": [12, 34],
            },
        )
        self.assertEqual(
            observation,
            '<tool_result>{"id":"call_001","name":"Point",'
            '"status":"success","point":[12,34]}</tool_result>\n',
        )

    def test_vsp_reports_accuracy_by_generation_route(self):
        results = [
            {
                "idx": "generated-correct",
                "results": {
                    "final_answer": "Yes",
                    "generated_image_keys": ["img_2"],
                    "tool_cfg": [],
                },
            },
            {
                "idx": "tool-wrong",
                "results": {
                    "final_answer": "Yes",
                    "generated_image_keys": [],
                    "tool_cfg": [[{"API_name": "Point"}]],
                },
            },
        ]
        meta_data = [
            {
                "idx": "generated-correct",
                "task_type": "verify",
                "level": 1,
                "answer": "yes",
            },
            {
                "idx": "tool-wrong",
                "task_type": "verify",
                "level": 1,
                "answer": "no",
            },
        ]

        metrics = evaluate_function(results, meta_data)

        self.assertEqual(
            metrics["route_results"]["image_generation"],
            # No model_response is recorded here, so nothing passes strict.
            {"correct": 1, "strict_correct": 0, "total": 1,
             "accuracy": 1.0, "strict_accuracy": 0.0},
        )
        self.assertEqual(
            metrics["route_results"]["tool"],
            {"correct": 0, "strict_correct": 0, "total": 1,
             "accuracy": 0.0, "strict_accuracy": 0.0},
        )
        self.assertEqual(metrics["overall_accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
