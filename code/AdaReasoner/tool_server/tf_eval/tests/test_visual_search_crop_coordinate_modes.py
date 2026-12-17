import unittest

from PIL import Image

from prompt_protocol import (
    build_ada_native_crop_system_prompt,
    build_joint_visual_search_sft_prompt,
)
from tool_server.tf_eval.models.thinkmorph_bagel import ThinkMorphBagel
from tool_server.utils.prompts import crop_instruction, one_tool_call_wo_toollist
from tool_server.visual_search_protocol import (
    CROP_COORDINATE_MODE_ABSOLUTE,
    CROP_COORDINATE_MODE_RELATIVE,
)


class VisualSearchCropCoordinateModeTests(unittest.TestCase):
    @staticmethod
    def make_adapter(coordinate_mode):
        adapter = object.__new__(ThinkMorphBagel)
        adapter.crop_coordinate_mode = coordinate_mode
        return adapter

    def test_absolute_mode_preserves_canonical_crop_exactly(self):
        adapter = self.make_adapter(CROP_COORDINATE_MODE_ABSOLUTE)
        call = {
            "id": "call_001",
            "name": "Crop",
            "parameters": {
                "image": "img_1",
                "coordinates": "[20,20,100,80]",
            },
        }

        normalized = adapter.normalize_tool_call(
            call,
            image_history={"img_1": Image.new("RGB", (200, 100), "black")},
        )

        self.assertIs(normalized, call)
        self.assertEqual(
            normalized["parameters"]["coordinates"], "[20,20,100,80]"
        )

    def test_relative_mode_converts_against_img_1(self):
        adapter = self.make_adapter(CROP_COORDINATE_MODE_RELATIVE)

        normalized = adapter.normalize_tool_call(
            {
                "id": "call_001",
                "name": "Crop",
                "parameters": {
                    "image": "img_1",
                    "coordinates": "[0.85,0.75,0.95,0.9]",
                },
            },
            image_history={"img_1": Image.new("RGB", (1933, 1500), "black")},
        )

        self.assertEqual(
            normalized["parameters"],
            {"image": "img_1", "coordinates": "[1643,1125,1836,1350]"},
        )
        self.assertEqual(
            normalized["coordinate_conversion"]["source_image_size"],
            {"width": 1933, "height": 1500},
        )

    def test_relative_mode_converts_against_recursive_img_2(self):
        adapter = self.make_adapter(CROP_COORDINATE_MODE_RELATIVE)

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
        self.assertEqual(
            normalized["coordinate_conversion"]["source_image"], "img_2"
        )

    def test_relative_mode_rejects_invalid_normalized_box(self):
        adapter = self.make_adapter(CROP_COORDINATE_MODE_RELATIVE)
        with self.assertRaisesRegex(ValueError, "must satisfy"):
            adapter.normalize_tool_call(
                {
                    "name": "Crop",
                    "parameters": {
                        "image": "img_1",
                        "coordinates": "[0.8,0.7,1.2,0.9]",
                    },
                },
                image_history={"img_1": Image.new("RGB", (200, 100), "black")},
            )

    def test_relative_observation_reports_model_facing_and_executed_coordinates(self):
        adapter = self.make_adapter(CROP_COORDINATE_MODE_RELATIVE)
        adapter.tool_prompt_protocol = "unified"
        conversion = {
            "mode": CROP_COORDINATE_MODE_RELATIVE,
            "requested_coordinates": [0.1, 0.2, 0.5, 0.8],
            "source_image": "img_1",
            "source_image_size": {"width": 200, "height": 100},
            "executed_coordinates_pixels": [20, 20, 100, 80],
        }

        observation = adapter.format_tool_observation(
            tool_cfg=[
                {
                    "call_id": "call_001",
                    "API_name": "Crop",
                    "coordinate_conversion": conversion,
                }
            ],
            tool_response={
                "tool_response_from": "Crop",
                "status": "success",
                "message": "Image cropped successfully using absolute coordinates.",
                "image_dimensions_pixels": {"width": 80, "height": 60},
                "error_code": 0,
            },
        )

        self.assertIn('"coordinate_mode":"relative_0_1"', observation)
        self.assertIn('"executed_coordinates_pixels":[20,20,100,80]', observation)
        self.assertIn('"source_image_dimensions_pixels":{"width":200', observation)
        self.assertNotIn("using absolute coordinates", observation)

    def test_absolute_prompt_is_byte_compatible_with_existing_ada_prompt(self):
        expected = one_tool_call_wo_toollist.replace(
            "{tool_list}", crop_instruction
        ).strip()
        self.assertEqual(
            build_ada_native_crop_system_prompt(
                CROP_COORDINATE_MODE_ABSOLUTE
            ),
            expected,
        )

    def test_relative_prompts_explain_referenced_image_coordinate_system(self):
        ada_prompt = build_ada_native_crop_system_prompt(
            CROP_COORDINATE_MODE_RELATIVE
        )
        joint_prompt = build_joint_visual_search_sft_prompt(
            CROP_COORDINATE_MODE_RELATIVE
        )
        for prompt in (ada_prompt, joint_prompt):
            self.assertIn("0 <= x_min < x_max <= 1", prompt)
            self.assertIn("image", prompt)
        self.assertNotIn(
            "All image coordinates used must be in absolute pixel values",
            ada_prompt,
        )


if __name__ == "__main__":
    unittest.main()
