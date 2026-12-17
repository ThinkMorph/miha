"""Process-local compatibility tools for the seven-tool visual-search protocol.

The original AdaEval seven-tool setup served Point, OCR, and Crop through HTTP
workers. Visual-search evaluation intentionally runs without a
controller, so the tools in this module expose the same schemas through the
in-process ``ToolManager``. Crop is fully implemented locally. Point and OCR
remain selectable and return an immediate, structured failure because this
runtime has no process-local backend for them; importantly, they never fall
back to a network controller or stall an evaluator waiting for one.
"""

from __future__ import annotations

import ast
import copy

from PIL import Image

from tool_server.tool_workers.offline_workers.base_offline_worker import (
    BaseOfflineWorker,
)
from tool_server.utils.error_codes import SUCCESS, TOOL_RUN_FAILED
from tool_server.utils.utils import load_image, pil_to_base64
from tool_server.visual_search_protocol import CROP_TOOL_DEFINITION


class Crop(BaseOfflineWorker):
    """Crop an image with AdaEval's absolute-pixel Crop schema."""

    def __init__(self):
        super().__init__(model_name="Crop")
        self.instruction = copy.deepcopy(CROP_TOOL_DEFINITION)

    @staticmethod
    def _parse_coordinates(value):
        if isinstance(value, str):
            value = ast.literal_eval(value)
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValueError(
                "coordinates must contain [x_min, y_min, x_max, y_max]"
            )
        if any(
            isinstance(item, bool) or not isinstance(item, (int, float))
            for item in value
        ):
            raise ValueError("coordinates must contain four numeric values")
        if all(0 <= float(item) <= 1 for item in value):
            raise ValueError(
                "normalized coordinates are not supported; use absolute pixels"
            )
        return [int(item) for item in value]

    def verify_tool_parameter(self, params):
        try:
            image = load_image(params["image"]).convert("RGB")
            coordinates = self._parse_coordinates(params["coordinates"])
            x_min, y_min, x_max, y_max = coordinates
            if not (
                0 <= x_min < x_max <= image.width
                and 0 <= y_min < y_max <= image.height
            ):
                raise ValueError(
                    f"coordinates {coordinates} are outside image size {image.size}"
                )
            return {
                "params_qualified_reward": 1,
                "params_qualified": True,
                "new_params": {"image": image, "coordinates": coordinates},
            }
        except Exception as error:
            return {
                "params_qualified_reward": 0,
                "params_qualified": False,
                "error_info": str(error),
                "new_params": None,
            }

    def _execute(self, params):
        image = params["image"]
        x_min, y_min, x_max, y_max = params["coordinates"]
        cropped = image.crop((x_min, y_min, x_max, y_max))

        # Match the existing Ada Crop worker's minimum-size behavior.
        width, height = cropped.size
        if width < 32 or height < 32:
            padded = Image.new("RGB", (max(width, 32), max(height, 32)), "white")
            padded.paste(
                cropped,
                ((padded.width - width) // 2, (padded.height - height) // 2),
            )
            cropped = padded

        width, height = cropped.size
        aspect_ratio = max(width, height) / min(width, height)
        if aspect_ratio > 200:
            if width > height:
                center = width // 2
                target = height * 200
                cropped = cropped.crop(
                    (
                        max(0, center - target // 2),
                        0,
                        min(width, center + target // 2),
                        height,
                    )
                )
            else:
                center = height // 2
                target = width * 200
                cropped = cropped.crop(
                    (
                        0,
                        max(0, center - target // 2),
                        width,
                        min(height, center + target // 2),
                    )
                )

        return {
            "status": "success",
            "edited_image": pil_to_base64(cropped),
            "message": "Image cropped successfully using absolute coordinates.",
            "image_dimensions_pixels": {
                "width": cropped.width,
                "height": cropped.height,
            },
            "error_code": SUCCESS,
        }


class _UnavailableLocalPerceptionTool(BaseOfflineWorker):
    """Expose an Ada schema locally without silently contacting an HTTP worker."""

    description = ""
    properties = {}
    required = []

    def __init__(self, model_name):
        super().__init__(model_name=model_name)
        self.instruction = {
            "type": "function",
            "function": {
                "name": self.model_name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.properties,
                    "required": self.required,
                },
            },
        }

    def _execute(self, params):
        del params
        return {
            "status": "failed",
            "message": (
                f"{self.model_name} has no process-local perception backend in "
                "this offline-only evaluation runtime."
            ),
            "error_code": TOOL_RUN_FAILED,
        }


class Point(_UnavailableLocalPerceptionTool):
    # Copied verbatim from the online Molmo Point worker's own instruction
    # (molmo_point_worker.MolmoPointWorker.instruction).  The whole purpose of
    # this stub is to present the same schema the controller-backed worker
    # would, so the model sees an identical system prompt whether or not the
    # perception backend is running.  Any drift here silently changes the
    # prompt hash and makes a run incomparable with one that served Point
    # online, so keep the two byte-for-byte identical.
    description = "Identify a point in the image based on a natural language description."
    properties = {
        "image": {
            "type": "string",
            "description": "The identifier of the image to edit, e.g., 'img_1'",
        },
        "description": {
            "type": "string",
            "description": (
                "A natural language description of the point of interest, "
                "e.g., 'the dog's nose', 'center of the clock', "
                "'the tallest tree'."
            ),
        },
    }
    required = ["image", "description"]

    def __init__(self):
        super().__init__(model_name="Point")


class OCR(_UnavailableLocalPerceptionTool):
    description = "Extract and localize text from an image using OCR."
    properties = {
        "image": {
            "type": "string",
            "description": "The identifier of the image to inspect, e.g., 'img_1'.",
        }
    }
    required = ["image"]

    def __init__(self):
        super().__init__(model_name="OCR")
