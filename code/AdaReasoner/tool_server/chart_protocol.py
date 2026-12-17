"""Chart Refocus 10-06 tool surface (HighlightBox / DrawShape) for evaluation.

The chart_sft_1006 corpus (built by mllm/data_generation/chart/) trains the model on a model-facing call

    {"name": "HighlightBox" | "DrawShape",
     "arguments": {"image": "img_1", "bboxes": "[[x_min,y_min,x_max,y_max],...]"}}   # [0,1], relative to img_1

while AdaReasoner's HighlightBox / DrawShape workers take absolute pixels in their own parameter structures and render
in another style (alpha 128 fill; 2 px outline). As for the visual-search Crop (visual_search_protocol.py), the
model-facing call is converted here against the actual size of the referenced image, executed by the offline workers
in tool_workers/offline_workers/chart_marking.py (ReFocus rendering, as in training), and the observation is rebuilt
in the training layout.
"""

from __future__ import annotations

import json

from PIL import Image, ImageDraw

CHART_TOOLS = ("HighlightBox", "DrawShape")
COORDINATE_MODE = "relative_0_1"


# ---------------------------------------------------------------- rendering
# Port of ReFocus_Code/src/tools.py (zeyofu/ReFocus_Code@f1a4391), identical to chart/common.py of the data build:
# highlight = fill (255, 0, 0, 50) on an RGBA copy, alpha-composited; draw = red outline of width 5; both shrink the
# box by 2 px on every side.

def highlight_boxes(image: Image.Image, boxes_px) -> Image.Image:
    base = image.convert("RGBA")
    mask = base.copy()
    draw = ImageDraw.Draw(mask)
    for x1, y1, x2, y2 in boxes_px:
        draw.rectangle(((x1 + 2, y1 + 2), (x2 - 2, y2 - 2)), fill=(255, 0, 0, 50))
    return Image.alpha_composite(base, mask).convert("RGB")


def draw_boxes(image: Image.Image, boxes_px) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out, "RGBA")
    for x1, y1, x2, y2 in boxes_px:
        draw.rectangle(((x1 + 2, y1 + 2), (x2 - 2, y2 - 2)), outline="red", width=5)
    return out


RENDER = {"HighlightBox": highlight_boxes, "DrawShape": draw_boxes}


def success_message(name: str, n: int) -> str:
    """The message the corpus stores for a successful call."""
    verb = "Highlighted" if name == "HighlightBox" else "Drew red outlines around"
    return f"{verb} {n} region{'s' if n > 1 else ''} on the referenced image."


# ---------------------------------------------------------------- model-facing call -> worker call

def _parse_relative_boxes(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("bboxes must be a JSON list of [x_min, y_min, x_max, y_max] boxes") from error
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("bboxes must be a non-empty list of [x_min, y_min, x_max, y_max] boxes")
    boxes = []
    for box in value:
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in box)):
            raise ValueError("every box must contain four numbers [x_min, y_min, x_max, y_max]")
        x0, y0, x1, y1 = (float(v) for v in box)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError("box coordinates must satisfy 0 <= x_min < x_max <= 1 and 0 <= y_min < y_max <= 1")
        boxes.append([x0, y0, x1, y1])
    return boxes


def normalize_chart_tool_call(tool_call, image_sizes):
    """Convert a model-facing HighlightBox / DrawShape call to the absolute-pixel worker structure.

    Other tools pass through unchanged. Pixels are round(relative x width/height) of the referenced img_n, the rule
    the training corpus executed. Raises ValueError for calls the training tool definition does not allow.
    """
    name = tool_call.get("name")
    if name not in CHART_TOOLS:
        return tool_call
    parameters = tool_call.get("parameters", tool_call.get("arguments"))
    if not isinstance(parameters, dict) or set(parameters) != {"image", "bboxes"}:
        raise ValueError(f"{name} takes exactly the parameters image and bboxes")
    image_key = parameters["image"]
    if not isinstance(image_key, str) or image_key not in image_sizes:
        raise ValueError(f"{name} references missing image {image_key!r}")
    requested = _parse_relative_boxes(parameters["bboxes"])
    width, height = image_sizes[image_key]
    pixels = [[round(x0 * width), round(y0 * height), round(x1 * width), round(y1 * height)]
              for x0, y0, x1, y1 in requested]
    for box in pixels:
        if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError(f"box {box} collapses outside {image_key} size {(width, height)} after pixel conversion")
    normalized = dict(tool_call)
    normalized["parameters"] = {
        "image": image_key,
        # AdaReasoner's HighlightBox / DrawShape worker parameter structures.
        "bboxes": pixels if name == "HighlightBox" else [{"shape": "rectangle", "coords": b} for b in pixels],
    }
    normalized["coordinate_conversion"] = {
        "mode": COORDINATE_MODE,
        "requested_coordinates": requested,
        "source_image": image_key,
        "source_image_size": {"width": width, "height": height},
        "executed_coordinates_pixels": pixels,
    }
    return normalized


# ---------------------------------------------------------------- observation

def chart_observation_payload(call: dict, tool_response) -> dict:
    """The <tool_result> payload in the corpus layout:
    id, name, status, message, coordinate_mode, requested_coordinates, executed_coordinates_pixels, source_image,
    image_dimensions_pixels, error_code. Worker bookkeeping (tool_response_from, execution_time, tool_reward,
    edited_image) never reaches the model. Failures keep status, message and error_code."""
    payload = {"id": call.get("call_id", "call_unknown"), "name": call.get("API_name", "unknown")}
    if not isinstance(tool_response, dict):
        payload["result"] = tool_response
        return payload
    payload["status"] = tool_response.get("status", "failed")
    message = tool_response.get("message", tool_response.get("text"))
    if message is not None:
        payload["message"] = message
    conversion = call.get("coordinate_conversion")
    if conversion and payload["status"] == "success":
        payload["coordinate_mode"] = conversion["mode"]
        payload["requested_coordinates"] = conversion["requested_coordinates"]
        payload["executed_coordinates_pixels"] = conversion["executed_coordinates_pixels"]
        payload["source_image"] = conversion["source_image"]
    if "image_dimensions_pixels" in tool_response:
        payload["image_dimensions_pixels"] = tool_response["image_dimensions_pixels"]
    payload["error_code"] = tool_response.get("error_code", 1)
    return payload
