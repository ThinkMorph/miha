"""Process-local HighlightBox / DrawShape for the Chart Refocus 10-06 protocol (chart_protocol.py).

Same parameter structures as AdaReasoner's online workers (online_workers/highlight_box_worker.py,
draw_shape_worker.py): absolute pixels, HighlightBox bboxes = [[x_min, y_min, x_max, y_max], ...], DrawShape bboxes =
[{"shape": "rectangle", "coords": [...]}, ...]. The rendering is ReFocus's, as in the chart_sft_1006 corpus, not the
online workers' (alpha 128 fill; 2 px outline). The image arrives and leaves through pil_to_base64 (JPEG), the
transport the corpus simulated. Only rectangles: the corpus never draws another shape.
"""

from __future__ import annotations

import copy

from tool_server.chart_protocol import RENDER, success_message
from tool_server.tool_workers.offline_workers.base_offline_worker import BaseOfflineWorker
from tool_server.utils.error_codes import SUCCESS
from tool_server.utils.utils import load_image, pil_to_base64

_BOX = {"type": "array", "items": {"type": "integer"},
        "description": "Bounding box [x_min, y_min, x_max, y_max] in absolute pixel coordinates."}
_INSTRUCTION = {
    "HighlightBox": {
        "type": "function",
        "function": {
            "name": "HighlightBox",
            "description": "Highlight bounding box regions of the image with a light semi-transparent red overlay "
                           "(ReFocus style). Returns the edited image.",
            "parameters": {"type": "object",
                           "properties": {"image": {"type": "string", "description": "Image identifier, e.g. 'img_1'"},
                                          "bboxes": {"type": "array", "items": _BOX}},
                           "required": ["image", "bboxes"]},
        },
    },
    "DrawShape": {
        "type": "function",
        "function": {
            "name": "DrawShape",
            "description": "Draw red rectangular outlines (width 5, ReFocus style) at bounding box locations. "
                           "Returns the edited image.",
            "parameters": {"type": "object",
                           "properties": {"image": {"type": "string", "description": "Image identifier, e.g. 'img_1'"},
                                          "bboxes": {"type": "array", "items": {
                                              "type": "object",
                                              "properties": {"shape": {"type": "string", "enum": ["rectangle"]},
                                                             "coords": _BOX},
                                              "required": ["shape", "coords"]}}},
                           "required": ["image", "bboxes"]},
        },
    },
}


class _ChartMarking(BaseOfflineWorker):
    def __init__(self, name):
        super().__init__(model_name=name)
        self.instruction = copy.deepcopy(_INSTRUCTION[name])

    def _boxes(self, value):
        if not isinstance(value, list) or not value:
            raise ValueError("bboxes must be a non-empty list")
        boxes = []
        for item in value:
            if self.model_name == "DrawShape":
                if not isinstance(item, dict) or item.get("shape") != "rectangle":
                    raise ValueError("DrawShape draws rectangles: every item needs shape 'rectangle' and coords")
                item = item.get("coords")
            if (not isinstance(item, list) or len(item) != 4
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in item)):
                raise ValueError("every box must be four integer pixel coordinates [x_min, y_min, x_max, y_max]")
            boxes.append(list(item))
        return boxes

    def verify_tool_parameter(self, params):
        try:
            image = load_image(params["image"]).convert("RGB")
            boxes = self._boxes(params["bboxes"])
            for x0, y0, x1, y1 in boxes:
                if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                    raise ValueError(f"box {[x0, y0, x1, y1]} is outside image size {image.size}")
            return {"params_qualified_reward": 1, "params_qualified": True,
                    "new_params": {"image": image, "bboxes": boxes}}
        except Exception as error:
            return {"params_qualified_reward": 0, "params_qualified": False, "error_info": str(error),
                    "new_params": None}

    def _execute(self, params):
        out = RENDER[self.model_name](params["image"], params["bboxes"])
        return {"status": "success", "edited_image": pil_to_base64(out),
                "message": success_message(self.model_name, len(params["bboxes"])),
                "image_dimensions_pixels": {"width": out.width, "height": out.height}, "error_code": SUCCESS}


class HighlightBox(_ChartMarking):
    def __init__(self):
        super().__init__("HighlightBox")


class DrawShape(_ChartMarking):
    def __init__(self):
        super().__init__("DrawShape")
