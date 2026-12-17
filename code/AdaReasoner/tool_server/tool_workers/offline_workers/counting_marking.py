"""Process-local MarkPoints for the Counting 10-12 protocol (counting_protocol.py).

The model-facing arguments are already the worker's: points and region stay in [0, 1] of the referenced image, so
no pixel conversion happens before execution. Rendering and messages come from counting_protocol, which the data
build also uses. The image arrives and leaves through pil_to_base64 (JPEG), as in chart_marking.py.
"""

from __future__ import annotations

import copy

from tool_server.counting_protocol import MARKPOINTS_TOOL, parse_points, parse_region, render, success_message
from tool_server.tool_workers.offline_workers.base_offline_worker import BaseOfflineWorker
from tool_server.utils.error_codes import SUCCESS
from tool_server.utils.utils import load_image, pil_to_base64


class MarkPoints(BaseOfflineWorker):
    def __init__(self):
        super().__init__(model_name="MarkPoints")
        self.instruction = copy.deepcopy(MARKPOINTS_TOOL)

    def verify_tool_parameter(self, params):
        try:
            extra = set(params) - {"image", "points", "region"}
            if extra:
                raise ValueError(f"unexpected parameters {sorted(extra)}")
            image = load_image(params["image"]).convert("RGB")
            points = parse_points(params["points"])
            region = parse_region(params.get("region"))
            return {"params_qualified_reward": 1, "params_qualified": True,
                    "new_params": {"image": image, "points": points, "region": region}}
        except Exception as error:
            return {"params_qualified_reward": 0, "params_qualified": False, "error_info": str(error),
                    "new_params": None}

    def _execute(self, params):
        out, inside = render(params["image"], params["points"], params["region"])
        return {"status": "success", "edited_image": pil_to_base64(out),
                "message": success_message(len(params["points"]), params["region"], inside),
                "image_dimensions_pixels": {"width": out.width, "height": out.height}, "error_code": SUCCESS}
