import ast
import re

import numpy as np
from PIL import Image

from tool_server.utils.server_utils import build_logger
from tool_server.utils.utils import load_image, pil_to_base64
from tool_server.tool_workers.offline_workers.base_offline_worker import BaseOfflineWorker
from tool_server.utils.error_codes import *

logger = build_logger("rearrange_tiles_worker")


def parse_layout(layout):
    """'2x2' / '1×3' / '3 x 1' -> (rows, columns)."""
    m = re.fullmatch(r"\s*(\d+)\s*[x×X*]\s*(\d+)\s*", str(layout))
    if not m:
        raise ValueError("layout must look like '2x2' (rows x columns)")
    rows, cols = int(m.group(1)), int(m.group(2))
    if rows < 1 or cols < 1 or rows * cols < 2:
        raise ValueError("layout must have at least two parts")
    return rows, cols


def parse_order(order, n):
    """'[2, 4, 3, 1]' or '2,4,3,1' or a list -> list of part numbers, a permutation of 1..n."""
    if isinstance(order, str):
        text = order.strip()
        order = ast.literal_eval(text) if text.startswith("[") else [x for x in re.split(r"[\s,]+", text) if x]
    order = [int(x) for x in order]
    if sorted(order) != list(range(1, n + 1)):
        raise ValueError(f"order must list each part number 1..{n} exactly once")
    return order


def split_tiles(image, rows, cols, strip_width=20):
    """Cut a puzzle whose parts are separated by white strips of `strip_width` pixels.

    Every part has the same size, so the part size follows from the image size. Raises if the
    size does not fit the layout or the strips are not white.
    """
    image = image.convert("RGB")
    width, height = image.size
    tile_w, rem_w = divmod(width - (cols - 1) * strip_width, cols)
    tile_h, rem_h = divmod(height - (rows - 1) * strip_width, rows)
    if rem_w or rem_h or tile_w <= 0 or tile_h <= 0:
        raise ValueError(f"image size {width}x{height} does not match a {rows}x{cols} layout "
                         f"with {strip_width}-pixel strips")
    pixels = np.asarray(image)
    for c in range(1, cols):
        x = c * tile_w + (c - 1) * strip_width
        if (pixels[:, x:x + strip_width].min(axis=2) >= 235).mean() < 0.9:
            raise ValueError("no white strip found between the parts; check the layout")
    for r in range(1, rows):
        y = r * tile_h + (r - 1) * strip_width
        if (pixels[y:y + strip_width].min(axis=2) >= 235).mean() < 0.9:
            raise ValueError("no white strip found between the parts; check the layout")
    step_x, step_y = tile_w + strip_width, tile_h + strip_width
    return [image.crop((c * step_x, r * step_y, c * step_x + tile_w, r * step_y + tile_h))
            for r in range(rows) for c in range(cols)], (tile_w, tile_h)


def rearrange_tiles(image, rows, cols, order, strip_width=20):
    """Place part order[k] at position k (left to right, top to bottom); no strips in the result."""
    tiles, (tile_w, tile_h) = split_tiles(image, rows, cols, strip_width)
    out = Image.new("RGB", (cols * tile_w, rows * tile_h), "white")
    for k, part in enumerate(order):
        out.paste(tiles[part - 1], ((k % cols) * tile_w, (k // cols) * tile_h))
    return out


class RearrangeTiles(BaseOfflineWorker):
    """
    把被白条分开、打乱的拼图碎片按给定顺序拼成整图
    """

    def __init__(self):
        super().__init__(model_name="RearrangeTiles")
        self.instruction = {
            "type": "function",
            "function": {
                "name": self.model_name,
                "description": "Reassemble a jigsaw puzzle image whose numbered parts are separated by white strips: place the parts in a given order and return the assembled image without the strips. Each part keeps its number label.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image": {
                            "type": "string",
                            "description": "The puzzle image (image identifier)"
                        },
                        "layout": {
                            "type": "string",
                            "description": "Grid of the puzzle as 'rows x columns', e.g., '2x2', '1x3', '3x1'"
                        },
                        "order": {
                            "type": "string",
                            "description": "Part number to place at each position, listed left to right and then top to bottom, e.g., '[2, 4, 3, 1]' puts Part 2 at the top-left and Part 1 at the bottom-right of a 2x2 puzzle"
                        },
                        "strip_width": {
                            "type": "integer",
                            "description": "Width of the white strips between parts in pixels (default: 20)"
                        }
                    },
                    "required": ["image", "layout", "order"]
                }
            }
        }

    def _execute(self, params):
        try:
            rows, cols = params["layout"]
            out = rearrange_tiles(params["image"], rows, cols, params["order"],
                                  params.get("strip_width", 20))
            return {
                "status": "success",
                "edited_image": pil_to_base64(out),
                "message": "Parts rearranged successfully",
                "error_code": SUCCESS
            }
        except Exception as e:
            logger.error(f"Error rearranging tiles: {str(e)}")
            return {
                "status": "failed",
                "message": f"Error rearranging tiles: {str(e)}",
                "error_code": TOOL_RUN_FAILED
            }

    def verify_tool_parameter(self, params):
        try:
            for param in ("image", "layout", "order"):
                if param not in params:
                    raise ValueError(f"Missing required parameter: {param}")
            image = load_image(params["image"])
            rows, cols = parse_layout(params["layout"])
            order = parse_order(params["order"], rows * cols)
            strip_width = int(params.get("strip_width", 20))
            split_tiles(image, rows, cols, strip_width)
            return {
                "params_qualified_reward": 1,
                "params_qualified": True,
                "new_params": {"image": image, "layout": (rows, cols), "order": order,
                               "strip_width": strip_width},
            }
        except Exception as e:
            return {
                "params_qualified_reward": 0,
                "params_qualified": False,
                "error_info": str(e),
                "new_params": None,
            }
