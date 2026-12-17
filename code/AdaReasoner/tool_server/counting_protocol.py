"""Counting 10-12 tool surface: MarkPoints.

The model gives its own points in
[0, 1] coordinates of the referenced image; the tool draws numbered markers, optionally on an enlarged region of the
original pixels, and reports only geometric facts (how many marks, which numbers fall inside the region). It never
sees ground truth and never judges duplicates or misses.

This module is the single source of the rendering and the messages: the offline worker
(tool_workers/offline_workers/counting_marking.py) and the counting_1012 data build both import it, so a training
observation and an evaluation-time execution are the same bytes. Run the data build in the same environment as
evaluation (conda_envs/bagel, Pillow 12.3): the marker font is Pillow's embedded default font.
"""

from __future__ import annotations

import json

from PIL import Image, ImageDraw, ImageFont

COUNTING_TOOLS = ("MarkPoints",)
COORDINATE_MODE = "relative_0_1"
MAX_POINTS = 60
MIN_REGION_SIDE = 0.05
OUTPUT_LONG_MAX = 1024  # cap of every returned image's long side
REGION_LONG_MIN = 768   # regions are enlarged to at least this long side

MARK_FILL = (255, 0, 255)      # magenta: not a red/green right/wrong signal
MARK_OUTLINE = (255, 255, 255)
TEXT_FILL = (255, 255, 255)
TEXT_STROKE = (0, 0, 0)

MARKPOINTS_TOOL = {
    "type": "function",
    "function": {
        "name": "MarkPoints",
        "description": (
            "Draw numbered markers at the given points of an image and return the marked image. Points are "
            "numbered from 1 in the order given. With region, return only that part of the image, enlarged, "
            "with the markers that fall inside it (keeping their numbers)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "image": {"type": "string", "description": "The image to mark (image identifier), e.g. 'img_1'"},
                "points": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                    "description": "Points as [[x, y], ...] in [0, 1] relative to the image width and height; "
                                   "may be empty",
                },
                "region": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Optional [x_min, y_min, x_max, y_max] in [0, 1] of the same image",
                },
            },
            "required": ["image", "points"],
        },
    },
}


# ---------------------------------------------------------------- arguments

def _maybe_json(value, what):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"{what} must be a JSON list") from error
    return value


def _number(v):
    return not isinstance(v, bool) and isinstance(v, (int, float))


def parse_points(value):
    value = _maybe_json(value, "points")
    if not isinstance(value, (list, tuple)):
        raise ValueError("points must be a list of [x, y] pairs")
    if len(value) > MAX_POINTS:
        raise ValueError(f"at most {MAX_POINTS} points can be marked in one call")
    points = []
    for p in value:
        if not isinstance(p, (list, tuple)) or len(p) != 2 or not all(_number(v) for v in p):
            raise ValueError("every point must be two numbers [x, y]")
        x, y = float(p[0]), float(p[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("point coordinates must lie in [0, 1]")
        points.append((x, y))
    return points


def parse_region(value):
    if value is None:
        return None
    value = _maybe_json(value, "region")
    if not isinstance(value, (list, tuple)) or len(value) != 4 or not all(_number(v) for v in value):
        raise ValueError("region must be four numbers [x_min, y_min, x_max, y_max]")
    x0, y0, x1, y1 = (float(v) for v in value)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("region must satisfy 0 <= x_min < x_max <= 1 and 0 <= y_min < y_max <= 1")
    if x1 - x0 < MIN_REGION_SIDE or y1 - y0 < MIN_REGION_SIDE:
        raise ValueError(f"each side of region must be at least {MIN_REGION_SIDE}")
    return (x0, y0, x1, y1)


def parse_arguments(arguments: dict):
    """(image_key, points, region) of a model-facing MarkPoints call; ValueError for anything the tool
    definition does not allow."""
    if not isinstance(arguments, dict):
        raise ValueError("MarkPoints arguments must be an object")
    extra = set(arguments) - {"image", "points", "region"}
    if extra or not {"image", "points"} <= set(arguments):
        raise ValueError("MarkPoints takes image, points and optionally region")
    if not isinstance(arguments["image"], str):
        raise ValueError("image must be an image identifier such as 'img_1'")
    return arguments["image"], parse_points(arguments["points"]), parse_region(arguments.get("region"))


# ---------------------------------------------------------------- rendering

def _fit(w, h, long_min, long_max):
    long_side = max(w, h)
    target = min(max(long_side, long_min), long_max)
    s = target / long_side
    return max(1, round(w * s)), max(1, round(h * s))


def _radius(pixels, long_side):
    r = 0.012 * long_side
    if len(pixels) >= 2:
        nn = min(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                 for i, (ax, ay) in enumerate(pixels) for j, (bx, by) in enumerate(pixels) if i != j)
        r = min(r, 0.35 * nn)
    return max(3.0, r)


def render(image: Image.Image, points, region=None):
    """Marked image plus the numbers (1-based) of the drawn markers."""
    image = image.convert("RGB")
    if region is None:
        size = _fit(image.width, image.height, 1, OUTPUT_LONG_MAX)
        out = image.resize(size, Image.BICUBIC) if size != image.size else image.copy()
        x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
    else:
        x0, y0, x1, y1 = region
        box = (round(x0 * image.width), round(y0 * image.height),
               round(x1 * image.width), round(y1 * image.height))
        crop = image.crop(box)
        size = _fit(crop.width, crop.height, REGION_LONG_MIN, OUTPUT_LONG_MAX)
        out = crop.resize(size, Image.BICUBIC) if size != crop.size else crop
    inside = [(i + 1, ((x - x0) / (x1 - x0) * out.width, (y - y0) / (y1 - y0) * out.height))
              for i, (x, y) in enumerate(points) if x0 <= x <= x1 and y0 <= y <= y1]
    r = _radius([p for _, p in inside], max(out.size))
    outline = max(1, round(r / 3))
    font = ImageFont.load_default(size=max(12, round(2.4 * r)))
    draw = ImageDraw.Draw(out)
    for _, (px, py) in inside:
        draw.ellipse((px - r, py - r, px + r, py + r), fill=MARK_FILL, outline=MARK_OUTLINE, width=outline)
    for number, (px, py) in inside:
        text = str(number)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font, stroke_width=outline)
        tx = min(max(0, px + r), out.width - (right - left))
        ty = min(max(0, py - r - (bottom - top)), out.height - (bottom - top))
        draw.text((tx - left, ty - top), text, font=font, fill=TEXT_FILL, stroke_width=outline,
                  stroke_fill=TEXT_STROKE)
    return out, [n for n, _ in inside]


def render_dots(image: Image.Image, points, scale=0.012, min_radius=3.0):
    """Image-editing target: unnumbered markers at `points` ([0, 1]) on `image`, already at the VAE input size.

    Same marker style as `render`; the radius rule is `_radius` with adjustable scale / floor, chosen by the 10-13
    VAE round-trip check."""
    out = image.convert("RGB").copy()
    pixels = [(x * out.width, y * out.height) for x, y in points]
    r = 0.0 if not pixels else scale * max(out.size)
    if len(pixels) >= 2:
        nn = min(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                 for i, (ax, ay) in enumerate(pixels) for j, (bx, by) in enumerate(pixels) if i != j)
        r = min(r, 0.35 * nn)
    r = max(min_radius, r)
    outline = max(1, round(r / 3))
    draw = ImageDraw.Draw(out)
    for px, py in pixels:
        draw.ellipse((px - r, py - r, px + r, py + r), fill=MARK_FILL, outline=MARK_OUTLINE, width=outline)
    return out


def _fmt(v):
    return f"{v:.3f}".rstrip("0").rstrip(".") if v not in (0.0, 1.0) else str(int(v))


def success_message(n_points: int, region=None, inside=None) -> str:
    if region is None:
        if n_points == 0:
            return "Marked 0 points."
        if n_points == 1:
            return "Marked 1 point, numbered 1."
        return f"Marked {n_points} points, numbered 1 to {n_points} in the given order."
    box = "[" + ", ".join(_fmt(v) for v in region) + "]"
    k = len(inside)
    if n_points == 0:
        return f"Showing region {box} of the image enlarged."
    if k == 0:
        return f"Showing region {box} of the image enlarged; none of the {n_points} marked points fall inside it."
    return (f"Showing region {box} of the image enlarged; {k} of the {n_points} marked points fall inside it: "
            f"numbers {inside}.")


# ---------------------------------------------------------------- observation

def counting_observation_payload(call: dict, tool_response) -> dict:
    """<tool_result> payload: id, name, status, message, error_code. Worker bookkeeping (tool_response_from,
    execution_time, tool_reward, edited_image) never reaches the model."""
    payload = {"id": call.get("call_id", "call_unknown"), "name": call.get("API_name", "unknown")}
    if not isinstance(tool_response, dict):
        payload["result"] = tool_response
        return payload
    payload["status"] = tool_response.get("status", "failed")
    message = tool_response.get("message", tool_response.get("text"))
    if message is not None:
        payload["message"] = message
    payload["error_code"] = tool_response.get("error_code", 1)
    return payload
