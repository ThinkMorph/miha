"""Canonical capability surface shared by visual-search evaluations."""

from copy import deepcopy
import json


CROP_COORDINATE_MODE_ABSOLUTE = "absolute_pixels"
CROP_COORDINATE_MODE_RELATIVE = "relative_0_1"
CROP_COORDINATE_MODES = (
    CROP_COORDINATE_MODE_ABSOLUTE,
    CROP_COORDINATE_MODE_RELATIVE,
)

VISUAL_SEARCH_OFFLINE_TOOLS = (
    "Point",
    "Draw2DPath",
    "AStarWithPixelCoordinate",
    "DetectBlackArea",
    "InsertImage",
    "OCR",
    "Crop",
)


# One dependency-free schema shared by SFT construction and AdaEval's runtime
# Crop worker.  Keeping this here prevents prompt drift without importing the
# worker stack (and therefore PyTorch) in data-only jobs.
CROP_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "Crop",
        "description": (
            "Crop an image using specified bounding box coordinates. "
            "This tool returns the cropped image and its dimensions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "image": {
                    "type": "string",
                    "description": (
                        "The identifier of the image to crop, e.g., 'img_1'."
                    ),
                },
                "coordinates": {
                    "type": "string",
                    "description": (
                        "Absolute pixel coordinates in the format "
                        "'[x_min, y_min, x_max, y_max]'."
                    ),
                },
            },
            "required": ["image", "coordinates"],
        },
    },
}


def crop_tool_definition(coordinate_mode=CROP_COORDINATE_MODE_ABSOLUTE):
    """Return a Crop definition whose coordinate contract matches the run."""
    if coordinate_mode not in CROP_COORDINATE_MODES:
        raise ValueError(
            f"unsupported Crop coordinate mode {coordinate_mode!r}; "
            f"expected one of {CROP_COORDINATE_MODES}"
        )
    definition = deepcopy(CROP_TOOL_DEFINITION)
    if coordinate_mode == CROP_COORDINATE_MODE_RELATIVE:
        definition["function"]["parameters"]["properties"]["coordinates"][
            "description"
        ] = (
            "Normalized coordinates relative to the image named by 'image', "
            "in the format '[x_min, y_min, x_max, y_max]'. Values may be "
            "decimals and must satisfy 0 <= x_min < x_max <= 1 and "
            "0 <= y_min < y_max <= 1."
        )
    return definition


def visual_search_tool_selection() -> str:
    return ",".join(VISUAL_SEARCH_OFFLINE_TOOLS)


def normalize_legacy_grounding_tool_call(tool_call, image_sizes):
    """Translate Mini-o3's legacy grounding action to canonical Ada Crop."""
    if str(tool_call.get("name", "")).lower() != "grounding":
        return tool_call

    parameters = tool_call.get("parameters", tool_call.get("arguments"))
    if not isinstance(parameters, dict):
        raise ValueError("legacy grounding parameters must be an object")

    if "bbox_2d" in parameters:
        coordinates = parameters["bbox_2d"]
        source = parameters.get("source", "original_image")
        if source == "original_image":
            image_key = "img_1"
        elif isinstance(source, str) and source.startswith("observation_"):
            observation_index = source.removeprefix("observation_")
            if not observation_index.isdigit() or int(observation_index) < 1:
                raise ValueError(f"invalid grounding source: {source!r}")
            image_key = f"img_{int(observation_index) + 1}"
        elif isinstance(source, str) and source.startswith("img_"):
            image_key = source
        else:
            raise ValueError(f"invalid grounding source: {source!r}")
    else:
        image_key = parameters.get("image", "img_1")
        coordinates = parameters.get("coordinates")

    if isinstance(coordinates, str):
        coordinates = json.loads(coordinates)
    if (
        not isinstance(coordinates, (list, tuple))
        or len(coordinates) != 4
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in coordinates
        )
    ):
        raise ValueError("legacy grounding coordinates must contain four numbers")
    if image_key not in image_sizes:
        raise ValueError(f"legacy grounding references missing {image_key}")

    width, height = image_sizes[image_key]
    coordinates = [float(value) for value in coordinates]
    if all(0.0 <= value <= 1.0 for value in coordinates):
        x0, y0, x1, y1 = coordinates
        coordinates = [
            round(x0 * width),
            round(y0 * height),
            round(x1 * width),
            round(y1 * height),
        ]
    else:
        coordinates = [round(value) for value in coordinates]

    left, top, right, bottom = coordinates
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(
            f"legacy grounding coordinates {coordinates} are outside "
            f"{image_key} size {(width, height)}"
        )

    normalized = dict(tool_call)
    normalized["name"] = "Crop"
    normalized["parameters"] = {
        "image": image_key,
        "coordinates": json.dumps(coordinates, separators=(",", ":")),
    }
    normalized["normalized_from"] = tool_call.get("name")
    return normalized


def normalize_crop_tool_call(
    tool_call,
    image_sizes,
    coordinate_mode=CROP_COORDINATE_MODE_ABSOLUTE,
):
    """Normalize a model-facing Crop call for the absolute-pixel worker.

    ``absolute_pixels`` is deliberately a no-op for canonical Crop calls, so
    existing AdaReasoner checkpoints retain their exact behavior. Legacy
    Mini-o3 ``grounding`` calls keep their historical compatibility path in
    either mode. In ``relative_0_1`` mode, a canonical Crop call is converted
    using the actual dimensions of the referenced ``img_n``.
    """
    if coordinate_mode not in CROP_COORDINATE_MODES:
        raise ValueError(
            f"unsupported Crop coordinate mode {coordinate_mode!r}; "
            f"expected one of {CROP_COORDINATE_MODES}"
        )

    if str(tool_call.get("name", "")).lower() == "grounding":
        return normalize_legacy_grounding_tool_call(tool_call, image_sizes)
    if (
        coordinate_mode == CROP_COORDINATE_MODE_ABSOLUTE
        or str(tool_call.get("name", "")).lower() != "crop"
    ):
        return tool_call

    parameters = tool_call.get("parameters", tool_call.get("arguments"))
    if not isinstance(parameters, dict):
        raise ValueError("relative Crop parameters must be an object")
    image_key = parameters.get("image")
    if not isinstance(image_key, str) or image_key not in image_sizes:
        raise ValueError(f"relative Crop references missing {image_key!r}")

    coordinates = parameters.get("coordinates")
    if isinstance(coordinates, str):
        try:
            coordinates = json.loads(coordinates)
        except json.JSONDecodeError as error:
            raise ValueError(
                "relative Crop coordinates must be a JSON list of four numbers"
            ) from error
    if (
        not isinstance(coordinates, (list, tuple))
        or len(coordinates) != 4
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in coordinates
        )
    ):
        raise ValueError("relative Crop coordinates must contain four numbers")

    x0, y0, x1, y1 = [float(value) for value in coordinates]
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(
            "relative Crop coordinates must satisfy "
            "0 <= x_min < x_max <= 1 and 0 <= y_min < y_max <= 1"
        )

    width, height = image_sizes[image_key]
    pixel_coordinates = [
        round(x0 * width),
        round(y0 * height),
        round(x1 * width),
        round(y1 * height),
    ]
    left, top, right, bottom = pixel_coordinates
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(
            f"relative Crop coordinates {coordinates} collapse outside "
            f"{image_key} size {(width, height)} after pixel conversion: "
            f"{pixel_coordinates}"
        )

    normalized = dict(tool_call)
    normalized["name"] = "Crop"
    normalized["parameters"] = {
        "image": image_key,
        "coordinates": json.dumps(pixel_coordinates, separators=(",", ":")),
    }
    normalized["coordinate_conversion"] = {
        "mode": CROP_COORDINATE_MODE_RELATIVE,
        "requested_coordinates": [x0, y0, x1, y1],
        "source_image": image_key,
        "source_image_size": {"width": width, "height": height},
        "executed_coordinates_pixels": pixel_coordinates,
    }
    return normalized
