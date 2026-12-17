"""Process-local EstimateDepth for the AURORA Depth500 10-13 protocol (prompt_protocol.AURORA_DEPTH_1013_*).

The aurora_depth500_sft_1013 corpus (mllm/data_generation/relative_depth/aurora500_tool_check.py) built every
tool observation as: the marked question image saved as JPEG and read back (pil_to_base64, the tool-server transport)
-> Depth Anything V1-Small (LiheYoung/depth-anything-small-hf, the model AURORA's labels were made with) with the
official run.py preprocessing (cv2 INTER_CUBIC resize so both sides are >= 518 and multiples of 14, ImageNet
normalisation) -> bilinear upsampling to the input size -> per-image min-max to 0..255, truncated to uint8, grayscale,
brighter = closer -> JPEG back (pil_to_base64). This worker does the same; the image arrives and leaves through
pil_to_base64. The model loads on the first call, on the CPU unless ADAEVAL_ESTIMATE_DEPTH_DEVICE says otherwise.
"""

from __future__ import annotations

import copy
import os
import threading

import numpy as np
from PIL import Image

from tool_server.tool_workers.offline_workers.base_offline_worker import BaseOfflineWorker
from tool_server.utils.error_codes import SUCCESS
from tool_server.utils.utils import load_image, pil_to_base64

MODEL_ID = "LiheYoung/depth-anything-small-hf"
MODEL_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"
SUCCESS_MESSAGE = "Depth map estimated successfully"
_MEAN = np.array([0.485, 0.456, 0.406])
_STD = np.array([0.229, 0.224, 0.225])
_INSTRUCTION = {
    "type": "function",
    "function": {
        "name": "EstimateDepth",
        "description": "Estimate the relative depth of an image and return a grayscale depth map of the same size, in "
                       "which brighter pixels are closer to the camera and darker pixels are farther away. The values "
                       "are relative within the image, not metric distances.",
        "parameters": {"type": "object",
                       "properties": {"image": {"type": "string", "description": "The image to analyze (image identifier)"}},
                       "required": ["image"]},
    },
}


def _multiple(x, min_val, m=14):
    y = int(np.round(x / m) * m)
    return int(np.ceil(x / m) * m) if y < min_val else y


def official_pixels(image: Image.Image):
    """Depth-Anything V1 run.py: Resize(518, keep_aspect_ratio, lower_bound, multiple of 14, INTER_CUBIC) + Normalize."""
    import cv2
    import torch
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    h, w = rgb.shape[:2]
    s = max(518 / h, 518 / w)
    rgb = cv2.resize(rgb, (_multiple(s * w, 518), _multiple(s * h, 518)), interpolation=cv2.INTER_CUBIC)
    return torch.from_numpy(((rgb - _MEAN) / _STD).transpose(2, 0, 1).astype(np.float32))[None]


class _Model:
    lock = threading.Lock()
    model = None
    device = None

    @classmethod
    def get(cls):
        with cls.lock:
            if cls.model is None:
                import torch
                from transformers import AutoModelForDepthEstimation
                # CPU by default: the corpus ran fp32 on CPU, and so the evaluation tool returns the training
                # observations byte for byte on the RM CPU type it was built on (8 questions, 2026-10-13); other
                # CPUs round the fp32 kernels slightly differently. ADAEVAL_ESTIMATE_DEPTH_DEVICE=cuda
                # moves it to the worker's GPU.
                cls.device = os.environ.get("ADAEVAL_ESTIMATE_DEPTH_DEVICE", "cpu")
                cls.model = AutoModelForDepthEstimation.from_pretrained(
                    MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.float32).to(cls.device).eval()
            return cls.model, cls.device


def estimate_depth(image: Image.Image) -> Image.Image:
    """8-bit grayscale depth map of the image, same size, brighter = closer (the corpus rule)."""
    import torch
    import torch.nn.functional as F
    model, device = _Model.get()
    with _Model.lock, torch.no_grad():
        pred = model(pixel_values=official_pixels(image).to(device)).predicted_depth[None]
        raw = F.interpolate(pred, size=(image.height, image.width), mode="bilinear",
                            align_corners=False)[0, 0].float().cpu().numpy()
    lo, hi = float(raw.min()), float(raw.max())
    return Image.fromarray(((raw - lo) / max(hi - lo, 1e-8) * 255.0).astype(np.uint8), mode="L")


class EstimateDepth(BaseOfflineWorker):
    def __init__(self):
        super().__init__(model_name="EstimateDepth")
        self.instruction = copy.deepcopy(_INSTRUCTION)

    def verify_tool_parameter(self, params):
        try:
            image = load_image(params["image"]).convert("RGB")
            return {"params_qualified_reward": 1, "params_qualified": True, "new_params": {"image": image}}
        except Exception as error:
            return {"params_qualified_reward": 0, "params_qualified": False, "error_info": str(error),
                    "new_params": None}

    def _execute(self, params):
        out = estimate_depth(params["image"])
        if os.environ.get("ADAEVAL_ESTIMATE_DEPTH_MARKERS") == "1":
            # Depth 10-20 "marked" protocol: the question image's red rings and letter boxes on the map (depth_markers.py)
            from tool_server.tool_workers.offline_workers.depth_markers import overlay_markers
            out = overlay_markers(params["image"], out)
        return {"status": "success", "edited_image": pil_to_base64(out), "message": SUCCESS_MESSAGE,
                "error_code": SUCCESS}
