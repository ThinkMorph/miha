"""ThinkMorph BAGEL bundle: a ThinkMorph SFT checkpoint loaded with the modeling, tokenizer and image
transforms that SFT (ThinkMorph/train) and AdaEval (ThinkMorph/eval_ada_toolcall.py) use."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from unirl.models.types.bundle import Bundle
from unirl.utils.dtypes import parse_torch_dtype

from .config import ThinkMorphBagelConfig

logger = logging.getLogger(__name__)

FSDP_BLOCK_CLASS = "Qwen2MoTDecoderLayer"


def prewarm(path: Path, chunk: int = 256 << 20) -> None:
    """Read a checkpoint once sequentially, so safetensors' mmap then reads from the page cache: on Lustre,
    load_file's page-sized faults took 38 min for the 29 GB file (11-01 smoke) against seconds when cached."""
    with open(path, "rb", buffering=0) as handle:
        while handle.read(chunk):
            pass


def attach_device_hooks(model: "torch.nn.Module", device: torch.device) -> "torch.nn.Module":
    """AdaEval's single-GPU dispatch (eval_ada_toolcall.load_visual_gen_inferencer): accelerate hooks move every
    module's inputs to the model's device, which ThinkMorph's inference code relies on (it builds its index
    tensors on the CPU, e.g. Bagel.prepare_prompts)."""
    from accelerate import dispatch_model

    target = device.index if device.type == "cuda" else device.type
    return dispatch_model(model, device_map={"": target}, force_hooks=True)


def ensure_code_paths(thinkmorph_root: str, adareasoner_root: str) -> None:
    """Make ThinkMorph's top-level packages (modeling, data, inferencer) and AdaEval's tool_server importable."""
    for root in (adareasoner_root, thinkmorph_root):
        root = str(Path(root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)


def resolve_checkpoint(path: str) -> Path:
    """A checkpoint file, or model.safetensors / ema.safetensors under a checkpoint directory (as AdaEval)."""
    path = Path(path)
    if path.is_file():
        return path
    for filename in ("model.safetensors", "ema.safetensors"):
        candidate = path / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no model.safetensors or ema.safetensors under {path}")


class ThinkMorphBagelBundle(Bundle):
    """BAGEL MoT transformer + ViT + VAE + tokenizer of one ThinkMorph checkpoint, and per-task transforms."""

    def __init__(
        self,
        *,
        model: Any,
        vae: Any,
        tokenizer: Any,
        new_token_ids: Dict[str, int],
        transforms: Dict[str, Tuple[Any, Any]],
        dtype: torch.dtype,
        device: torch.device,
        config: ThinkMorphBagelConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.model = model
        self.transformer = model.language_model
        self.vae = vae
        self.tokenizer = tokenizer
        self.new_token_ids = new_token_ids
        self.transforms = transforms
        self.dtype = dtype
        self.device = device
        self.pretrained_path = config.base_model_dir

    @classmethod
    def from_config(cls, config: ThinkMorphBagelConfig) -> "ThinkMorphBagelBundle":
        ensure_code_paths(config.thinkmorph_root, config.adareasoner_root)
        from accelerate import init_empty_weights
        from safetensors import safe_open

        from data.data_utils import add_special_tokens
        from data.transforms import ImageTransform
        from modeling.autoencoder import load_ae
        from modeling.bagel import (
            Bagel,
            BagelConfig,
            Qwen2Config,
            Qwen2ForCausalLM,
            SiglipVisionConfig,
            SiglipVisionModel,
        )
        from modeling.qwen2 import Qwen2Tokenizer

        if config.device is not None:
            device = torch.device(config.device)
        elif torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            device = torch.device("cpu")
        dtype = parse_torch_dtype(config.model_precision, field_name="model_precision")
        base = config.base_model_dir

        # The model AdaEval builds for internal image generation (load_visual_gen_inferencer).
        llm_config = Qwen2Config.from_json_file(os.path.join(base, "llm_config.json"))
        llm_config.qk_norm = True
        llm_config.tie_word_embeddings = False
        llm_config.layer_module = FSDP_BLOCK_CLASS
        vit_config = SiglipVisionConfig.from_json_file(os.path.join(base, "vit_config.json"))
        vit_config.rope = False
        vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1
        vae, vae_config = load_ae(local_path=os.path.join(base, "ae.safetensors"))
        bagel_config = BagelConfig(
            visual_gen=True,
            visual_und=True,
            llm_config=llm_config,
            vit_config=vit_config,
            vae_config=vae_config,
            vit_max_num_patch_per_side=70,
            connector_act="gelu_pytorch_tanh",
            latent_patch_size=2,
            max_latent_size=64,
        )
        with init_empty_weights():
            language_model = Qwen2ForCausalLM(llm_config)
            vit_model = SiglipVisionModel(vit_config)
            model = Bagel(language_model, vit_model, bagel_config)
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

        checkpoint = resolve_checkpoint(config.checkpoint)
        prewarm(checkpoint)
        # One tensor at a time to the device (for hosts with little memory): load_file materialised the whole
        # 29 GB state dict on the host in every rank at once (4 x 29 GB); the tensors and dtypes are the same.
        state = {}
        with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
            for k in handle.keys():
                v = handle.get_tensor(k)
                state[k] = v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)
                del v
        missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
        del state
        still_meta = [name for name, p in model.named_parameters() if p.is_meta]
        if still_meta:
            raise RuntimeError(f"{checkpoint} left {len(still_meta)} parameters unloaded, e.g. {still_meta[:5]}")
        logger.info(
            "loaded %s: %d missing keys (non-parameter), %d unexpected keys %s",
            checkpoint, len(missing), len(unexpected), unexpected[:5],
        )
        model = attach_device_hooks(model.to(device), device).eval()
        model.requires_grad_(False)

        # The VAE stays fp32 under bf16 autocast, as in SFT and AdaEval.
        vae = vae.to(device).eval()
        vae.requires_grad_(False)
        if config.vae_posterior_mean:
            vae.reg.sample = False

        tokenizer = Qwen2Tokenizer.from_pretrained(base)
        tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

        transforms = {}
        for task, (vae_size, vit_size) in config.task_transforms.items():
            transforms[task] = (
                ImageTransform(max_image_size=vae_size[0], min_image_size=vae_size[1], image_stride=vae_size[2]),
                ImageTransform(max_image_size=vit_size[0], min_image_size=vit_size[1], image_stride=vit_size[2]),
            )

        return cls(
            model=model,
            vae=vae,
            tokenizer=tokenizer,
            new_token_ids=new_token_ids,
            transforms=transforms,
            dtype=dtype,
            device=device,
            config=config,
        )

    def trainable_module(self) -> "torch.nn.Module":
        """The MoT transformer: the FSDP wrap target, where LoRA goes on the und experts."""
        return self.transformer


__all__ = ["FSDP_BLOCK_CLASS", "ThinkMorphBagelBundle", "ensure_code_paths", "resolve_checkpoint"]
