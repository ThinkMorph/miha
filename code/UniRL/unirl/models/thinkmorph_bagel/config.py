"""Construction config for the ThinkMorph (BAGEL-7B-MoT SFT) model package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from unirl.models.bagel.config import BAGEL_UND_LORA_TARGETS

# Image sizes per task: (VAE max, VAE min, VAE stride), (ViT max, ViT min, ViT stride). They are the
# joint SFT's (data/configs/joint_1026_four_mode_switch_sft.yaml) except V*, whose evaluation resizes to
# BAGEL's defaults (VAE 1024/512, ViT 980/224): every V* score we report uses those.
DEFAULT_TASK_TRANSFORMS: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "depth": ((384, 192, 16), (224, 224, 14)),
    "frozen_lake": ((384, 192, 16), (224, 224, 14)),
    "jigsaw": ((384, 192, 16), (224, 224, 14)),
    "visual_search": ((1024, 512, 16), (980, 224, 14)),
}


@dataclass
class ThinkMorphBagelConfig:
    """Paths and precision for ``ThinkMorphBagelBundle.from_config``.

    base_model_dir holds BAGEL-7B-MoT's configs, tokenizer and ae.safetensors; checkpoint is a ThinkMorph
    SFT checkpoint directory (model.safetensors) or file. thinkmorph_root / adareasoner_root are put on
    sys.path so the model, inferencer and AdaEval code are the ones SFT and evaluation run.
    """

    base_model_dir: str
    checkpoint: str
    thinkmorph_root: str
    adareasoner_root: str
    model_precision: Any = "bf16"
    device: Any = None
    # The rollout and the replay encode VAE context with the posterior mean (evaluation samples it), so
    # both see the same latent for an image.
    vae_posterior_mean: bool = True
    task_transforms: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_TASK_TRANSFORMS))
    use_lora: bool = True
    lora_target_modules: Tuple[str, ...] = BAGEL_UND_LORA_TARGETS

    def __post_init__(self) -> None:
        if not isinstance(self.lora_target_modules, tuple):
            self.lora_target_modules = tuple(self.lora_target_modules)
        if not self.use_lora:
            raise ValueError("ThinkMorphBagelConfig: only LoRA training is supported for now")


__all__ = ["DEFAULT_TASK_TRANSFORMS", "ThinkMorphBagelConfig"]
