"""ThinkMorphTrajectoryConditions: what the replay needs to rebuild one rollout trajectory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List

from unirl.config.require import require
from unirl.distributed.tensor.batch import concat_field
from unirl.types.conditions.base import Condition, Modality


@dataclass
class ThinkMorphTrajectoryConditions(Condition):
    """Per-sample trajectories: ``{"task": str, "segments": [SFT segment dicts]}``.

    Images are stored as PNG bytes. An assistant_text segment carries ``token_ids`` (the sampled ids,
    without <|im_start|> and the closing <|im_end|>), so the replay scores exactly what the rollout drew.
    """

    modality: ClassVar[Modality] = Modality.TEXT
    trajectories: List[Dict[str, Any]] = concat_field(default_factory=list)

    @property
    def batch_size(self) -> int:
        return len(self.trajectories)

    @classmethod
    def for_trajectories(cls, trajectories: List[Dict[str, Any]]) -> "ThinkMorphTrajectoryConditions":
        for trajectory in trajectories:
            require(
                isinstance(trajectory, dict) and "task" in trajectory and trajectory.get("segments"),
                f"ThinkMorphTrajectoryConditions: each trajectory needs task and segments; got {trajectory!r:.200}",
            )
        return cls(trajectories=list(trajectories))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ThinkMorphTrajectoryConditions":
        value = d.get("thinkmorph_traj")
        if isinstance(value, cls):
            return value
        raise ValueError(f"ThinkMorphTrajectoryConditions.from_dict: no 'thinkmorph_traj' entry; keys {sorted(d)}")

    def to_dict(self) -> Dict[str, Any]:
        return {"thinkmorph_traj": self}


__all__ = ["ThinkMorphTrajectoryConditions"]
