from __future__ import annotations

import json
import logging
import math
import os
from collections import Counter, defaultdict
from dataclasses import fields as dc_fields
from typing import Any, Dict, List, Optional

import torch

from unirl.distributed.tensor import hydrate
from unirl.types.route_advantages import (
    ROUTES,
    RouteLabel,
    ShareFloor,
    classify_turns,
    split_group_advantages,
    token_advantages,
    token_roles,
)
from unirl.types.sample_id import ancestor_id
from unirl.types.segments import TextSegment

logger = logging.getLogger(__name__)

_FLAT_STD = 1e-6
_MAX_UNMARKED = 0.05


def _rms(values: List[float]) -> float:
    if not values:
        return 0.0
    return math.sqrt(sum(v * v for v in values) / len(values))


class RouteAbilityAdvantages:
    def __init__(
        self,
        *,
        alpha: float = 1.0,
        beta: float = 1.0,
        beta_outside: Optional[float] = None,
        leave_one_out: bool = True,
        shrink_k: float = 1.0,
        share_floor: float = 0.0,
        floor_coef: float = 1.0,
        floor_decay: float = 0.8,
        ability_rms_align: bool = False,
        ability_rms_cap: float = 3.0,
        state_path: Optional[str] = None,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.beta_outside = self.beta if beta_outside is None else float(beta_outside)
        self.leave_one_out = bool(leave_one_out)
        self.shrink_k = float(shrink_k)
        self.ability_rms_align = bool(ability_rms_align)
        self.ability_rms_cap = float(ability_rms_cap)
        self.floor = ShareFloor(floor=float(share_floor), coef=float(floor_coef), decay=float(floor_decay))
        self.state_path = state_path or None
        if self.state_path and os.path.exists(self.state_path):
            try:
                with open(self.state_path) as f:
                    self.floor.load(json.load(f))
                logger.info("route_ability: route shares restored from %s: %s", self.state_path, self.floor.state())
            except Exception:
                logger.exception("route_ability: could not read %s; route shares start empty", self.state_path)
        logger.info(
            "route_ability advantages: alpha=%g beta=%g beta_outside=%g leave_one_out=%s shrink_k=%g share_floor=%g "
            "floor_coef=%g floor_decay=%g ability_rms_align=%s (cap %g)",
            self.alpha, self.beta, self.beta_outside, self.leave_one_out, self.shrink_k, self.floor.floor,
            self.floor.coef, self.floor.decay, self.ability_rms_align, self.ability_rms_cap,
        )

    def attach(self, part: Any, *, normalize: bool, scope: str, eps: float = 1e-8, rollout_id: int = 0) -> Any:
        from unirl.types.sample import _part_with_field

        if scope != "group":
            raise ValueError(f"route_ability advantages need adv_normalization_scope 'group', got {scope!r}")
        if not isinstance(part.segment, TextSegment):
            raise ValueError("route_ability advantages need a TextSegment")
        condition = (part.conditions or {}).get("thinkmorph_traj")
        if condition is None:
            raise ValueError("route_ability advantages need the 'thinkmorph_traj' conditions of the AdaEval rollout")
        trajectories = list(condition.trajectories)
        part = part.compute_advantages(normalize=normalize, scope=scope)
        classic = hydrate(part.advantages).to(torch.float32).tolist()
        rewards = hydrate(part.rewards).to(torch.float32).tolist()
        n = len(rewards)
        if len(trajectories) != n or len(part.sample_ids) != n:
            raise ValueError(
                f"route_ability advantages: {n} rewards, {len(trajectories)} trajectories, "
                f"{len(part.sample_ids)} sample ids"
            )
        lengths = part.segment.lengths
        expected = None if lengths is None else [int(v) for v in lengths.tolist()]
        labels = []
        unmarked = []
        for index, trajectory in enumerate(trajectories):
            turns = trajectory.get("turns")
            if not turns:
                unmarked.append(index)
                labels.append(RouteLabel("none", "none", "none", None, None))
                continue
            labels.append(classify_turns(turns))
        if unmarked:
            if expected is None or len(unmarked) > _MAX_UNMARKED * n:
                raise ValueError(
                    f"route_ability advantages: {len(unmarked)} of {n} trajectories carry no turn marks "
                    f"(first: {part.sample_ids[unmarked[0]]}); the rollout engine must provide them "
                    "(AdaEvalRolloutEngine)"
                )
            logger.warning(
                "route_ability: %d of %d trajectories carry no turn marks; they get their whole advantage on every "
                "token", len(unmarked), n,
            )

        finite = [math.isfinite(r) for r in rewards]
        by_task: Dict[str, List[str]] = defaultdict(list)
        for trajectory, label, ok in zip(trajectories, labels, finite):
            if ok:
                by_task[str(trajectory["task"])].append(label.route)
        shares = {task: self.floor.update(task, routes) for task, routes in sorted(by_task.items())}
        self._save_state()

        layer = max(part.sample_ids[0].count("/") - 1, 0)
        groups: Dict[str, List[int]] = defaultdict(list)
        for index, sample_id in enumerate(part.sample_ids):
            groups[ancestor_id(sample_id, layer)].append(index)

        level1 = [0.0] * n
        level2 = [0.0] * n
        ability = [0.0] * n
        for indexes in groups.values():
            group_rewards = [rewards[i] for i in indexes]
            split = split_group_advantages(
                group_rewards,
                [labels[i].first_action for i in indexes],
                [labels[i].subgroup for i in indexes],
                leave_one_out=self.leave_one_out,
                shrink_k=self.shrink_k,
            )
            scale = 1.0
            if normalize:
                kept = [r for r in group_rewards if math.isfinite(r)]
                if len(kept) > 1:
                    mean = sum(kept) / len(kept)
                    std = math.sqrt(sum((r - mean) ** 2 for r in kept) / len(kept))
                    scale = 0.0 if std <= _FLAT_STD else 1.0 / (std + eps)
            for slot, i in enumerate(indexes):
                level1[i] = split.level1[slot] * scale
                level2[i] = split.level2[slot] * scale
                ability[i] = split.ability[slot] * scale

        rms_scale = 1.0
        if self.ability_rms_align:
            target = _rms([classic[i] for i in range(n) if finite[i]])
            have = _rms([ability[i] for i in range(n) if finite[i]])
            if have > 0.0 and target > 0.0:
                rms_scale = min(self.ability_rms_cap, target / have)
                ability = [a * rms_scale for a in ability]

        bonuses: Counter = Counter()
        for i, (trajectory, label) in enumerate(zip(trajectories, labels)):
            if not finite[i]:
                continue
            bonus = self.floor.bonus(str(trajectory["task"]), label.route)
            if bonus == 0.0:
                continue
            bonuses[f"{trajectory['task']}/{label.route}"] += 1
            if label.route == "switch":
                level2[i] += bonus
            else:
                level1[i] += bonus

        chunks: List[torch.Tensor] = []
        for i, (trajectory, label) in enumerate(zip(trajectories, labels)):
            trajectory["route5"] = label.route
            trajectory["adv_split"] = [level1[i], level2[i], ability[i]]
            if not trajectory.get("turns"):
                whole = self.alpha * (level1[i] + level2[i]) + self.beta * ability[i]
                chunks.append(torch.full((expected[i],), whole, dtype=torch.float32))
                continue
            roles = token_roles(trajectory["turns"], label)
            if expected is not None and len(roles) != expected[i]:
                raise ValueError(
                    f"route_ability advantages: trajectory {i} ({part.sample_ids[i]}) has {expected[i]} scored tokens "
                    f"but its turn marks cover {len(roles)}"
                )
            values = token_advantages(
                roles,
                level1=level1[i],
                level2=level2[i],
                ability=ability[i],
                alpha=self.alpha,
                beta=self.beta,
                beta_outside=self.beta_outside,
            )
            chunks.append(torch.tensor(values, dtype=torch.float32))

        segment = part.segment
        segment_fields = {f.name: getattr(segment, f.name) for f in dc_fields(segment)}
        segment_fields["token_advantages"] = torch.cat(chunks) if chunks else torch.zeros(0, dtype=torch.float32)
        part = _part_with_field(part, "segment", segment.rebuild(segment_fields))
        self._report(trajectories, labels, finite, rewards, level1, level2, ability, shares, bonuses, rms_scale,
                     rollout_id)
        return part

    def _save_state(self) -> None:
        if not self.state_path:
            return
        try:
            tmp = f"{self.state_path}.tmp"
            with open(tmp, "w") as f:
                json.dump(self.floor.state(), f)
            os.replace(tmp, self.state_path)
        except Exception:
            logger.exception("route_ability: could not write %s", self.state_path)

    def _report(self, trajectories, labels, finite, rewards, level1, level2, ability, shares, bonuses, rms_scale,
                rollout_id) -> None:
        try:
            tasks: Dict[str, Dict[str, Any]] = {}
            for task in sorted({str(t["task"]) for t in trajectories}):
                rows = [i for i, t in enumerate(trajectories) if str(t["task"]) == task and finite[i]]
                routes = Counter(labels[i].route for i in rows)
                tasks[task] = {
                    "n": len(rows),
                    "routes": {
                        route: {
                            "n": routes[route],
                            "reward": sum(rewards[i] for i in rows if labels[i].route == route) / routes[route],
                        }
                        for route in (*ROUTES, "none") if routes[route]
                    },
                    "share_ema": shares.get(task, {}),
                    "rms_level1": _rms([level1[i] for i in rows]),
                    "rms_level2": _rms([level2[i] for i in rows]),
                    "rms_ability": _rms([ability[i] for i in rows]),
                }
            brief = " ".join(
                f"{task}:" + "/".join(f"{route[:4]}{v['n']}" for route, v in m["routes"].items())
                + f",l1={m['rms_level1']:.3f},l2={m['rms_level2']:.3f},ab={m['rms_ability']:.3f}"
                for task, m in tasks.items()
            )
            logger.info("route_ability rollout %d: %s | floor bonuses %s | ability rms scale %.3f", rollout_id + 1,
                        brief, dict(bonuses), rms_scale)
            path = os.environ.get("UNIRL_RL_ROUTE_SPLIT")
            if path:
                with open(path, "a") as f:
                    f.write(json.dumps({"rollout": rollout_id + 1, "tasks": tasks, "bonuses": dict(bonuses),
                                        "ability_rms_scale": rms_scale}) + "\n")
        except Exception:
            logger.exception("route_ability: report failed for rollout %d", rollout_id + 1)


__all__ = ["RouteAbilityAdvantages"]
