"""ReplayTokenPlanner: micro-batches of whole ThinkMorph trajectories under a replay-token budget.

The replay stage packs a micro-batch's trajectories into one training forward (replay.build_pack), so a micro-batch
should hold as many trajectories as fit a token budget. Its sizes are the replay sequence lengths (text, VAE and ViT
tokens) the rollout engine records in each trajectory as ``replay_tokens``; the segment's lengths count the scored
tokens only and say little about a forward's cost.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Tuple

from unirl.train.stack.planner.count import _count_plan
from unirl.train.stack.planner.packed import Sample, _arrange_packed, _sample, _sync_micro_count, balance_into_k
from unirl.train.stack.planner.types import Plan, UpdatePlan, _positive_int, _update_ranges
from unirl.types.sample import Part

logger = logging.getLogger(__name__)


def _trajectories(part: Part) -> List[Any]:
    conditions = part.conditions.get("thinkmorph_traj") if part.conditions else None
    return list(getattr(conditions, "trajectories", None) or [])


def _shared_micros(samples: List[Sample], keys: List[str], *, budget: int) -> List[List[Sample]]:
    groups: Dict[str, List[Sample]] = {}
    for sample in samples:
        groups.setdefault(keys[sample.idx], []).append(sample)
    ordered = sorted(groups.values(), key=lambda group: (-(max(s.prompt for s in group) + sum(s.resp for s in group)),
                                                         min(s.idx for s in group)))
    micros: List[List[Sample]] = []
    used: List[int] = []
    held: List[Dict[str, int]] = []
    for group in ordered:
        for sample in sorted(group, key=lambda s: (-s.resp, s.idx)):
            key = keys[sample.idx]
            target = None
            for own in (True, False):
                for index in range(len(micros)):
                    if (key in held[index]) != own:
                        continue
                    grow = sample.resp + max(0, sample.prompt - held[index].get(key, 0))
                    if used[index] + grow <= budget:
                        target = index
                        break
                if target is not None:
                    break
            if target is None:
                micros.append([])
                used.append(0)
                held.append({})
                target = len(micros) - 1
            used[target] += sample.resp + max(0, sample.prompt - held[target].get(key, 0))
            held[target][key] = max(held[target].get(key, 0), sample.prompt)
            micros[target].append(sample)
    return micros


def _arrange_shared(samples: List[Sample], keys: List[str], *, num_updates: int,
                    token_budget: int) -> Tuple[List[int], Plan]:
    def cost(micro: List[Sample]) -> int:
        prefixes: Dict[str, int] = {}
        for sample in micro:
            prefixes[keys[sample.idx]] = max(prefixes.get(keys[sample.idx], 0), sample.prompt)
        return sum(sample.resp for sample in micro) + sum(prefixes.values())

    perm: List[int] = []
    plan: Plan = []
    micro_count = 0
    shared_tokens = 0
    cursor = 0
    for u_start, u_end in _update_ranges(total_size=len(samples), num_updates=num_updates):
        update_samples = samples[u_start:u_end]
        micros = _shared_micros(update_samples, keys, budget=token_budget)
        k = _sync_micro_count(len(micros))
        if k != len(micros):
            micros = balance_into_k(update_samples, cost=cost, k=k)
        update_plan: UpdatePlan = []
        for micro in micros:
            micro = sorted(micro, key=lambda s: (keys[s.idx], s.idx))
            perm.extend(s.idx for s in micro)
            update_plan.append((cursor, cursor + len(micro)))
            cursor += len(micro)
            shared_tokens += cost(micro)
        plan.append(update_plan)
        micro_count += len(micros)
    total = sum(sample.total for sample in samples)
    logger.info("shared-prefix packing: %d micros for %d samples (budget=%d), %d tokens shared vs %d unshared (%.0f%%)",
                micro_count, len(samples), token_budget, shared_tokens, total, 100.0 * shared_tokens / max(1, total))
    return perm, plan


class ReplayTokenPlanner:
    """First-fit-decreasing micro-batches of at most ``token_budget`` replay tokens (a longer trajectory alone)."""

    def __init__(self, *, token_budget: int, max_rows: int = 0) -> None:
        self.token_budget = _positive_int(name=f"{type(self).__name__}.token_budget", value=token_budget)
        self.max_rows = int(max_rows or 0)

    def arrange(self, part: Part, *, num_updates: int, micro_batch_size: int) -> Tuple[Part, Plan]:
        trajectories = _trajectories(part)
        total = int(part.batch_size)
        sizes = [t.get("replay_tokens") if isinstance(t, dict) else None for t in trajectories]
        if len(sizes) != total or any(not isinstance(size, int) or size < 1 for size in sizes):
            logger.warning("ReplayTokenPlanner: trajectories without replay_tokens; %d-trajectory micro-batches",
                           micro_batch_size)
            return part, _count_plan(total=total, num_updates=num_updates, micro_batch_size=micro_batch_size)
        keys = [t.get("replay_prefix_key") for t in trajectories]
        prefixes = [t.get("replay_prefix_tokens") for t in trajectories]
        if os.environ.get("UNIRL_REPLAY_SHARE_PREFIX", "0") == "1" and all(
                isinstance(key, str) and isinstance(prefix, int) and 0 <= prefix < size
                for key, prefix, size in zip(keys, prefixes, sizes)):
            samples = [_sample(index, prompt=prefix, resp=size - prefix)
                       for index, (size, prefix) in enumerate(zip(sizes, prefixes))]
            perm, plan = _arrange_shared(samples, keys, num_updates=num_updates, token_budget=self.token_budget)
        else:
            samples = [_sample(index, prompt=0, resp=size) for index, size in enumerate(sizes)]
            perm, plan = _arrange_packed(samples, num_updates=num_updates, token_budget=self.token_budget,
                                         cost_model="sum")
        if self.max_rows:
            plan = [[(cut, min(cut + self.max_rows, end)) for start, end in update
                     for cut in range(start, end, self.max_rows)] for update in plan]
        return part.select(perm), plan


__all__ = ["ReplayTokenPlanner"]
