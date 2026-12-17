"""Per-task rollout metrics of the four-task RL run (11-02), computed on the driver after the optimizer step.

Per task: reward, groups whose eight rewards are all equal (no gradient), truncated (by reason) / loss-masked / failed
trajectories, trained tokens, mean rollout log-prob (an entropy gauge), and per route the count and reward. Per
optimizer update: loss, grad norm, importance ratio and clip fraction (the second update's ratio shows how far one
update moved the policy). One JSON line per rollout to $UNIRL_RL_METRICS when set, and one log line.

11-03: with $UNIRL_RL_GROUPS set, also one JSON line per question group (rollout, prompt_id, task, its eight rewards)
there; unirl.data.retiring_data_source reads them to stop drawing questions whose eight rollouts all scored 1.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import torch

from unirl.distributed.tensor import hydrate

logger = logging.getLogger(__name__)

_UPDATE_KEYS = ("loss", "grad_norm", "lr", "ratio_mean", "ratio_std", "ratio_min", "ratio_max", "clip_fraction")


def _trajectories(part: Any) -> Optional[List[Dict[str, Any]]]:
    condition = (part.conditions or {}).get("thinkmorph_traj")
    return None if condition is None else list(condition.trajectories)


def _number(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def task_metrics(part: Any, samples_per_prompt: int) -> Optional[Dict[str, Any]]:
    """Per-task and overall metrics of one rollout's gen Part (None when it has no ThinkMorph trajectories)."""
    trajectories = _trajectories(part)
    if trajectories is None or part.rewards is None:
        return None
    rewards = hydrate(part.rewards).to(torch.float32).tolist()
    n = len(rewards)
    if n != len(trajectories) or n % samples_per_prompt:
        logger.warning("rl_metrics: %d rewards, %d trajectories, %d samples a prompt; skipped", n,
                       len(trajectories), samples_per_prompt)
        return None
    acc: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "n": 0, "reward": 0.0, "groups": 0, "zero_adv_groups": 0, "truncated": 0, "loss_masked": 0, "failed": 0,
        "loss_tokens": 0, "logp_sum": 0.0, "routes": defaultdict(lambda: [0, 0.0]), "truncated_by": defaultdict(int),
    })
    for g in range(0, n, samples_per_prompt):
        group = trajectories[g:g + samples_per_prompt]
        tasks = {t["task"] for t in group}
        if len(tasks) != 1:
            logger.warning("rl_metrics: group at row %d mixes tasks %s; skipped", g, sorted(tasks))
            return None
        a = acc[group[0]["task"]]
        group_rewards = rewards[g:g + samples_per_prompt]
        a["groups"] += 1
        a["zero_adv_groups"] += int(max(group_rewards) == min(group_rewards))
        for t, r in zip(group, group_rewards):
            a["n"] += 1
            a["reward"] += r
            if t.get("status") == "truncated":
                a["truncated"] += 1
                a["truncated_by"][t.get("truncated_reason") or "?"] += 1
            a["failed"] += int(t.get("status") == "failed")
            a["loss_masked"] += int(bool(t.get("loss_masked")))
            tokens = int(t.get("loss_tokens", 0))
            a["loss_tokens"] += tokens
            a["logp_sum"] += float(t.get("mean_rollout_logp", 0.0)) * tokens
            route = a["routes"][t.get("route", "?")]
            route[0] += 1
            route[1] += r
    tasks_out = {}
    for task, a in sorted(acc.items()):
        tasks_out[task] = {
            "n": a["n"],
            "reward": a["reward"] / a["n"],
            "groups": a["groups"],
            "zero_adv_groups": a["zero_adv_groups"],
            "truncated": a["truncated"],
            "truncated_by": dict(a["truncated_by"]),
            "loss_masked": a["loss_masked"],
            "failed": a["failed"],
            "mean_loss_tokens": a["loss_tokens"] / a["n"],
            "mean_rollout_logp": a["logp_sum"] / max(a["loss_tokens"], 1),
            "routes": {route: {"n": c, "reward": s / c} for route, (c, s) in sorted(a["routes"].items())},
        }
    groups = sum(a["groups"] for a in acc.values())
    return {
        "reward": sum(rewards) / n,
        "groups": groups,
        "zero_adv_groups": sum(a["zero_adv_groups"] for a in acc.values()),
        "tasks": tasks_out,
    }


_ROOT_ID = re.compile(r"^r\d+:prompt:(.*):sample:\d+$")  # prepare_input_sample's r{rollout}: on the data source's id


def group_records(part: Any) -> Optional[List[Dict[str, Any]]]:
    """One record per question of the rollout: its prompt_id (the data source's), task and rewards in sample order.

    Groups are read off the sample ids (siblings share the root id), not off row order."""
    trajectories = _trajectories(part)
    if trajectories is None or part.rewards is None:
        return None
    rewards = hydrate(part.rewards).to(torch.float32).tolist()
    if len(rewards) != len(part.sample_ids) or len(trajectories) != len(rewards):
        logger.warning("rl_metrics: %d rewards, %d trajectories, %d sample ids; no group records", len(rewards),
                       len(trajectories), len(part.sample_ids))
        return None
    rows: Dict[str, List[int]] = defaultdict(list)
    for index, sample_id in enumerate(part.sample_ids):
        rows[sample_id.split("/", 1)[0]].append(index)
    out = []
    for root, indexes in rows.items():
        match = _ROOT_ID.match(root)
        if match is None:
            logger.warning("rl_metrics: sample id %r has no prompt id; no group records", root)
            return None
        tasks = {trajectories[i]["task"] for i in indexes}
        if len(tasks) != 1:
            logger.warning("rl_metrics: group %r mixes tasks %s; no group records", root, sorted(tasks))
            return None
        out.append({"prompt_id": match.group(1), "task": tasks.pop(), "rewards": [rewards[i] for i in indexes]})
    return out


def update_metrics(result: Any) -> List[Dict[str, Optional[float]]]:
    """Loss, grad norm, ratio and clip fraction of each optimizer update of the rollout (rank 0's micro-batches)."""
    if isinstance(result, (list, tuple)):
        result = result[0]
    per_update = list(getattr(result, "per_update", ()) or ())
    if not per_update:
        per_update = [{**(result.metrics or {}), "loss": result.loss, "grad_norm": result.grad_norm, "lr": result.lr}]
    return [{key: _number(m.get(key)) for key in _UPDATE_KEYS} for m in per_update]


def record(part: Any, result: Any, *, rollout_id: int, samples_per_prompt: int, step_time_s: float) -> None:
    """Log this rollout's metrics and append them to $UNIRL_RL_METRICS (and its groups to $UNIRL_RL_GROUPS);
    never raises."""
    try:
        path = os.environ.get("UNIRL_RL_GROUPS")
        groups = group_records(part) if path else None
        if groups:
            # One write of whole lines: a reader (the data source, on resume) skips a line cut by a crash.
            with open(path, "a") as f:
                f.write("".join(json.dumps({"rollout": rollout_id + 1, **g}) + "\n" for g in groups))
    except Exception:
        logger.exception("rl_metrics: group records failed for rollout %d", rollout_id + 1)
    try:
        metrics = task_metrics(part, samples_per_prompt)
        if metrics is None:
            return
        row = {"rollout": rollout_id + 1, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "step_time_s": step_time_s,
               **metrics, "updates": update_metrics(result)}
        brief = " ".join(
            f"{task}:r={m['reward']:.2f},z={m['zero_adv_groups']}/{m['groups']},tr={m['truncated']},"
            f"len={m['mean_loss_tokens']:.0f},lp={m['mean_rollout_logp']:.3f},"
            + "/".join(f"{route[:4]}{v['n']}" for route, v in m["routes"].items())
            for task, m in metrics["tasks"].items()
        )
        ups = " ".join(
            f"u{i + 1}[gn={u['grad_norm'] or 0:.3f} ratio={u['ratio_mean'] or 0:.4f}±{u['ratio_std'] or 0:.4f} "
            f"clip={u['clip_fraction'] or 0:.3f}]"
            for i, u in enumerate(row["updates"])
        )
        logger.info("rl_metrics rollout %d (%.0fs): %s | %s", rollout_id + 1, step_time_s, brief, ups)
        path = os.environ.get("UNIRL_RL_METRICS")
        if path:
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
    except Exception:  # metrics must never stop training
        logger.exception("rl_metrics: failed for rollout %d", rollout_id + 1)


__all__ = ["group_records", "record", "task_metrics", "update_metrics"]
