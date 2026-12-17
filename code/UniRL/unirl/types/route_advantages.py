from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

ROUTES = ("answer", "text", "tool", "image", "switch")
ACTION_MARKERS = (("<tool_call>", "tool"), ("<image_start>", "image"), ("<answer>", "answer"))
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

ROLE_OTHER = 0
ROLE_FIRST = 1
ROLE_SECOND = 2
ROLE_DECISION = 3


@dataclass(frozen=True)
class RouteSplit:
    level1: List[float]
    level2: List[float]
    ability: List[float]

    def total(self) -> List[float]:
        return [a + b + c for a, b, c in zip(self.level1, self.level2, self.ability)]


@dataclass(frozen=True)
class RouteLabel:
    first_action: str
    subgroup: str
    route: str
    first_turn: Optional[int]
    switch_turn: Optional[int]


def _shrunk(peers: Sequence[float], parent: float, k: float) -> float:
    n = len(peers)
    if n == 0:
        return parent
    mean = sum(peers) / n
    if k <= 0.0:
        return mean
    return (n * mean + k * parent) / (n + k)


def split_group_advantages(
    rewards: Sequence[float],
    first_action: Sequence[Hashable],
    subgroup: Sequence[Hashable],
    *,
    leave_one_out: bool = True,
    shrink_k: float = 0.0,
) -> RouteSplit:
    n = len(rewards)
    if len(first_action) != n or len(subgroup) != n:
        raise ValueError("split_group_advantages: rewards, first_action and subgroup differ in length")
    finite = [isinstance(r, (int, float)) and math.isfinite(float(r)) for r in rewards]
    level1 = [0.0] * n
    level2 = [0.0] * n
    ability = [0.0] * n
    for i in range(n):
        if not finite[i]:
            continue
        r = float(rewards[i])
        others = [j for j in range(n) if finite[j] and (j != i or not leave_one_out)]
        group_vals = [float(rewards[j]) for j in others]
        if not group_vals:
            continue
        v = sum(group_vals) / len(group_vals)
        heap_vals = [float(rewards[j]) for j in others if first_action[j] == first_action[i]]
        q1 = _shrunk(heap_vals, v, shrink_k)
        sub_vals = [
            float(rewards[j]) for j in others if first_action[j] == first_action[i] and subgroup[j] == subgroup[i]
        ]
        q2 = _shrunk(sub_vals, q1, shrink_k)
        level1[i] = q1 - v
        level2[i] = q2 - q1
        ability[i] = r - q2
    return RouteSplit(level1=level1, level2=level2, ability=ability)


def mark_turn(text: str, ids: Sequence[int], decode: Any) -> Dict[str, Any]:
    ids = list(ids)
    close = text.find(THINK_CLOSE)
    start = close + len(THINK_CLOSE) if close >= 0 else 0
    best: Optional[Tuple[int, str, str]] = None
    for marker, action in ACTION_MARKERS:
        at = text.find(marker, start)
        if at >= 0 and (best is None or at < best[0]):
            best = (at, marker, action)
    total = len(ids) + 1
    if best is None or not ids:
        return {"action": "none", "think": THINK_OPEN in text, "tokens": total, "decision": total}
    at, marker, action = best
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if marker in decode(ids[:mid])[start:]:
            hi = mid
        else:
            lo = mid + 1
    return {"action": action, "think": THINK_OPEN in text[:at], "tokens": total, "decision": lo}


def turn_marks(segments: Sequence[Mapping[str, Any]], tokenizer: Any) -> List[Dict[str, Any]]:
    marks: List[Dict[str, Any]] = []
    for segment in segments:
        if segment["type"] != "assistant_text":
            continue
        ids = segment.get("token_ids")
        if ids is None:
            ids = tokenizer.encode(segment["text"])
        ids = list(ids)
        marks.append(mark_turn(tokenizer.decode(ids), ids, tokenizer.decode))
    return marks


def classify_turns(turns: Sequence[Mapping[str, Any]]) -> RouteLabel:
    first_turn = next((k for k, turn in enumerate(turns) if turn["action"] != "none"), None)
    if first_turn is None:
        return RouteLabel("none", "none", "none", None, None)
    action = str(turns[first_turn]["action"])
    if action == "answer":
        first = "text" if any(bool(turn.get("think")) for turn in turns[: first_turn + 1]) else "answer"
        return RouteLabel(first, first, first, first_turn, None)
    other = "image" if action == "tool" else "tool"
    switch_turn = next((k for k in range(first_turn + 1, len(turns)) if turns[k]["action"] == other), None)
    if switch_turn is None:
        return RouteLabel(action, "stay", action, first_turn, None)
    return RouteLabel(action, "switch", "switch", first_turn, switch_turn)


def token_roles(turns: Sequence[Mapping[str, Any]], label: RouteLabel) -> List[int]:
    roles: List[int] = []
    two_level = label.first_action in ("tool", "image")
    for k, turn in enumerate(turns):
        tokens, decision = int(turn["tokens"]), int(turn["decision"])
        if not 0 <= decision <= tokens:
            raise ValueError(f"token_roles: turn {k} has decision {decision} outside its {tokens} tokens")
        if label.first_turn is None or k <= label.first_turn:
            role = ROLE_FIRST
        elif two_level and (label.switch_turn is None or k <= label.switch_turn):
            role = ROLE_SECOND
        else:
            role = ROLE_DECISION
        roles.extend([role] * decision)
        roles.extend([ROLE_OTHER] * (tokens - decision))
    return roles


def token_advantages(
    roles: Sequence[int],
    *,
    level1: float,
    level2: float,
    ability: float,
    alpha: float,
    beta: float,
    beta_outside: float,
) -> List[float]:
    by_role = {
        ROLE_OTHER: beta_outside * ability,
        ROLE_FIRST: alpha * level1 + beta * ability,
        ROLE_SECOND: alpha * level2 + beta * ability,
        ROLE_DECISION: beta * ability,
    }
    return [by_role[role] for role in roles]


class ShareFloor:
    def __init__(self, *, floor: float, coef: float, decay: float) -> None:
        if not 0.0 <= floor < 1.0:
            raise ValueError(f"ShareFloor: floor must be in [0, 1), got {floor}")
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"ShareFloor: decay must be in [0, 1), got {decay}")
        self.floor = float(floor)
        self.coef = float(coef)
        self.decay = float(decay)
        self.shares: Dict[str, Dict[str, float]] = {}

    def update(self, task: str, routes: Sequence[str]) -> Dict[str, float]:
        counted = [route for route in routes if route in ROUTES]
        if not counted:
            return dict(self.shares.get(task, {}))
        now = {route: counted.count(route) / len(counted) for route in ROUTES}
        kept = self.shares.get(task)
        if kept is None:
            self.shares[task] = now
        else:
            self.shares[task] = {
                route: self.decay * kept[route] + (1.0 - self.decay) * now[route] for route in ROUTES
            }
        return dict(self.shares[task])

    def bonus(self, task: str, route: str) -> float:
        if self.floor <= 0.0 or self.coef == 0.0 or route not in ROUTES:
            return 0.0
        share = self.shares.get(task, {}).get(route)
        if share is None or share >= self.floor:
            return 0.0
        return self.coef * (self.floor - share) / self.floor

    def state(self) -> Dict[str, Dict[str, float]]:
        return {task: dict(shares) for task, shares in self.shares.items()}

    def load(self, state: Mapping[str, Mapping[str, float]]) -> None:
        self.shares = {
            str(task): {route: float(shares.get(route, 0.0)) for route in ROUTES} for task, shares in state.items()
        }


__all__ = [
    "ACTION_MARKERS",
    "ROLE_DECISION",
    "ROLE_FIRST",
    "ROLE_OTHER",
    "ROLE_SECOND",
    "ROUTES",
    "RouteLabel",
    "RouteSplit",
    "ShareFloor",
    "classify_turns",
    "mark_turn",
    "split_group_advantages",
    "token_advantages",
    "token_roles",
    "turn_marks",
]
