"""Outcome reward with AdaEval's own scorers: 1 when the final answer is correct under the rule the
evaluation reports for the task, else 0. Nothing for format beyond that rule, nothing for tool use."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from unirl.reward.base import BaseRewardComponentSpec
from unirl.types.reward import RewardRequest

from .base import LocalRewardBackend


def score_depth(final_answer: str, meta: Dict[str, Any]) -> float:
    """hardblink_depth strict_score (aurora_depth_eval.evaluate)."""
    from tool_server.aurora_depth_eval import extract_letter_strict

    letter = extract_letter_strict(final_answer)
    return float(letter is not None and letter == meta["answer"])


def score_jigsaw(final_answer: str, meta: Dict[str, Any]) -> float:
    """One option letter, as the ThinkMorph Jigsaw rows answer (<answer>C</answer>)."""
    import re

    match = re.fullmatch(r"\(?\s*([A-Za-z])\s*\)?\.?", str(final_answer).strip())
    return float(match is not None and match.group(1).upper() == meta["answer"])


def score_frozen_lake(final_answer: str, meta: Dict[str, Any]) -> float:
    """Navigation: the moves must reach the goal under the ThinkMorph rule (vsp thinkmorph_rule) on the
    question's map; verify: Yes / No as the gold. The final answer here is the extracted <answer> body."""
    from tool_server.tf_eval.tasks.vsp.task import GOLD_VERIFY, MOVES, STRICT_MOVES, thinkmorph_rule

    body = str(final_answer).strip()
    if meta["task_type"] == "verify":
        return float(body.lower() == GOLD_VERIFY[str(meta["answer"]).lower().strip()])
    if not STRICT_MOVES.fullmatch(body):
        return 0.0
    return float(thinkmorph_rule([ch for ch in body if ch in MOVES], meta["grid"]))


def _normalize(text: str) -> str:
    import re
    import string

    text = str(text).lower().strip()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


_VS_KEYS: Dict[str, Dict[str, Any]] = {}  # pid -> answer key (load_visual_search_keys)
_COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "silver",
           "gold", "beige", "tan", "navy", "maroon", "olive", "cream", "khaki", "teal", "violet", "cyan", "turquoise")


def load_visual_search_keys(path: str) -> int:
    """Answer keys of the Visual Search questions whose gold answer is a sentence, by pid; returns how many. An empty path loads none."""
    import json

    _VS_KEYS.clear()
    if path:
        with open(path) as f:
            _VS_KEYS.update(json.load(f)["keys"])
    return len(_VS_KEYS)


def _has(text: str, phrase: str) -> bool:
    import re

    phrase = _normalize(phrase)
    return bool(phrase) and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def _meets_key(answer: str, key: Dict[str, Any]) -> bool:
    """Whether a normalized answer meets a sentence question's key."""
    words = answer.split()
    if not words or len(words) > int(key.get("max_words", 40)):
        return False
    if key.get("yesno"):
        return words[0] == key["yesno"]
    if any(_has(answer, phrase) for phrase in key.get("forbid", ())):
        return False
    if not all(any(_has(answer, phrase) for phrase in group) for group in key.get("require", ())):
        return False
    colors = key.get("colors")
    if colors:
        named = {"gray" if w == "grey" else w for w in words if w in _COLORS or w == "grey"}
        groups = [[c] if isinstance(c, str) else list(c) for c in colors]
        if not all(named & set(group) for group in groups):
            return False
        allowed = {c for group in groups for c in group} | set(key.get("colors_allow", ()))
        if named - allowed:
            return False
    return True


def score_visual_search(final_answer: str, meta: Dict[str, Any]) -> float:
    """Open-ended Visual Search training questions (the answer is a word, number or short phrase):
    normalized exact match (case, punctuation, articles and spacing ignored). A question whose gold answer is a
    sentence also scores 1 when the answer meets its key (meta["answer_key"], or the loaded keys by pid)."""
    answer = _normalize(final_answer)
    if answer == _normalize(meta["answer"]):
        return 1.0
    key = meta.get("answer_key") or _VS_KEYS.get(meta.get("pid", ""))
    return float(bool(key) and _meets_key(answer, key))


SCORERS = {
    "depth": score_depth,
    "jigsaw": score_jigsaw,
    "frozen_lake": score_frozen_lake,
    "visual_search": score_visual_search,
}


class AdaEvalRewardScorer(LocalRewardBackend):
    """Per-row task scorer chosen by ``metadata["task"]``; an empty final answer (failed rollout) scores 0."""

    canonical_model_name = "adaeval"
    input_kind = "text"

    def __init__(self, *, config: "AdaEvalRewardSpec", base_device: str) -> None:
        del base_device
        super().__init__()
        from unirl.models.thinkmorph_bagel.bundle import ensure_code_paths

        ensure_code_paths(config.thinkmorph_root, config.adareasoner_root)
        if config.visual_search_answer_keys:
            load_visual_search_keys(config.visual_search_answer_keys)

    def _load_model(self) -> None:
        pass

    def _compute_model_rewards(self, request: RewardRequest) -> List[float]:
        texts = request.texts
        if texts is None:
            raise ValueError("AdaEvalRewardScorer requires request.texts (final answers)")
        metadata = request.metadata or [None] * len(texts)
        rewards: List[float] = []
        for text, meta in zip(texts, metadata):
            if meta is None or meta.get("task") not in SCORERS:
                raise ValueError(f"AdaEvalRewardScorer: no scorer for row metadata {meta!r:.200}")
            rewards.append(SCORERS[meta["task"]](text, meta) if text else 0.0)
        return rewards


@dataclass
class AdaEvalRewardSpec(BaseRewardComponentSpec):
    thinkmorph_root: str = ""
    adareasoner_root: str = ""
    # 11-03: answer keys of the Visual Search sentence-answer questions (data/unified/rl_1101/
    # visual_search_answer_keys_1103.json); empty: exact match only, as the 11-02 run.
    visual_search_answer_keys: str = ""


__all__ = ["AdaEvalRewardScorer", "AdaEvalRewardSpec", "SCORERS", "load_visual_search_keys"]
