"""Shared question wording and scoring of the AURORA Depth 10-13 evaluation tasks (aurora_depth_test, blink_depth,
hardblink_depth, cvbench_depth; protocol aurora_depth_1013 in ThinkMorph/prompt_protocol.py).

The aurora_depth500_sft_1013 corpus asks "<question>\\nAnswer with the letter of your choice, for example A." and
answers <answer>X</answer> with X the letter of the closest point. Every task appends the same format sentence to its
own question text. Strict scoring: the final answer must be one letter A-E, optionally as "(A)", "A." or
"\\boxed{A}" -- nothing else counts. Accuracy is also reported per subset (number of points, benchmark part).
"""

from __future__ import annotations

import re
from collections import defaultdict

FORMAT_SENTENCE = "Answer with the letter of your choice, for example A."


def with_format(question: str) -> str:
    if "\\boxed" in question:
        raise ValueError("depth questions must not carry a \\boxed{} instruction")
    return question.rstrip() + "\n" + FORMAT_SENTENCE


def letter_of(answer: str) -> str:
    """'(C)' / 'C' -> 'C'."""
    m = re.fullmatch(r"\s*\(?\s*([A-Ea-e])\s*\)?\s*", str(answer))
    if not m:
        raise ValueError(f"not a letter answer: {answer!r}")
    return m.group(1).upper()


def extract_letter_strict(pred):
    if pred is None:
        return None
    text = str(pred).strip()
    m = re.fullmatch(r"\\boxed\{\s*(.*?)\s*\}", text)
    if m:
        text = m.group(1).strip()
    m = re.fullmatch(r"\(?\s*([A-Ea-e])\s*\)?\.?", text)
    return m.group(1).upper() if m else None


def evaluate(results, meta_data, logger=None):
    results_dict = {res["idx"]: res for res in results}
    logs, correct, per = [], 0, defaultdict(lambda: [0, 0])
    for meta in meta_data:
        res = results_dict.get(meta["idx"])
        prediction = res["results"].get("final_answer") if res else None
        letter = extract_letter_strict(prediction)
        score = float(letter is not None and letter == meta["answer"])
        correct += score
        for key in (f"points={meta['k']}", f"part={meta['category']}"):
            per[key][0] += score
            per[key][1] += 1
        logs.append({"idx": meta["idx"], "category": meta["category"], "k": meta["k"], "gold": meta["answer"],
                     "pred": prediction, "strict_extracted": letter, "strict_score": score})
    total = len(meta_data)
    accuracy = correct / total if total else 0.0
    by_subset = {k: {"accuracy": c / n, "correct": c, "total": n} for k, (c, n) in sorted(per.items())}
    if logger:
        logger.info(f"strict accuracy {accuracy:.4f} ({correct}/{total}); " +
                    ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in by_subset.items()))
    return {"accuracy": accuracy, "overall_accuracy": accuracy, "strict_overall_accuracy": accuracy,
            "strict_total_correct": correct, "total_correct": correct, "total_samples": total,
            "strict_by_subset": by_subset, "compare_logs": logs,
            "meta_data": {m["idx"]: {k: v for k, v in m.items() if k != "images"} for m in meta_data},
            "results": results}
