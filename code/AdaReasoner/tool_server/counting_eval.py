"""Question wording and strict scoring of the Counting 10-12 evaluation (task countbenchqa; protocol counting_1012
in ThinkMorph/prompt_protocol.py).

The counting_sft_1012 corpus asks "<question> Answer with a single integer." (data_generation/counting/
common.py FORMAT_LINE, joined by one space) and answers <answer>N</answer>. Strict scoring: the final answer must be
one non-negative integer written in digits (optionally inside \\boxed{}), equal to the ground truth; words, ranges,
decimals or extra text score 0. Accuracy is also reported per ground-truth count.
"""

from __future__ import annotations

import re
from collections import defaultdict

FORMAT_LINE = "Answer with a single integer."


def with_format(question: str) -> str:
    if "\\boxed" in question:
        raise ValueError("counting questions must not carry a \\boxed{} instruction")
    return question.strip() + " " + FORMAT_LINE


def extract_int_strict(pred):
    if pred is None:
        return None
    text = str(pred).strip()
    m = re.fullmatch(r"\\boxed\{\s*(.*?)\s*\}", text)
    if m:
        text = m.group(1).strip()
    return int(text) if re.fullmatch(r"\d{1,4}", text) else None


def evaluate(results, meta_data, logger=None):
    results_dict = {res["idx"]: res for res in results}
    logs, correct, per = [], 0, defaultdict(lambda: [0, 0])
    for meta in meta_data:
        res = results_dict.get(meta["idx"])
        prediction = res["results"].get("final_answer") if res else None
        value = extract_int_strict(prediction)
        score = float(value is not None and value == meta["answer"])
        correct += score
        per[f"count={meta['k']}"][0] += score
        per[f"count={meta['k']}"][1] += 1
        logs.append({"idx": meta["idx"], "category": meta["category"], "k": meta["k"], "gold": meta["answer"],
                     "pred": prediction, "strict_extracted": value, "strict_score": score})
    total = len(meta_data)
    accuracy = correct / total if total else 0.0
    by_subset = {k: {"accuracy": c / n, "correct": c, "total": n}
                 for k, (c, n) in sorted(per.items(), key=lambda kv: int(kv[0].split("=")[1]))}
    if logger:
        logger.info(f"strict accuracy {accuracy:.4f} ({correct}/{total}); " +
                    ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in by_subset.items()))
    return {"accuracy": accuracy, "overall_accuracy": accuracy, "strict_overall_accuracy": accuracy,
            "strict_total_correct": correct, "total_correct": correct, "total_samples": total,
            "strict_by_subset": by_subset, "compare_logs": logs,
            "meta_data": {m["idx"]: {k: v for k, v in m.items() if k != "images"} for m in meta_data},
            "results": results}
