"""BLINK Spatial_Relation loading and deterministic evaluation.

Chosen as a generation-route counterpart to V*.  V* asks for a tiny detail in a
high-resolution photo, so the only useful action is a Crop that adds real
pixels; re-rendering an image cannot add detail the source never had, and the
generation route stays unused no matter how the prompt nudges it.  BLINK
Spatial_Relation instead asks about the relation between two ordinary objects
in a normal-resolution scene ("Is the bowl in front of the apple?"), which is
the shape the generation half of the SFT mixture was actually trained on.  No
single crop answers a relational question, so marking or sketching is the
action that can pay off here.
"""

import os
import sys

from datasets import load_dataset

from ...analysis.visual_search_event_trace import (
    aggregate_trace_by_subset,
    aggregate_trace_summaries,
    extract_option_letter,
    summarize_visual_search_trace,
)
from ...utils.log_utils import get_logger
from ...utils.route_prompts import option_letter_instruction
from ...utils.task_utils import get_task_config_from_current_dir
from ...utils.utils import load_image


sys.path.append(os.path.dirname(os.path.abspath(__file__)))
logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def _gold_letter(answer):
    """BLINK stores gold as "(B)"; keep only the letter."""
    letter = str(answer).strip().strip("()").strip()
    if not letter:
        raise ValueError(f"BLINK answer {answer!r} carries no option letter")
    return letter[0].upper()


def load_data_function():
    dataset = load_dataset(
        task_config["dataset_path"], task_config["dataset_config"]
    )[task_config.get("split", "val")]
    num_samples = task_config.get("num_sample")
    if num_samples:
        dataset = dataset.select(range(min(num_samples, len(dataset))))

    meta_data = []
    for row_index, item in enumerate(dataset):
        # Spatial_Relation is single-image; guard rather than silently drop a
        # sample, because a missing image would shift every downstream index.
        if item["image_1"] is None:
            raise ValueError(f"BLINK row {row_index} has no image_1")
        sample_id = item.get("idx") or f"{task_config['dataset_config']}_{row_index + 1}"
        meta_data.append(
            {
                "idx": f"blink_spatial_{sample_id}",
                "image": load_image(item["image_1"]),
                # BLINK's own prompt already renders the question and the
                # lettered choices; only the answer-format line is added. It
                # comes from the same helper V* uses, so the option-letter
                # contract the checkpoint saw stays identical across the two
                # benchmarks by construction and the route distribution is the
                # only thing that differs.
                "text": f"{item['prompt']}\n{option_letter_instruction()}",
                "answer": _gold_letter(item["answer"]),
                "category": item.get("sub_task") or "Spatial Relation",
                "question": item["question"],
            }
        )
    logger.info(f"Total data number: {len(meta_data)}")
    return meta_data


def evaluate_function(results, meta_data):
    """Score BLINK and attach the same route summaries V* reports."""
    results_dict = {result["idx"]: result for result in results}
    compare_logs = []
    category_stats = {}

    for meta in meta_data:
        sample_id = meta["idx"]
        result = results_dict.get(sample_id)
        payload = result.get("results", {}) if result else {}
        raw_prediction = payload.get("final_answer")
        prediction = extract_option_letter(raw_prediction)
        gold = str(meta["answer"]).strip().upper()
        score = float(prediction == gold)
        category = meta["category"]
        stats = category_stats.setdefault(category, {"correct": 0, "total": 0})
        stats["correct"] += int(score)
        stats["total"] += 1
        trace = summarize_visual_search_trace(payload)
        compare_logs.append(
            {
                "idx": sample_id,
                "category": category,
                "gold": gold,
                "pred": raw_prediction,
                "normalized_pred": prediction,
                "score": score,
                "question": meta["question"],
                "trace": trace,
            }
        )

    category_scores = {}
    for category, stats in category_stats.items():
        total = stats["total"]
        category_scores[category] = {
            **stats,
            "accuracy": stats["correct"] / total if total else 0.0,
        }
    total = len(compare_logs)
    correct = sum(int(row["score"]) for row in compare_logs)
    return {
        "overall_accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "category_scores": category_scores,
        "category_res": {
            category: metrics["accuracy"]
            for category, metrics in category_scores.items()
        },
        "trace_metrics": aggregate_trace_summaries(
            row["trace"] for row in compare_logs
        ),
        "trace_metrics_by_category": aggregate_trace_by_subset(
            compare_logs, "category"
        ),
        "compare_logs": compare_logs,
        "meta_data": {meta["idx"]: meta for meta in meta_data},
        "results": results,
    }


def rule_based_verify(gold, pred):
    """Backward-compatible deterministic option verifier."""
    return float(extract_option_letter(pred) == str(gold).strip().upper())
