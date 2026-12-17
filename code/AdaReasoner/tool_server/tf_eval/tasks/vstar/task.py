"""V*Bench loading and deterministic Visual Search evaluation."""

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
from ...utils.route_prompts import replace_dataset_answer_instruction
from ...utils.task_utils import get_task_config_from_current_dir
from ...utils.utils import load_image


sys.path.append(os.path.dirname(os.path.abspath(__file__)))
logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


# V*'s images are ~3.4 MP, while the internal-generation training corpus is
# ~0.19 MP.  Capping the pixel budget here tests whether the generation route
# is suppressed by that scale gap rather than by the routing decision itself.
# Unset (the default) leaves every image untouched.
MAX_INPUT_PIXELS = int(os.environ.get("ADAEVAL_MAX_INPUT_PIXELS", "0"))


def _cap_pixels(image):
    """Downscale to at most MAX_INPUT_PIXELS, preserving aspect ratio."""
    if MAX_INPUT_PIXELS <= 0:
        return image
    width, height = image.size
    if width * height <= MAX_INPUT_PIXELS:
        return image
    scale = (MAX_INPUT_PIXELS / (width * height)) ** 0.5
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    from PIL import Image as _Image
    return image.resize(size, _Image.LANCZOS)


def load_data_function():
    dataset = load_dataset(task_config["dataset_path"], split="test")
    num_samples = task_config.get("num_sample")
    if num_samples:
        dataset = dataset.select(range(min(num_samples, len(dataset))))

    meta_data = []
    for row_index, item in enumerate(dataset):
        question_id = item.get("question_id", row_index)
        meta_data.append(
            {
                "idx": f"vstar_{question_id}",
                "image": _cap_pixels(load_image(item["image"])),
                "text": replace_dataset_answer_instruction(item["text"]),
                "answer": item["label"],
                "category": item["category"],
                "question_id": question_id,
            }
        )
    logger.info(f"Total data number: {len(meta_data)}")
    return meta_data


def evaluate_function(results, meta_data):
    """Score the fixed V* test set and attach ordered route summaries."""
    results_dict = {result["idx"]: result for result in results}
    compare_logs = []
    category_stats = {
        "direct_attributes": {"correct": 0, "total": 0},
        "relative_position": {"correct": 0, "total": 0},
    }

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
                "question_id": meta.get("question_id"),
                "category": category,
                "gold": gold,
                "pred": raw_prediction,
                "normalized_pred": prediction,
                "score": score,
                "question": meta["text"],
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
