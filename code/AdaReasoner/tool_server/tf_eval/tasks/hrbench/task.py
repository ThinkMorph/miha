"""HR-Bench loader and fully offline deterministic evaluator."""

import base64
import io
import math
import os
import string
import sys
from collections import defaultdict

from datasets import load_dataset
from PIL import Image

from ...analysis.visual_search_event_trace import (
    aggregate_trace_by_subset,
    aggregate_trace_summaries,
    extract_option_letter,
    summarize_visual_search_trace,
)
from ...utils.log_utils import get_logger
from ...utils.route_prompts import hrbench_option_letter_instruction
from ...utils.task_utils import get_task_config_from_current_dir


sys.path.append(os.path.dirname(os.path.abspath(__file__)))
logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def decode_base64_to_image(base64_string, target_size=-1):
    try:
        image = Image.open(io.BytesIO(base64.b64decode(base64_string))).convert("RGB")
        if target_size > 0:
            image.thumbnail((target_size, target_size))
        return image
    except Exception as error:
        logger.error(f"Failed to decode base64 image: {error}")
        return None


def _present(value):
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return bool(str(value).strip())


def extract_options(doc):
    return {
        letter: doc[letter]
        for letter in string.ascii_uppercase
        if letter in doc and _present(doc[letter])
    }


def load_data_function():
    dataset = load_dataset(
        task_config["dataset_path"],
        task_config.get("dataset_name", "hrbench_version_split"),
        split=task_config.get("test_split", "hrbench_4k"),
        token=True,
    )
    num_samples = task_config.get("num_sample")
    if num_samples:
        dataset = dataset.select(range(min(num_samples, len(dataset))))

    meta_data = []
    for row_index, item in enumerate(dataset):
        image = decode_base64_to_image(item["image"])
        image_decode_success = image is not None
        if image is None:
            # Keep a deterministic missing-image record instead of silently
            # changing the evaluation denominator.
            image = Image.new("RGB", (1, 1), "black")
        question = item["question"].strip()
        options = extract_options(item)
        option_text = "".join(
            f"{letter}. {value}\n" for letter, value in options.items()
        )
        index = item.get("index", row_index)
        meta_data.append(
            {
                "idx": f"hrbench_{row_index}",
                "image": image,
                "text": (
                    f"{question}\n{option_text}"
                    f"{hrbench_option_letter_instruction()}"
                ),
                "answer": item["answer"],
                "question": question,
                "options": options,
                "category": item.get("category", "unknown"),
                "cycle_category": item.get("cycle_category", "unknown"),
                "index": index,
                "image_decode_success": image_decode_success,
            }
        )
    logger.info(f"Total data number: {len(meta_data)}")
    return meta_data


def evaluate_function(results, meta_data):
    """Score HR-Bench without OpenAI or any other network judge."""
    results_dict = {result["idx"]: result for result in results}
    compare_logs = []
    category_scores = defaultdict(list)
    cycle_category_scores = defaultdict(list)
    base_question_scores = defaultdict(list)

    for meta in meta_data:
        sample_id = meta["idx"]
        result = results_dict.get(sample_id)
        payload = result.get("results", {}) if result else {}
        raw_prediction = payload.get("final_answer")
        prediction = extract_option_letter(raw_prediction, meta["options"])
        gold = str(meta["answer"]).strip().upper()
        score = float(prediction == gold)
        category_scores[str(meta["category"])].append(score)
        cycle_category_scores[str(meta["cycle_category"])].append(score)
        base_question_scores[str(meta["index"])].append(score)
        trace = summarize_visual_search_trace(payload)
        compare_logs.append(
            {
                "idx": sample_id,
                "index": meta["index"],
                "category": meta["category"],
                "cycle_category": meta["cycle_category"],
                "question": meta["question"],
                "options": meta["options"],
                "gold": gold,
                "pred": raw_prediction,
                "normalized_pred": prediction,
                "score": score,
                "image_decode_success": meta["image_decode_success"],
                "trace": trace,
            }
        )

    def summarize(groups):
        return {
            name: {
                "correct": int(sum(scores)),
                "total": len(scores),
                "accuracy": sum(scores) / len(scores) if scores else 0.0,
            }
            for name, scores in sorted(groups.items())
        }

    total = len(compare_logs)
    correct = sum(int(row["score"]) for row in compare_logs)
    category_summary = summarize(category_scores)
    cycle_category_summary = summarize(cycle_category_scores)
    macro_accuracy = (
        sum(item["accuracy"] for item in category_summary.values())
        / len(category_summary)
        if category_summary
        else 0.0
    )
    cycle_macro_accuracy = (
        sum(item["accuracy"] for item in cycle_category_summary.values())
        / len(cycle_category_summary)
        if cycle_category_summary
        else 0.0
    )
    cycle_consistent = sum(
        bool(scores) and all(score == 1.0 for score in scores)
        for scores in base_question_scores.values()
    )
    base_question_total = len(base_question_scores)
    return {
        "overall_accuracy": correct / total if total else 0.0,
        "macro_category_accuracy": macro_accuracy,
        # Backward-compatible names used by existing AdaEval result readers.
        "overall_average": macro_accuracy,
        "cycle_overall_average": cycle_macro_accuracy,
        "correct": correct,
        "total": total,
        "category_scores": {
            name: metrics["accuracy"]
            for name, metrics in category_summary.items()
        },
        "cycle_category_scores": {
            name: metrics["accuracy"]
            for name, metrics in cycle_category_summary.items()
        },
        "category_metrics": category_summary,
        "cycle_category_metrics": cycle_category_summary,
        "cycle_consistency": {
            "consistent_correct": cycle_consistent,
            "total_base_questions": base_question_total,
            "rate": (
                cycle_consistent / base_question_total
                if base_question_total
                else 0.0
            ),
        },
        "trace_metrics": aggregate_trace_summaries(
            row["trace"] for row in compare_logs
        ),
        "trace_metrics_by_category": aggregate_trace_by_subset(
            compare_logs, "category"
        ),
        "compare_logs": compare_logs,
        "meta_data": meta_data,
        "results": results,
    }
