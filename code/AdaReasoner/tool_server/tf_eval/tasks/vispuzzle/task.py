"""ThinkMorph VisPuzzle (400 rearrangement puzzles; 1x2, 2x1, 1x3, 3x1, 2x2).

The question is assembled exactly like ThinkMorph's Jigsaw_Assembly training questions: the puzzle
description, then "Select the correct answer from the following 2 choices:" (two parts) or "Select the
correct statement from the following choices:" (three or four parts), then "(A) ..." per option.
Scoring is strict: the final answer must be one option letter (optionally in parentheses or \\boxed{})
or exactly one option's text.
"""

from ...utils.task_utils import *
from ...utils.utils import *
from ...utils.log_utils import get_logger
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from datasets import load_dataset

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def build_question(question, options):
    if len(options) == 2:
        header = "Select the correct answer from the following 2 choices:"
    else:
        header = "Select the correct statement from the following choices:"
    lines = [f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options)]
    return question.strip() + "\n\n" + header + "\n\n" + "\n".join(lines)


def layout_of(question):
    m = re.search(r"forming a (\d)\s*[×x]\s*(\d)", question)
    return f"{m.group(1)}x{m.group(2)}" if m else "unknown"


def load_vispuzzle(dataset_path, splits):
    """ADAEVAL_VISPUZZLE_DATASET may name a local copy of the Hub repository
    (a directory holding data/<split>-00000-of-00001.parquet), so that offline
    nodes read the same rows; otherwise the Hub dataset is loaded."""
    root = Path(dataset_path)
    if not root.is_dir():
        return load_dataset(dataset_path)
    files = {}
    for split in splits:
        candidates = [root / "data" / f"{split}-00000-of-00001.parquet", root / f"{split}-00000-of-00001.parquet"]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise FileNotFoundError(f"VisPuzzle split {split} not found under {root}")
        files[split] = str(found)
    return load_dataset("parquet", data_files=files)


def load_data_function():
    dataset_path = os.environ.get("ADAEVAL_VISPUZZLE_DATASET", task_config.get("dataset_path"))
    num_samples = task_config.get("num_sample")
    splits = task_config.get("split", ["test"])
    if not isinstance(splits, list):
        splits = [splits]
    dataset = load_vispuzzle(dataset_path, splits)
    meta_data = []
    for split in splits:
        rows = dataset[split]
        if num_samples:
            rows = rows.select(range(min(num_samples, len(rows))))
        for item in rows:
            options = list(item["options"])
            if item["answer"] not in options:
                raise ValueError(f"VisPuzzle {item['pid']}: answer is not one of the options")
            meta_data.append({
                "idx": f"vispuzzle_{item['pid']}",
                "images": [item["problem_image"]],
                "text": build_question(item["question"], options),
                "answer": chr(65 + options.index(item["answer"])),
                "choices": options,
                "category": layout_of(item["question"]),
                "split": split,
            })
    logger.info(f"总数据数量: {len(meta_data)}")
    return meta_data


def extract_letter(pred, choices):
    """Strict: one letter, '(A)', '\\boxed{A}', 'A.' or exactly one option's text; otherwise None."""
    if pred is None:
        return None
    text = str(pred).strip()
    m = re.fullmatch(r"\\boxed\{\s*(.*?)\s*\}", text)
    if m:
        text = m.group(1).strip()
    m = re.fullmatch(r"\(?\s*([A-Da-d])\s*\)?\.?", text)
    if m:
        return m.group(1).upper()
    norm = lambda s: re.sub(r"\s+", " ", s).strip().rstrip(".").lower()
    hits = [i for i, c in enumerate(choices) if norm(c) == norm(text)]
    return chr(65 + hits[0]) if len(hits) == 1 else None


def rule_based_verify(gold, pred, choices):
    letter = extract_letter(pred, choices)
    return 1.0 if letter is not None and letter == gold else 0.0


def evaluate_function(results, meta_data):
    results_dict = {res["idx"]: res for res in results}
    meta_dict = {meta["idx"]: meta for meta in meta_data}
    compare_logs = []
    total_correct, total_samples = 0.0, 0
    by_layout = defaultdict(lambda: {"correct": 0.0, "total": 0})
    for idx, meta in meta_dict.items():
        prediction = results_dict[idx]["results"]["final_answer"] if idx in results_dict else None
        score = rule_based_verify(meta["answer"], prediction, meta["choices"])
        total_correct += score
        total_samples += 1
        by_layout[meta["category"]]["correct"] += score
        by_layout[meta["category"]]["total"] += 1
        compare_logs.append({"idx": idx, "category": meta["category"], "gold": meta["answer"], "pred": prediction,
                             "extracted": extract_letter(prediction, meta["choices"]), "score": score,
                             "question": meta["text"], "split": meta["split"]})
    accuracy = total_correct / total_samples if total_samples else 0.0
    layout_accuracy = {k: v["correct"] / v["total"] for k, v in sorted(by_layout.items()) if v["total"]}
    logger.info(f"总体准确率: {accuracy:.4f} ({total_correct}/{total_samples})")
    for k, acc in layout_accuracy.items():
        logger.info(f"{k} 准确率: {acc:.4f} ({by_layout[k]['correct']}/{by_layout[k]['total']})")
    # The scoring above is already strict, so official and strict coincide.
    return {"accuracy": accuracy, "overall_accuracy": accuracy, "strict_overall_accuracy": accuracy,
            "strict_layout_accuracy": layout_accuracy,
            "total_correct": total_correct, "total_samples": total_samples,
            "layout_accuracy": layout_accuracy, "compare_logs": compare_logs, "meta_data": meta_dict,
            "results": results}
