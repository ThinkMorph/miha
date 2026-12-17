"""TreeBench asked and scored as ThinkMorph-Pro does it (task treebench).

Pro evaluates TreeBench with VLMEvalKit's TreeBench dataset (VLMEvalKit_Thinkmorph at 8d8098b2): the question is laid
out by TreeBench.build_prompt (route_prompts.vlmevalkit_mcq_prompt with TREEBENCH_MCQ_INSTRUCTION), the letter is read
by extract_characters_regex (utils/multiple_choice.py) from the <answer> span, or from the whole prediction when there
is none, and a row scores 1 when that letter is its answer. get_dimension_rating (utils/treebench.py) reports the
accuracy of every Perception and Reasoning subtask, the accuracy over all rows ("Overall", the headline) and "mIoU",
the mean over rows of evaluate_box_iou: the <box>[x1,y1,x2,y2]</box> boxes of the reasoning matched against the row's
target instances. The data are HaochenWang/TreeBench at REVISION, TreeBench.tsv: 405 rows.

As in Pro:
- 68 rows, all Perception/OCR, have no option columns; their question points to options shown in the image, so they
  are asked without an options block or format line.
- Only A-E are read: the 4 rows whose answer is a later letter never score, and one row's answer is not among its
  options.
- Only <box> tags count towards mIoU. A Crop tool call is not one, so a checkpoint that crops instead scores 0 there.

Differences from Pro:
1. "directly" is dropped from the format line (route_prompts, section 6).
2. An empty prediction is rejected (score 0); extract_characters_regex reads an empty string as A. A GENERATION_ERROR
   row counts as empty. Pro's OOM marker, meant never to score, is read as C (the C of "CUDA" in it).
3. The text scored is the model's last turn (model_response[-1]).
4. The model sees the original JPEG bytes; VLMEvalKit re-saves every image with PIL's default JPEG quality first.
"""

from __future__ import annotations

import ast
import base64
import re
import string

import pandas as pd

from .tf_eval.analysis.visual_search_event_trace import (
    aggregate_trace_by_subset,
    aggregate_trace_summaries,
    summarize_visual_search_trace,
)
from .tf_eval.utils.route_prompts import (
    TREEBENCH_MCQ_INSTRUCTION,
    vlmevalkit_mcq_prompt,
)

REPO_ID = "HaochenWang/TreeBench"
REVISION = "a4eb437ab71d14f6ab1a4cf05213d0f72f831b71"
FILENAME = "TreeBench.tsv"
P_SUBTASKS = ["Attributes", "Material", "Physical State", "Object Retrieval", "OCR"]
R_SUBTASKS = ["Perspective Transform", "Ordering", "Contact and Occlusion", "Spatial Containment", "Comparison"]


def load(path=None, num_sample=None, logger=None):
    """Rows of TreeBench.tsv in index order, read as VLMEvalKit reads the TSV (pandas); each image is kept once."""
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO_ID, FILENAME, repo_type="dataset", revision=REVISION)
    images, meta = {}, []
    for row in pd.read_csv(path, sep="\t").to_dict("records"):
        raw = base64.b64decode(row["image"])
        options = {k: row[k] for k in string.ascii_uppercase if k in row and not pd.isna(row[k])}
        meta.append({"idx": f"treebench_{row['index']}", "image": images.setdefault(raw, raw),
                     "text": vlmevalkit_mcq_prompt(row["question"], options, TREEBENCH_MCQ_INSTRUCTION),
                     "answer": row["answer"], "options": options, "category": row["category"],
                     "target_instances": ast.literal_eval(row["target_instances"]), "index": int(row["index"])})
    meta.sort(key=lambda m: m["index"])
    if num_sample:
        meta = meta[:num_sample]
    if logger:
        logger.info(f"treebench: {len(meta)} questions, {len(images)} images from {path}")
    return meta


# --- Pro's scoring (docstrings dropped; the same results, written so ruff accepts it) -----------------------------

def extract_characters_regex(s, choices=('(A)', '(B)', '(C)', '(D)', '(E)')):
    if type(s) is dict:
        s = ''
    s = s.strip()
    answer_prefixes = [
        'The best answer is',
        'The correct answer is',
        'The answer is',
        'The answer',
        'The best option isThe correct option is',  # Pro's list misses a comma here
        'Best answer:Best option:',  # and here
    ]
    for answer_prefix in answer_prefixes:
        s = s.replace(answer_prefix, '')

    if len(s.split()) > 10 and not re.search('[ABCDE]', s):
        return ''
    matches = re.search(r'[ABCDE]', s)
    if matches is None:
        for choice in choices:
            if s.lower() in choice.lower():
                return choice[1]
        return ''
    return matches[0]


def evaluate_box_iou(predict_str: str, target_instances: list) -> float:
    pattern = r"<box>(.*?)</box>"
    matches = re.findall(pattern, predict_str, re.DOTALL)

    all_boxes = []

    for match in matches:
        box = match.strip()

        coord_pattern = r'\[(\d+),(\d+),(\d+),(\d+)\]'
        coord_match = re.match(coord_pattern, box)

        if coord_match:
            x1, y1, x2, y2 = map(int, coord_match.groups())

            if x1 < x2 and y1 < y2:
                all_boxes.append([x1, y1, x2, y2])

    if len(all_boxes) == 0:
        return 0

    target_boxes = target_instances
    if len(target_boxes) == 0:
        return len(all_boxes) > 0

    def calculate_average_iou(pred_boxes, target_boxes):
        def compute_iou(box1, box2):
            x1_min, y1_min, x1_max, y1_max = box1
            x2_min, y2_min, x2_max, y2_max = box2

            inter_x_min = max(x1_min, x2_min)
            inter_y_min = max(y1_min, y2_min)
            inter_x_max = min(x1_max, x2_max)
            inter_y_max = min(y1_max, y2_max)

            inter_width = max(0, inter_x_max - inter_x_min)
            inter_height = max(0, inter_y_max - inter_y_min)
            inter_area = inter_width * inter_height

            area1 = (x1_max - x1_min) * (y1_max - y1_min)
            area2 = (x2_max - x2_min) * (y2_max - y2_min)

            union_area = area1 + area2 - inter_area

            return inter_area / union_area if union_area > 0 else 0.0

        pred_coords = pred_boxes
        target_coords = target_boxes

        total_iou = 0.0
        num_targets = len(target_boxes)

        if num_targets == 0:
            return 0.0

        for t_coord in target_coords:
            best_iou = 0.0
            for p_coord in pred_coords:
                iou = compute_iou(t_coord, p_coord)
                best_iou = max(best_iou, iou)
            total_iou += best_iou

        return total_iou / num_targets

    return calculate_average_iou(all_boxes, target_boxes)


def get_dimension_rating(logs):
    """utils/treebench.py get_dimension_rating over the scored rows: the accuracy of every subtask, the accuracy over
    all rows ("Overall") and the mean IoU over all rows ("mIoU")."""
    counts = {"Perception": {s: [0, 0] for s in P_SUBTASKS}, "Reasoning": {s: [0, 0] for s in R_SUBTASKS}}
    for log in logs:
        parts = log["category"].split("/")
        counts[parts[0]][parts[1]][0] += log["score"]
        counts[parts[0]][parts[1]][1] += 1
    hits = sum(h for subtasks in counts.values() for h, _ in subtasks.values())
    total = sum(n for subtasks in counts.values() for _, n in subtasks.values())
    rating = {"Overall": hits / total if total else 0.0}
    for task, subtasks in counts.items():
        rating[task] = {s: h / n if n else 0 for s, (h, n) in subtasks.items()}
    rating["mIoU"] = sum(log["iou"] for log in logs) / len(logs) if logs else 0.0
    return rating


# --- Scoring ------------------------------------------------------------------------------------------------------

def evaluate(results, meta_data, logger=None):
    results_dict = {res["idx"]: res for res in results}
    logs = []
    for meta in meta_data:
        res = results_dict.get(meta["idx"])
        payload = res.get("results", {}) if res else {}
        if payload.get("final_answer") == "GENERATION_ERROR":
            text = ""
        else:
            text = str((payload.get("model_response") or [""])[-1])
        match_cot = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
        cot = match_cot.group(1).strip() if match_cot else text
        match_pred = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        pred = match_pred.group(1).strip().upper() if match_pred else text
        letter = extract_characters_regex(pred) if pred.strip() else ""
        logs.append({"idx": meta["idx"], "index": meta["index"], "category": meta["category"], "gold": meta["answer"],
                     "pred": payload.get("final_answer"), "extracted": letter, "rejected": letter == "",
                     "iou": float(evaluate_box_iou(cot, meta["target_instances"])),
                     "score": float(letter == meta["answer"]), "trace": summarize_visual_search_trace(payload)})
    rating = get_dimension_rating(logs)
    correct = sum(log["score"] for log in logs)
    rejected = sum(log["rejected"] for log in logs)
    if logger:
        logger.info(f"TreeBench Overall {rating['Overall']:.4f} ({correct:.0f}/{len(logs)}), "
                    f"mIoU {rating['mIoU']:.4f}; rejected {rejected}")
    return {"overall_accuracy": rating["Overall"], "correct": correct, "total": len(logs), "miou": rating["mIoU"],
            "rejected": rejected, "treebench_rating": rating,
            "trace_metrics": aggregate_trace_summaries(log["trace"] for log in logs),
            "trace_metrics_by_category": aggregate_trace_by_subset(logs, "category"),
            "compare_logs": logs,
            "meta_data": {m["idx"]: {k: v for k, v in m.items() if k != "image"} for m in meta_data},
            "results": results}
