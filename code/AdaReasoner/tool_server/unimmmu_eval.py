"""Uni-MMMU Jigsaw for the Jigsaw 10-06 checkpoints (task unimmmu_jigsaw; protocol jigsaw_1006 in
ThinkMorph/prompt_protocol.py) and Uni-MMMU Maze for the Frozen Lake 10-01 checkpoints (task unimmmu_maze; protocol
frozen_lake_1001).

ThinkMorph-Pro evaluates Uni-MMMU Jigsaw with its UniMMMUG2U dataset (VLMEvalKit_Thinkmorph at 8d8098b2), which mirrors
lmms-eval's uni_mmmu task: the 2x2 reference image with its bottom-right cell hidden, the two candidate patches, then
lmms-eval's JIGSAW_PROMPT; the "choice" (0 or 1) of the model's <FINAL_ANSWER_JSON> block is compared with the row's
label. The data are lmms-lab-eval/UniMMMU at REVISION, jigsaw/test-00000-of-00001.parquet: 150 rows, asked in Pro's
order (by id) with the images as stored (PNG; Pro re-saves them as PNG).

Differences from Pro:
1. JIGSAW_PROMPT's task description is kept, but its output block, which asks for a written analysis and a JSON answer,
   is replaced by the two candidates as choices (A) and (B) and the format sentence of the Jigsaw 10-06 corpus
   (route_prompts, section 7). Label 0 / 1 is answer A / B.
2. The final answer is scored strictly, as BLINK Jigsaw is: one letter, optionally as "(A)", "A." or "\\boxed{A}", or
   exactly one candidate's name.

The same dataset asks Uni-MMMU Maze as the maze image, then lmms-eval's MAZE_PROMPT, and reads the move list of the
model's last <ANSWER_JSON> block (else the last JSON list in the output). maze_exact is 1 when that list is the row's
steps, move for move; maze_frame_acc is the share of the steps matched at their own position. Only the gold path
scores; another path to the goal scores 0. The data are maze/test-00000-of-00001.parquet at REVISION: 150 rows of
1-8 moves, asked by id with the image as stored (PNG, fully opaque; Pro re-saves it as JPEG).

Differences from Pro:
1. MAZE_PROMPT's task description is kept, but its output block, which asks for a JSON list of move words, is replaced
   by a sentence naming the move letters U, D, L, R (written here; neither Pro nor the corpus has it) and the format
   sentence of the Frozen Lake 10-01 corpus (route_prompts, section 8); the steps are compared as those letters.
2. The moves are read by AdaEval-VSP's strict rule: the final response must hold exactly one closed
   <answer>...</answer> whose body is a comma-separated L/R/U/D sequence. Anything else scores 0 on both metrics.
"""

from __future__ import annotations

import json
import re

import pyarrow.parquet as pq

from .tf_eval.utils.route_prompts import UNIMMMU_JIGSAW_PROMPT, UNIMMMU_MAZE_PROMPT

REPO_ID = "lmms-lab-eval/UniMMMU"
REVISION = "1bf736efa13c161522b196f1390122b8ed73bb26"
JIGSAW_FILE = "jigsaw/test-00000-of-00001.parquet"
MAZE_FILE = "maze/test-00000-of-00001.parquet"
CHOICES = ("Candidate 0", "Candidate 1")
MOVE_LETTERS = {"up": "U", "down": "D", "left": "L", "right": "R"}
# AdaEval-VSP's strict rule (tf_eval/tasks/vsp/task.py), copied: that module loads the VSP dataset's dependencies.
ANSWER_SPAN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
STRICT_MOVES = re.compile(r"[LRUD](?:\s*,\s*[LRUD])*")


def load_jigsaw(path=None, num_sample=None, logger=None):
    """The jigsaw rows by id: the reference image and the two candidates, as stored, then the question."""
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO_ID, JIGSAW_FILE, repo_type="dataset", revision=REVISION)
    rows = sorted(pq.read_table(path).to_pylist(), key=lambda row: row["id"])
    meta = [{"idx": f"unimmmu_jigsaw_{row['id']}",
             "images": [row[k]["bytes"] for k in ("ref_image", "cand0_image", "cand1_image")],
             "text": UNIMMMU_JIGSAW_PROMPT, "answer": "AB"[int(row["label"])], "category": "jigsaw", "split": "test"}
            for row in rows]
    if num_sample:
        meta = meta[:num_sample]
    if logger:
        logger.info(f"unimmmu_jigsaw: {len(meta)} questions from {path}")
    return meta


def _norm(text):
    return re.sub(r"\s+", " ", text).strip().rstrip(".").lower()


def extract_letter_strict(pred):
    """jigsaw_blink's strict rule: one letter, '(A)', '\\boxed{A}', 'A.' or exactly one candidate's name; else None."""
    if pred is None:
        return None
    text = str(pred).strip()
    m = re.fullmatch(r"\\boxed\{\s*(.*?)\s*\}", text)
    if m:
        text = m.group(1).strip()
    m = re.fullmatch(r"\(?\s*([A-Da-d])\s*\)?\.?", text)
    if m:
        return m.group(1).upper()
    hits = [i for i, choice in enumerate(CHOICES) if _norm(choice) == _norm(text)]
    return chr(65 + hits[0]) if len(hits) == 1 else None


def evaluate(results, meta_data, logger=None):
    results_dict = {res["idx"]: res for res in results}
    logs, correct = [], 0
    for meta in meta_data:
        res = results_dict.get(meta["idx"])
        prediction = res["results"].get("final_answer") if res else None
        letter = extract_letter_strict(prediction)
        score = float(letter is not None and letter == meta["answer"])
        correct += score
        logs.append({"idx": meta["idx"], "category": meta["category"], "gold": meta["answer"], "pred": prediction,
                     "strict_extracted": letter, "score": score, "strict_score": score})
    total = len(meta_data)
    accuracy = correct / total if total else 0.0
    if logger:
        logger.info(f"Uni-MMMU Jigsaw strict accuracy {accuracy:.4f} ({correct:.0f}/{total})")
    return {"accuracy": accuracy, "overall_accuracy": accuracy, "strict_overall_accuracy": accuracy,
            "strict_total_correct": correct, "total_correct": correct, "total_samples": total, "compare_logs": logs,
            "meta_data": {m["idx"]: {k: v for k, v in m.items() if k != "images"} for m in meta_data},
            "results": results}


def load_maze(path=None, num_sample=None, logger=None):
    """The maze rows by id: the maze image as stored, then the question; the steps as letters, e.g. "R,D,D"."""
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO_ID, MAZE_FILE, repo_type="dataset", revision=REVISION)
    meta = []
    for row in sorted(pq.read_table(path).to_pylist(), key=lambda row: row["id"]):
        moves = [MOVE_LETTERS[str(step).lower()] for step in json.loads(row["steps"])]
        if len(moves) != row["n_steps"]:
            raise ValueError(f"Uni-MMMU maze {row['id']}: {len(moves)} steps, n_steps {row['n_steps']}")
        meta.append({"idx": f"unimmmu_maze_{row['id']}", "images": [row["initial_image"]["bytes"]],
                     "text": UNIMMMU_MAZE_PROMPT, "answer": ",".join(moves), "category": "maze",
                     "level": row["n_steps"], "split": "test"})
    if num_sample:
        meta = meta[:num_sample]
    if logger:
        logger.info(f"unimmmu_maze: {len(meta)} questions from {path}")
    return meta


def strict_moves(result):
    """(moves, None) from the one closed <answer> of the final response, or (None, reason)."""
    responses = (result or {}).get("model_response") or []
    final = responses[-1] if responses else ""
    if not isinstance(final, str) or not final:
        return None, "No final response"
    bodies = ANSWER_SPAN.findall(final)
    if len(bodies) != 1 or final.count("<answer>") != 1 or final.count("</answer>") != 1:
        return None, "Final response needs exactly one closed <answer>...</answer>"
    if not STRICT_MOVES.fullmatch(bodies[0].strip()):
        return None, "Answer is not a comma-separated L/R/U/D sequence"
    return [ch for ch in bodies[0] if ch in "LRUD"], None


def evaluate_maze(results, meta_data, logger=None):
    results_dict = {res["idx"]: res for res in results}
    logs, levels = [], {}
    for meta in meta_data:
        res = results_dict.get(meta["idx"])
        moves, message = strict_moves(res["results"] if res else None)
        gold = meta["answer"].split(",")
        score = float(moves == gold)
        frame_acc = sum(move == step for move, step in zip(moves or [], gold)) / len(gold)
        level = levels.setdefault(meta["level"], {"correct": 0.0, "frame_acc": 0.0, "total": 0})
        level["correct"] += score
        level["frame_acc"] += frame_acc
        level["total"] += 1
        logs.append({"idx": meta["idx"], "category": meta["category"], "level": meta["level"], "gold": meta["answer"],
                     "pred": res["results"].get("final_answer") if res else None,
                     "strict_extracted": ",".join(moves) if moves else None, "score": score, "strict_score": score,
                     "frame_acc": frame_acc, "strict_message": message or ("Correct" if score else "Wrong moves")})
    total = len(meta_data)
    correct = sum(log["score"] for log in logs)
    accuracy = correct / total if total else 0.0
    frame_acc = sum(log["frame_acc"] for log in logs) / total if total else 0.0
    level_summary = {n: {"exact": level["correct"] / level["total"], "frame_acc": level["frame_acc"] / level["total"],
                         "total": level["total"]} for n, level in sorted(levels.items())}
    if logger:
        logger.info(f"Uni-MMMU Maze strict exact {accuracy:.4f} ({correct:.0f}/{total}), "
                    f"frame accuracy {frame_acc:.4f}")
    return {"accuracy": accuracy, "overall_accuracy": accuracy, "strict_overall_accuracy": accuracy,
            "maze_exact": accuracy, "maze_frame_acc": frame_acc, "strict_total_correct": correct,
            "total_correct": correct, "total_samples": total, "level_summary": level_summary, "compare_logs": logs,
            "meta_data": {m["idx"]: {k: v for k, v in m.items() if k != "images"} for m in meta_data},
            "results": results}
