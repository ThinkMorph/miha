# task.py
from ...utils.task_utils import *
from ...utils.utils import *
from ...utils.log_utils import get_logger
from datasets import load_dataset
import json
import os
import re
import sys
import random
import numpy as np
from PIL import Image
import io
import base64
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def classify_inference_route(result):
    """Classify the route without changing task-level correctness semantics."""
    payload = result.get("results", result)
    used_generation = bool(payload.get("generated_image_keys"))
    used_tool = any(tool_cfg for tool_cfg in payload.get("tool_cfg", []))
    if used_generation and used_tool:
        return "image_generation_and_tool"
    if used_generation:
        return "image_generation"
    if used_tool:
        return "tool"
    return "direct"


# AdaEval states the answer format as a \boxed{} sentence. The Frozen Lake
# 10-01 corpus trained on these same questions with that sentence swapped for a
# format-only one and the surrounding newlines stripped
# (data_generation/frozen_lake/common.py). "neutral" reproduces that
# text byte for byte; "original" keeps AdaEval's text for checkpoints trained
# on it. The raw question is kept in original_text either way.
QUESTION_FORMATS = ("original", "neutral")
BOXED_TO_NEUTRAL = {
    "navigation": (
        "Your final answer should be formatted as \\boxed{L,R,U,D}.",
        "Answer with the move sequence, for example L,R,U,D.",
    ),
    "verify": (
        "Your final answer should be formatted as \\boxed{Yes} or \\boxed{No}.",
        "Answer with Yes or No.",
    ),
}


def question_format():
    value = os.environ.get(
        "ADAEVAL_VSP_QUESTION_FORMAT", task_config.get("question_format", "original")
    )
    if value not in QUESTION_FORMATS:
        raise ValueError(
            f"ADAEVAL_VSP_QUESTION_FORMAT must be one of {QUESTION_FORMATS}, got {value!r}"
        )
    return value


def neutral_question(text, task_type):
    boxed, neutral = BOXED_TO_NEUTRAL[task_type]
    if text.count(boxed) != 1:
        # A reworded upstream question must not silently keep its \boxed{} line.
        raise ValueError(
            f"{task_type} question does not contain the expected answer "
            f"instruction exactly once: {text[-160:]!r}"
        )
    return text.strip().replace(boxed, neutral)


def load_data_function():
    """Load VSP from Hugging Face or a local directory of Parquet splits."""
    dataset_path = os.environ.get(
        "ADAEVAL_VSP_DATASET",
        task_config.get("dataset_path", "hitsmy/AdaEval-VSP"),
    )
    split_override = os.environ.get("ADAEVAL_VSP_SPLITS")
    tasks = (
        [split.strip() for split in split_override.split(",") if split.strip()]
        if split_override
        else task_config.get("tasks", ["verify_test", "navigation_test"])
    )
    num_samples = task_config.get("num_sample")
    text_format = question_format()
    
    logger.info(f"Loading VSP dataset from: {dataset_path} (question format: {text_format})")
    
    meta_data = []
    load_errors = []
    
    for task_split in tasks:
        try:
            logger.info(f"Loading split: {task_split}")
            local_root = Path(dataset_path)
            if local_root.is_dir():
                filename = f"{task_split}-00000-of-00001.parquet"
                candidates = [local_root / "data" / filename, local_root / filename]
                parquet_path = next(
                    (candidate for candidate in candidates if candidate.is_file()),
                    None,
                )
                if parquet_path is None:
                    raise FileNotFoundError(
                        "Local VSP split does not exist; checked: "
                        + ", ".join(str(candidate) for candidate in candidates)
                    )
                dataset = load_dataset(
                    "parquet",
                    data_files={task_split: str(parquet_path)},
                    split=task_split,
                )
            else:
                dataset = load_dataset(dataset_path, split=task_split)
            
            # 限制样本数量
            if num_samples and len(dataset) > num_samples:
                # 每个任务类型取相同数量
                max_per_task = num_samples // len(tasks)
                dataset = dataset.select(range(min(len(dataset), max_per_task)))
            
            # 转换为meta_data格式
            for item in dataset:
                # 将HF数据集格式转换为原始meta_data格式
                meta_item = {
                    "idx": item["idx"],
                    "original_id": item["original_id"],
                    "image": item["image"],  # PIL Image对象
                    "text": (
                        neutral_question(item["text"], item["task_type"])
                        if text_format == "neutral"
                        else item["text"]
                    ),
                    "original_text": item["text"],
                    "answer": item["answer"],
                    "task_type": item["task_type"],
                    "split": item["split"],
                    "size": item["size"],
                    "level": item["level"],
                }
                
                # 解析gym_map
                if item["gym_map"]:
                    meta_item["map_text_list"] = json.loads(item["gym_map"])
                else:
                    meta_item["map_text_list"] = []
                
                # 添加任务特定字段
                if item["task_type"] == "verify":
                    meta_item["path_length"] = item["path_length"]
                    meta_item["path"] = item["path"]
                elif item["task_type"] == "navigation":
                    if item["start_coords"]:
                        meta_item["start_coords"] = json.loads(item["start_coords"])
                    if item["goal_coords"]:
                        meta_item["goal_coords"] = json.loads(item["goal_coords"])
                    if item["obstacle_coords"]:
                        meta_item["obstacle_coords"] = json.loads(item["obstacle_coords"])
                    meta_item["astar_path"] = item["astar_path"]
                
                meta_data.append(meta_item)
            
            logger.info(f"Loaded {len(dataset)} samples from {task_split}")
            
        except Exception as e:
            logger.error(f"Error loading split {task_split}: {e}")
            import traceback
            traceback.print_exc()
            load_errors.append((task_split, str(e)))
            continue

    if load_errors:
        details = "; ".join(
            f"{split}: {message}" for split, message in load_errors
        )
        raise RuntimeError(f"Failed to load requested VSP split(s): {details}")

    ids = [item["idx"] for item in meta_data]
    if len(ids) != len(set(ids)):
        raise ValueError("VSP dataset contains duplicate idx values")
    
    # 数据集统计信息
    logger.info(f"Total data loaded: {len(meta_data)}")
    
    task_counts = {}
    for item in meta_data:
        task_type = item.get("task_type", "unknown")
        task_counts[task_type] = task_counts.get(task_type, 0) + 1
    
    for task_type, count in task_counts.items():
        logger.info(f"Task type: {task_type}, count: {count}")
    
    return meta_data


# Strict scoring (the only score reported, like V*): the final response must
# carry exactly one closed <answer>...</answer>, and its whole body must parse —
# a comma-separated L/R/U/D sequence for navigation, Yes or No for verify. The
# official AdaEval score above it stays as it was for comparison.
ANSWER_SPAN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
STRICT_MOVES = re.compile(r"[LRUD](?:\s*,\s*[LRUD])*")
GOLD_VERIFY = {"y": "yes", "n": "no", "yes": "yes", "no": "no"}
MOVES = {"L": (0, -1), "R": (0, 1), "U": (-1, 0), "D": (1, 0)}


def strict_answer_body(result):
    """Return (body, None) for the final <answer> body, or (None, reason)."""
    responses = (result or {}).get("model_response") or []
    final = responses[-1] if responses else ""
    if not isinstance(final, str) or not final:
        return None, "No final response"
    bodies = ANSWER_SPAN.findall(final)
    if len(bodies) != 1 or final.count("<answer>") != 1 or final.count("</answer>") != 1:
        return None, "Final response needs exactly one closed <answer>...</answer>"
    return bodies[0].strip(), None


def simulate_frozen_lake(actions, rows):
    """AdaEval's rule: gymnasium FrozenLake-v1 with is_slippery=False.

    Reimplemented step for step (gymnasium is not installed in the evaluation
    environment): a move off the map leaves the player in place, and the
    episode ends on entering G (reward 1) or H (reward 0).
    """
    try:
        row, col = next(
            (r, c) for r, line in enumerate(rows) for c, ch in enumerate(line) if ch == "S"
        )
        for step, action in enumerate(actions, 1):
            row = min(max(row + MOVES[action][0], 0), len(rows) - 1)
            col = min(max(col + MOVES[action][1], 0), len(rows[row]) - 1)
            if rows[row][col] == "G":
                return 1, f"Path leads to goal (length: {len(actions)})"
            if rows[row][col] == "H":
                return 0, f"Path leads to hole (at step {step})"
        return 0, f"Path does not reach goal (completed {len(actions)} actions)"
    except Exception as e:
        logger.error(f"Error validating path: {str(e)}")
        return 0, f"Error validating path: {str(e)}"


def thinkmorph_rule(actions, rows):
    """VLMEvalKit_Thinkmorph's validate_path: leaving the map or entering a hole
    fails, and the last move must end on the goal."""
    start = next((r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "S")
    goal = next((r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "G")
    r, c = start
    for action in actions:
        r, c = r + MOVES[action][0], c + MOVES[action][1]
        if not (0 <= r < len(rows) and 0 <= c < len(rows[r])) or rows[r][c] == "H":
            return 0
    return int((r, c) == goal)


def evaluate_strict(result, meta):
    """Return (score, message, parsed moves or None) under the strict rule."""
    body, reason = strict_answer_body(result)
    if body is None:
        return 0, reason, None
    if meta["task_type"] == "verify":
        answer = body.lower()
        if answer not in ("yes", "no"):
            return 0, "Answer is not Yes or No", None
        gold = GOLD_VERIFY[meta["answer"].lower().strip()]
        if answer == gold:
            return 1, "Correct", None
        return 0, f"Incorrect. Expected: {gold}, Got: {answer}", None
    if meta["task_type"] == "navigation":
        if not STRICT_MOVES.fullmatch(body):
            return 0, "Answer is not a comma-separated L/R/U/D sequence", None
        moves = [ch for ch in body if ch in MOVES]
        if not meta.get("map_text_list"):
            return 0, "No map information available", moves
        score, message = simulate_frozen_lake(moves, meta["map_text_list"])
        return score, message, moves
    return 0, "Unknown task type", None


def _new_bucket(**fields):
    return {"correct": 0, "strict_correct": 0, "total": 0, **fields}


def _add(bucket, score, strict):
    bucket["correct"] += score
    bucket["strict_correct"] += strict
    bucket["total"] += 1


def _finish(bucket):
    total = bucket["total"]
    bucket["accuracy"] = bucket["correct"] / total if total else 0
    bucket["strict_accuracy"] = bucket["strict_correct"] / total if total else 0
    return bucket


def evaluate_function(results, meta_data):
    """Score every question under the official and the strict rule."""
    results_dict = {res["idx"]: res for res in results}
    meta_dict = {meta["idx"]: meta for meta in meta_data}

    task_results = {}
    level_results = {}
    route_results = {}
    overall = _new_bucket()
    # Navigation only: strict parsing plus ThinkMorph's movement rule, for
    # comparison with the numbers ThinkMorph reports on the same 600 maps.
    thinkmorph = {"overall": {"correct": 0, "total": 0}, "levels": {}}
    compare_logs = []

    for idx, meta in meta_dict.items():
        task_type = meta["task_type"]
        level = meta.get("level", "unknown")
        task_level_key = f"{task_type}_level{level}"
        task_results.setdefault(task_type, _new_bucket())
        level_results.setdefault(task_level_key, _new_bucket(task_type=task_type, level=level))

        result = results_dict[idx]["results"] if idx in results_dict else None
        if result is not None:
            prediction = result["final_answer"]
            route = classify_inference_route(results_dict[idx])
        else:
            prediction = None
            route = "missing"
        meta["prediction"] = prediction

        if task_type == "verify":
            score, message = evaluate_path_validation(prediction, meta)
        elif task_type == "navigation":
            score, message = evaluate_planning(prediction, meta)
        else:
            score, message = 0, "Unknown task type"
        strict_score, strict_message, moves = evaluate_strict(result, meta)
        # Strict never credits what the official scorer rejects.
        strict_score = int(score and strict_score)

        _add(task_results[task_type], score, strict_score)
        _add(level_results[task_level_key], score, strict_score)
        _add(overall, score, strict_score)
        _add(route_results.setdefault(route, _new_bucket()), score, strict_score)

        log = {
            "idx": idx,
            "task_type": task_type,
            "level": level,
            "gold": meta["answer"],
            "pred": prediction,
            "route": route,
            "score": score,
            "message": message,
            "strict": strict_score,
            "strict_message": strict_message,
        }
        if task_type == "navigation":
            tm = thinkmorph_rule(moves, meta["map_text_list"]) if moves else 0
            log["thinkmorph_rule"] = tm
            for bucket in (thinkmorph["overall"], thinkmorph["levels"].setdefault(str(level), {"correct": 0, "total": 0})):
                bucket["correct"] += tm
                bucket["total"] += 1
        compare_logs.append(log)

    for bucket in (*task_results.values(), *level_results.values(), *route_results.values(), overall):
        _finish(bucket)
    for bucket in (thinkmorph["overall"], *thinkmorph["levels"].values()):
        bucket["accuracy"] = bucket["correct"] / bucket["total"] if bucket["total"] else 0

    level_results_list = sorted(level_results.values(), key=lambda x: (x["task_type"], x["level"]))
    level_summary = {}
    strict_level_summary = {}
    for item in level_results_list:
        level_summary.setdefault(item["task_type"], {})[item["level"]] = item["accuracy"]
        strict_level_summary.setdefault(item["task_type"], {})[item["level"]] = item["strict_accuracy"]

    result = {
        "overall_accuracy": overall["accuracy"],
        "strict_overall_accuracy": overall["strict_accuracy"],
        "task_results": task_results,
        "level_results": level_results_list,
        "level_summary": level_summary,
        "strict_level_summary": strict_level_summary,
        "route_results": route_results,
        "navigation_thinkmorph_rule": thinkmorph,
        "compare_logs": compare_logs,
        "results": results,
    }

    logger.info(
        f"Overall accuracy: strict {overall['strict_accuracy']:.4f} "
        f"({overall['strict_correct']}/{overall['total']}), "
        f"official {overall['accuracy']:.4f} ({overall['correct']}/{overall['total']})"
    )
    for task_type, stats in task_results.items():
        logger.info(
            f"Task type {task_type}: strict {stats['strict_accuracy']:.4f} "
            f"({stats['strict_correct']}/{stats['total']}), official {stats['accuracy']:.4f}"
        )
    if thinkmorph["overall"]["total"]:
        tm = thinkmorph["overall"]
        logger.info(f"Navigation under ThinkMorph's rule: {tm['accuracy']:.4f} ({tm['correct']}/{tm['total']})")
    for route, stats in sorted(route_results.items()):
        logger.info(
            f"Route {route}: strict {stats['strict_accuracy']:.4f} "
            f"({stats['strict_correct']}/{stats['total']}), official {stats['accuracy']:.4f}"
        )
    logger.info("Level breakdown (strict):")
    for item in level_results_list:
        logger.info(
            f"  {item['task_type']} level {item['level']}: {item['strict_accuracy']:.4f} "
            f"({item['strict_correct']}/{item['total']})"
        )
    return result


def evaluate_path_validation(prediction, meta):
    """评估路径验证任务"""
    if prediction is None:
        return 0, "No prediction"
    
    # 预处理预测结果
    prediction = prediction.lower().strip()
    
    # 提取Yes/No答案
    # 尝试多种格式
    pred_answer = None
    
    # 格式1: \boxed{Yes} 或 \boxed{No}
    boxed_match = re.search(r"\\boxed\{(yes|no)\}", prediction, re.IGNORECASE)
    if boxed_match:
        pred_answer = boxed_match.group(1).lower()
    # 格式2: <output>Yes</output> 或 <output>No</output>
    elif "<output>" in prediction:
        output_match = re.search(r"<output>\s*(yes|no)", prediction, re.IGNORECASE)
        if output_match:
            pred_answer = output_match.group(1).lower()
    # 格式3: 直接是Yes或No
    elif prediction.strip() in ["yes", "no"]:
        pred_answer = prediction.strip()
    # 格式4: 包含yes或no关键词
    elif "yes" in prediction and "no" not in prediction:
        pred_answer = "yes"
    elif "no" in prediction and "yes" not in prediction:
        pred_answer = "no"
    
    if pred_answer is None:
        return 0, "Invalid prediction format"
    
    # 获取正确答案
    gold_answer = meta["answer"].lower().strip()
    if gold_answer == "y":
        gold_answer = "yes"
    elif gold_answer == "n":
        gold_answer = "no"
    
    # 比较答案
    if pred_answer == gold_answer:
        return 1, "Correct"
    else:
        return 0, f"Incorrect. Expected: {gold_answer}, Got: {pred_answer}"


def evaluate_planning(prediction, meta):
    """评估路径规划任务，使用gym环境验证路径"""
    if prediction is None:
        return 0, "No prediction"
    
    # 预处理预测结果，提取动作序列
    prediction_clean = prediction.strip()
    
    # 尝试提取\boxed{}中的内容
    boxed_match = re.search(r"\\boxed\{([^}]+)\}", prediction_clean, re.IGNORECASE)
    if boxed_match:
        action_sequence = boxed_match.group(1)
    else:
        # 尝试提取最后一行包含L,R,U,D的内容
        lines = prediction_clean.split('\n')
        action_sequence = None
        for line in reversed(lines):
            if any(action in line.upper() for action in ['L', 'R', 'U', 'D']):
                action_sequence = line
                break
        
        if action_sequence is None:
            action_sequence = prediction_clean
    
    # 将动作序列转换为列表
    actions = []
    action_sequence = action_sequence.upper().replace(" ", "")
    
    # 处理逗号分隔的格式
    if ',' in action_sequence:
        for action in action_sequence.split(','):
            action = action.strip()
            if action in ['L', 'R', 'U', 'D']:
                actions.append(action)
    else:
        # 处理连续字符格式
        for char in action_sequence:
            if char in ['L', 'R', 'U', 'D']:
                actions.append(char)
    
    if not actions:
        return 0, "No valid actions found"
    
    # 获取地图
    if "map_text_list" not in meta or not meta["map_text_list"]:
        return 0, "No map information available"
    
    return simulate_frozen_lake(actions, meta["map_text_list"])


# 保留一些辅助函数供可能的扩展使用
def convert_markdown_table_to_map(table_str):
    """将Markdown格式的表格转换为FrozenLake风格的地图表示"""
    rows = [row.strip() for row in table_str.strip().split('\n') if '|' in row]
    
    if len(rows) >= 2 and all('-' in cell for cell in rows[1].split('|')):
        rows = [rows[0]] + rows[2:]
    
    map_rows = []
    for row in rows:
        cells = [cell.strip() for cell in row.split('|')]
        cells = [cell for cell in cells if cell and not cell.startswith('Row')]
        map_rows.append(cells)
    
    frozen_lake_map = []
    for row in map_rows:
        map_row = ""
        for cell in row:
            if cell == '@':
                map_row += 'S'
            elif cell == '#':
                map_row += 'H'
            elif cell == '*':
                map_row += 'G'
            elif cell == '_':
                map_row += 'F'
            else:
                continue
        if map_row:
            frozen_lake_map.append(map_row)
    
    return frozen_lake_map
