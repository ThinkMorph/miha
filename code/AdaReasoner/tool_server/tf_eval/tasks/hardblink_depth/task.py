"""HardBLINK 3/4/5 points (3 x 124) for the aurora_depth_1013 protocol (tool_server/aurora_depth_eval.py).
The three parts share their BLINK base images; report them per part (strict_by_subset) as well as pooled."""
import json
import os
from pathlib import Path

from PIL import Image

from ...utils.log_utils import get_logger
from ...utils.task_utils import get_task_config_from_current_dir
from ....aurora_depth_eval import evaluate, letter_of, with_format

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def load_data_function():
    root = Path(os.environ.get("ADAEVAL_HARDBLINK_DATASET", task_config["dataset_path"]))
    meta = []
    for k in (3, 4, 5):
        name = f"blink_{k}pointscenter"
        answers = {a["question_id"]: a["text"] for a in map(json.loads, open(root / "answers" / f"{name}_answers.jsonl"))}
        for q in map(json.loads, open(root / "questions" / f"{name}_questions.jsonl")):
            image = Image.open(root / "images" / f"blink{k}pointscenter" / q["image"]).convert("RGB")
            meta.append({"idx": f"hardblink{k}_{q['question_id']}", "images": [image], "text": with_format(q["text"]),
                         "answer": letter_of(answers[q["question_id"]]), "k": k, "category": f"hardblink{k}",
                         "split": "test"})
    if task_config.get("num_sample"):
        meta = meta[: task_config["num_sample"]]
    logger.info(f"hardblink_depth: {len(meta)} questions from {root}")
    return meta


def evaluate_function(results, meta_data):
    return evaluate(results, meta_data, logger)
