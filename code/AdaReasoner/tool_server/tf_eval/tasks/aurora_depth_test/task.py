"""AURORA Depth500 held-out test (50 questions) for the aurora_depth_1013 protocol (tool_server/aurora_depth_eval.py)."""
import json
import os
from pathlib import Path

from PIL import Image

from ...utils.log_utils import get_logger
from ...utils.task_utils import get_task_config_from_current_dir
from ....aurora_depth_eval import evaluate, with_format

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def load_data_function():
    path = os.environ.get("ADAEVAL_AURORA_DEPTH_TEST", task_config["dataset_path"])
    root = Path(task_config["image_root"])
    meta = []
    for line in open(path):
        q = json.loads(line)
        meta.append({"idx": f"aurora_test_{q['id']}", "images": [Image.open(root / q["input_png"]).convert("RGB")],
                     "text": with_format(q["question"]), "answer": q["answer"], "k": q["k"],
                     "category": "aurora_test", "split": "test"})
    if task_config.get("num_sample"):
        meta = meta[: task_config["num_sample"]]
    logger.info(f"aurora_depth_test: {len(meta)} questions from {path}")
    return meta


def evaluate_function(results, meta_data):
    return evaluate(results, meta_data, logger)
