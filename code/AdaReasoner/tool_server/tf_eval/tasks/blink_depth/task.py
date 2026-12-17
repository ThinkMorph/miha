"""BLINK Relative_Depth val (124) for the aurora_depth_1013 protocol (tool_server/aurora_depth_eval.py)."""
import io
import os
from pathlib import Path

import pandas as pd
from PIL import Image

from ...utils.log_utils import get_logger
from ...utils.task_utils import get_task_config_from_current_dir
from ....aurora_depth_eval import evaluate, letter_of, with_format

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def load_data_function():
    root = Path(os.environ.get("ADAEVAL_BLINK_DEPTH_DATASET", task_config["dataset_path"]))
    df = pd.read_parquet(root / "Relative_Depth" / "val-00000-of-00001.parquet")
    meta = []
    for _, row in df.iterrows():
        image = Image.open(io.BytesIO(row["image_1"]["bytes"])).convert("RGB")
        meta.append({"idx": row["idx"], "images": [image], "text": with_format(row["prompt"]),
                     "answer": letter_of(row["answer"]), "k": 2, "category": "blink_val", "split": "val"})
    if task_config.get("num_sample"):
        meta = meta[: task_config["num_sample"]]
    logger.info(f"blink_depth: {len(meta)} questions from {root}")
    return meta


def evaluate_function(results, meta_data):
    return evaluate(results, meta_data, logger)
