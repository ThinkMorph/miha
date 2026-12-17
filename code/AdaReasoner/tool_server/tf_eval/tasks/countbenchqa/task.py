"""CountBenchQA test (491 questions) for the counting_1012 protocol (tool_server/counting_eval.py)."""
import io
import os

import pyarrow.parquet as pq
from PIL import Image

from ...utils.log_utils import get_logger
from ...utils.task_utils import get_task_config_from_current_dir
from ....counting_eval import evaluate, with_format

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def load_data_function():
    path = os.environ.get("ADAEVAL_COUNTBENCHQA_DATASET", task_config["dataset_path"])
    meta = []
    for i, row in enumerate(pq.read_table(path, columns=["image", "question", "number"]).to_pylist()):
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        meta.append({"idx": f"countbenchqa_{i:03d}", "images": [image], "text": with_format(row["question"]),
                     "answer": int(row["number"]), "k": int(row["number"]), "category": "countbenchqa",
                     "split": "test"})
    if task_config.get("num_sample"):
        meta = meta[: task_config["num_sample"]]
    logger.info(f"countbenchqa: {len(meta)} questions from {path}")
    return meta


def evaluate_function(results, meta_data):
    return evaluate(results, meta_data, logger)
