"""FSC-147 test, counts 10-50 (703 questions), for the counting_1012 protocol (tool_server/counting_eval.py)."""
import json
import os
from pathlib import Path

from PIL import Image

from ...utils.log_utils import get_logger
from ...utils.task_utils import get_task_config_from_current_dir
from ....counting_eval import evaluate, with_format

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def load_data_function():
    root = Path(os.environ.get("ADAEVAL_FSC147_DATASET", task_config["dataset_path"]))
    test = json.loads((root / "Train_Test_Val_FSC_147.json").read_text())["test"]
    points = json.loads((root / "annotation_FSC147_384.json").read_text())
    classes = dict(line.rstrip("\n").split("\t") for line in (root / "ImageClasses_FSC147.txt").open() if line.strip())
    lo, hi = int(task_config["count_min"]), int(task_config["count_max"])
    meta = []
    for name in test:
        count = len(points[name]["points"])
        if not lo <= count <= hi:
            continue
        image = Image.open(root / "images_384_VarV2" / name).convert("RGB")
        question = task_config["question_template"].format(p=classes[name])
        meta.append({"idx": f"fsc147_{Path(name).stem}", "images": [image], "text": with_format(question),
                     "answer": count, "k": count, "category": classes[name], "split": "test"})
    if task_config.get("num_sample"):
        meta = meta[: task_config["num_sample"]]
    logger.info(f"fsc147: {len(meta)} questions (counts {lo}-{hi}) from {root}")
    return meta


def evaluate_function(results, meta_data):
    return evaluate(results, meta_data, logger)
