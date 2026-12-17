"""CV-Bench 3D Depth (600) for the aurora_depth_1013 protocol (tool_server/aurora_depth_eval.py).

ThinkMorph-Pro evaluates CV-Bench-3D with VLMEvalKit's CVBench (VLMEvalKit_Thinkmorph at 8d8098b2): the image, then the
row's prompt (the question and its two choices) verbatim, the letter read by exact matching or a judge model. Here, as
for the other depth tasks, the prompt is followed by the corpus format sentence and the final answer is scored
strictly. Only the 600 Depth rows are asked (CV-Bench-3D also has 600 Distance rows), from the Hugging Face parquet at
REVISION rather than OpenCompass's TSV (the two are not compared), and the model sees the JPEG bytes as stored, where
VLMEvalKit re-saves every image first.
"""
import os

import pyarrow.parquet as pq

from ....aurora_depth_eval import evaluate, letter_of, with_format
from ...utils.log_utils import get_logger
from ...utils.task_utils import get_task_config_from_current_dir

REPO_ID = "nyu-visionx/CV-Bench"
REVISION = "bc284db50d036958861cb60cdd7b77612052ce0d"

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def load_data_function():
    path = os.environ.get("ADAEVAL_CVBENCH_DATASET")
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO_ID, "test_3d.parquet", repo_type="dataset", revision=REVISION)
    columns = ["idx", "task", "image", "prompt", "answer", "source_dataset"]
    rows = pq.read_table(path, columns=columns, filters=[("task", "==", "Depth")]).to_pylist()
    meta = [{"idx": f"cvbench_depth_{row['idx']}", "images": [row["image"]["bytes"]],
             "text": with_format(row["prompt"]), "answer": letter_of(row["answer"]), "k": 2,
             "category": row["source_dataset"], "split": "test"}
            for row in sorted(rows, key=lambda row: row["idx"])]
    if task_config.get("num_sample"):
        meta = meta[: task_config["num_sample"]]
    logger.info(f"cvbench_depth: {len(meta)} questions from {path}")
    return meta


def evaluate_function(results, meta_data):
    return evaluate(results, meta_data, logger)
