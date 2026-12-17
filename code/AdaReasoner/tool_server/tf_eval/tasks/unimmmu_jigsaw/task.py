"""Uni-MMMU Jigsaw (150 questions) for the jigsaw_1006 protocol (tool_server/unimmmu_eval.py)."""
import os

from ....unimmmu_eval import evaluate, load_jigsaw
from ...utils.log_utils import get_logger
from ...utils.task_utils import get_task_config_from_current_dir

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def load_data_function():
    return load_jigsaw(os.environ.get("ADAEVAL_UNIMMMU_JIGSAW_DATASET"), task_config.get("num_sample"), logger)


def evaluate_function(results, meta_data):
    return evaluate(results, meta_data, logger)
