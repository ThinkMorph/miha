"""HR-Bench 4K (800 questions) as ThinkMorph-Pro scores it (tool_server/hrbench_eval.py)."""
import os

from ....hrbench_eval import evaluate, load
from ...utils.log_utils import get_logger
from ...utils.task_utils import get_task_config_from_current_dir

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def load_data_function():
    return load("4k", os.environ.get("ADAEVAL_HRBENCH_4K_DATASET"), task_config.get("num_sample"), logger)


def evaluate_function(results, meta_data):
    return evaluate(results, meta_data, logger)
