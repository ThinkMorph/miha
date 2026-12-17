"""TreeBench (405 questions) as ThinkMorph-Pro scores it (tool_server/treebench_eval.py)."""
import os

from ....treebench_eval import evaluate, load
from ...utils.log_utils import get_logger
from ...utils.task_utils import get_task_config_from_current_dir

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)


def load_data_function():
    return load(os.environ.get("ADAEVAL_TREEBENCH_DATASET"), task_config.get("num_sample"), logger)


def evaluate_function(results, meta_data):
    return evaluate(results, meta_data, logger)
