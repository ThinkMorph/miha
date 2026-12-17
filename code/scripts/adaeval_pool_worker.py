#!/usr/bin/env python3
"""Resident AdaEval worker: load a checkpoint once, then evaluate many units.

Started on one GPU by run_adaeval_vstar_pool.py. A unit is one shard config in
the format run_adaeval_visual_search_sharded.py writes (shard_<j>/config.json of
one sampled run). The units of one worker share what is expensive to build -
the BAGEL model, the tool inferencer and the decoded task data - and differ in
their questions, output paths and base sampling seed. Every question draws its
random streams from (question, round, retry, base seed), so a unit produces the
same trajectories here as in a fresh process. A unit config may carry
"pool_sample_ids", the questions of that unit (early-stopping runs of the pool).

Protocol, newline-delimited JSON. Commands on stdin: {"unit": "<config path>"}
or {"exit": true}. Replies on --reply-fd: {"event": "ready"} once the model is
loaded, then {"event": "done", "unit": ..., "seconds": ...} per unit. Any
error ends the worker with a non-zero status; the supervisor re-queues the
unit, whose checkpoint rows let it resume where it stopped.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADA_ROOT = REPO_ROOT / "AdaReasoner"
THINKMORPH_ROOT = REPO_ROOT / "ThinkMorph"
for code_root in (REPO_ROOT, ADA_ROOT, ADA_ROOT / "tool_server", THINKMORPH_ROOT):
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))

# Model arguments a unit may change without reloading. The seeds are read on
# every generation call; the offload folder only matters while loading.
PER_UNIT_MODEL_ARGS = ("text_sampling_seed", "image_seed_base", "offload_folder")
# Script arguments the inferencer was built with.
FIXED_SCRIPT_ARGS = ("controller_addr", "if_use_tool", "if_randomize_tool")


def model_identity(config: dict) -> dict:
    """Everything about the model a unit needs, except its per-unit seeds."""
    identity = {key: value for key, value in config["model_args"].items() if key != "model_args"}
    identity["model_args"] = {
        key: value
        for key, value in config["model_args"]["model_args"].items()
        if key not in PER_UNIT_MODEL_ARGS
    }
    identity["script_args"] = {key: config["script_args"].get(key) for key in FIXED_SCRIPT_ARGS}
    return identity


def cache_task_data() -> None:
    """Decode each task's dataset once per process instead of once per unit.

    Building a dataset calls the task's load_data_function, which for V* decodes
    all 191 full-size images; the datasets only read the returned rows (they
    deep-copy their own shard), so one decoded list can serve every unit.
    """
    import tool_server.tf_eval.evaluator as evaluator_module
    import tool_server.tf_eval.tasks as tasks_module

    if getattr(tasks_module.get_task_functions, "caches_task_data", False):
        return
    uncached = tasks_module.get_task_functions
    loaded = {}

    def get_task_functions(task_name):
        functions = dict(uncached(task_name))
        load = functions["load_data_function"]

        def load_data_function():
            if task_name not in loaded:
                loaded[task_name] = load()
            return list(loaded[task_name])

        functions["load_data_function"] = load_data_function
        return functions

    get_task_functions.caches_task_data = True
    tasks_module.get_task_functions = get_task_functions
    evaluator_module.get_task_functions = get_task_functions


def build_arguments(config: dict):
    from tool_server.tf_eval.utils.arguments import (
        ModelArguments,
        ScriptArguments,
        TaskArguments,
        parse_str_into_list,
    )

    model_args = ModelArguments(**config["model_args"])
    task_args = TaskArguments(**config["task_args"])
    script_args = ScriptArguments(**config["script_args"])
    task_args.task_name = parse_str_into_list(task_args.task_name)
    return model_args, task_args, script_args


class ResidentEvaluator:
    """A TFEvaluator whose model stays loaded while its units change."""

    def __init__(self, config: dict, evaluator_class=None):
        if evaluator_class is None:
            from tool_server.tf_eval.evaluator import TFEvaluator as evaluator_class
        self.identity = model_identity(config)
        self.evaluator = evaluator_class(*build_arguments(config))
        self.model = self.evaluator.model
        for name in ("text_sampling_seed", "image_seed_base"):
            if not hasattr(self.model, name):
                raise TypeError(f"{type(self.model).__name__} has no {name}; it cannot change seeds per unit")

    def run_unit(self, config: dict) -> None:
        if model_identity(config) != self.identity:
            raise ValueError("unit was configured for a different model, decoding or tool service")
        unit_model_args = config["model_args"]["model_args"]
        seed = unit_model_args.get("text_sampling_seed")
        if getattr(self.model, "text_do_sample", None) and seed is None:
            raise ValueError("sampled decoding needs a text_sampling_seed in every unit")
        _, task_args, script_args = build_arguments(config)
        # A unit of an early-stopping run names its own questions (the dataset
        # reads TF_EVAL_SAMPLE_IDS when it is built, once per unit).
        if config.get("pool_sample_ids"):
            os.environ["TF_EVAL_SAMPLE_IDS"] = ",".join(config["pool_sample_ids"])
        self.model.text_sampling_seed = None if seed is None else int(seed)
        self.model.image_seed_base = int(unit_model_args["image_seed_base"])
        Path(script_args.output_path).parent.mkdir(parents=True, exist_ok=True)
        self.evaluator.task_args = task_args
        self.evaluator.script_args = script_args
        self.evaluator.tasks = task_args.task_name
        try:
            self.evaluator.evaluate()
        finally:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


def send(reply, **message) -> None:
    reply.write(json.dumps(message) + "\n")
    reply.flush()


def serve(resident: ResidentEvaluator, commands, reply) -> None:
    send(reply, event="ready", pid=os.getpid())
    for line in commands:
        if not line.strip():
            continue
        message = json.loads(line)
        if message.get("exit"):
            return
        unit = message["unit"]
        started = time.monotonic()
        resident.run_unit(json.loads(Path(unit).read_text(encoding="utf-8")))
        send(reply, event="done", unit=unit, seconds=round(time.monotonic() - started, 1))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True,
                        help="Config of the first unit; it defines the model to load.")
    parser.add_argument("--reply-fd", type=int, required=True)
    args = parser.parse_args(argv)
    reply = os.fdopen(args.reply_fd, "w", buffering=1, encoding="utf-8")
    cache_task_data()
    resident = ResidentEvaluator(json.loads(args.config.read_text(encoding="utf-8")))
    serve(resident, sys.stdin, reply)
    return 0


if __name__ == "__main__":
    sys.exit(main())
