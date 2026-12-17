#!/usr/bin/env python3
"""Run AdaEval visual-search evaluation as independent one-GPU shards.

This is process-level evaluation parallelism, not model parallelism.  Every
child sees exactly one CUDA device, stages a complete BF16 BAGEL checkpoint on
that GPU, and evaluates ``dataset[shard_index::num_shards]``.  A continuation
may launch only selected logical shard indices while preserving the original
``num_shards`` partition.  The parent keeps per-shard checkpoints isolated,
validates coverage, merges them in canonical dataset order, and computes the
final task metrics once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ADA_ROOT = REPO_ROOT / "AdaReasoner"
THINKMORPH_ROOT = REPO_ROOT / "ThinkMorph"
for code_root in (REPO_ROOT, ADA_ROOT, ADA_ROOT / "tool_server", THINKMORPH_ROOT):
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))

from tool_server.visual_search_protocol import (
    CROP_COORDINATE_MODE_ABSOLUTE,
    CROP_COORDINATE_MODE_RELATIVE,
    CROP_COORDINATE_MODES,
    VISUAL_SEARCH_OFFLINE_TOOLS,
    visual_search_tool_selection,
)
from scripts.adaeval_diagnostics import emit as diagnostic_event


DEFAULT_BASE_MODEL = Path(
    "/path/to/workspace/models/BAGEL-7B-MoT"
)
DEFAULT_CHECKPOINTS = {
    "tool_only": (
        REPO_ROOT
        / "runs/tool_minio3_visual_search_sft_v1/checkpoints/best/model.safetensors"
    ),
    "unified": (
        REPO_ROOT
        / "runs/tool_gen_visual_search_sft_v1/checkpoints/best/model.safetensors"
    ),
}

# External tool-interaction rounds allowed per sample before the controller
# forces a final answer.  The 6-round budget stopped 73/191 V* samples at the
# limit and the repeated-Crop rule stopped another 84, so only 34 finished on
# their own; 12 gives the model room to recover from a bad crop while keeping
# a bound.  A bound is required: with none, a sample that never emits an answer
# tag runs until the context OOMs, and context rebuild cost is quadratic in
# rounds.
DEFAULT_MAX_TOOL_ROUNDS = 12


def parse_csv(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated value")
    return values


def parse_runaway_stop(value: str) -> tuple:
    try:
        window, count, prob = value.split(",")
        window, count, prob = int(window), int(count), float(prob)
    except ValueError:
        raise argparse.ArgumentTypeError("expected WINDOW,COUNT,PROB, e.g. 32,12,0.01")
    if not (0 < count <= window and 0 < prob < 1):
        raise argparse.ArgumentTypeError("need 0 < COUNT <= WINDOW and 0 < PROB < 1")
    return window, count, prob


def decoding_record(args) -> dict:
    """Text decoding of a run, as recorded in its manifest."""
    budget = {}
    # Absent from runs that kept the task file's token budget and never
    # restarted a question or redrew a round, so their manifests still match
    # on resume.
    if getattr(args, "max_new_tokens", None) is not None:
        budget["max_new_tokens"] = int(args.max_new_tokens)
    if getattr(args, "restart_after_capped_rounds", None):
        budget["restart_after_capped_rounds"] = int(args.restart_after_capped_rounds)
        budget["max_question_restarts"] = int(args.max_question_restarts)
    if getattr(args, "round_redraws", None):
        budget["max_round_redraws"] = int(args.round_redraws)
    if getattr(args, "question_redraws", None):
        budget["max_question_redraws"] = int(args.question_redraws)
    if getattr(args, "runaway_stop", None):
        budget["runaway_stop"] = list(args.runaway_stop)
    if getattr(args, "abandon_runaway", False):
        budget["abandon_runaway"] = True
    if not getattr(args, "do_sample", False):
        return {"do_sample": False, **budget}
    record = {
        "do_sample": True,
        "temperature": float(args.temperature),
        "sampling_seed": int(args.sampling_seed),
    }
    # Absent from runs that sampled the whole distribution, so their
    # manifests still match on resume.
    if getattr(args, "top_p", None) is not None:
        record["top_p"] = float(args.top_p)
    if getattr(args, "top_k", None) is not None:
        record["top_k"] = int(args.top_k)
    return {**record, **budget}


def generation_batching(args) -> dict:
    """How the questions of a unit share the GPU (ThinkMorphBagel
    batched_generation); empty when they run one after another, so the
    model arguments and manifests of such runs stay as they were."""
    if not getattr(args, "batched_generation", False):
        return {}
    record = {"batched_generation": True}
    if getattr(args, "max_batched_images", None):
        record["max_batched_images"] = int(args.max_batched_images)
    if getattr(args, "fast_decode", None):
        record["fast_decode"] = args.fast_decode
    if getattr(args, "context_cache_gib", None):
        record["context_cache_gib"] = float(args.context_cache_gib)
    return record


def drawing_record(args) -> dict:
    """How the reasoning images are denoised (ThinkMorphBagel fast_draw);
    empty for the eager loop, so the model arguments and manifests of such
    runs stay as they were."""
    if not getattr(args, "fast_draw", None):
        return {}
    return {"fast_draw": args.fast_draw}


def forced_route_record(args) -> dict:
    """The route every question is decoded along (--forced-route); empty
    when the model picks it, so other runs' model arguments and manifests
    stay as they were."""
    route = getattr(args, "forced_route", None)
    if not route:
        return {}
    # Manifests of the first run (rule "tags") predate the rule field.
    return {"forced_route": route, "forced_route_rule": getattr(args, "forced_route_rule", "decision")}


def route_retry_record(args) -> dict:
    routes = getattr(args, "retry_routes", None)
    if not routes:
        return {}
    record = {"retry_routes": list(routes), "retry_attempts": int(args.retry_attempts)}
    if getattr(args, "retry_fallback", False):
        record.update(retry_fallback=True, forced_route_rule=getattr(args, "forced_route_rule", "decision"))
    return record


def mode_model_args(args, shard_root: Path) -> dict:
    enable_image_generation = args.mode == "unified"
    model_args = {
        "base_model_path": str(args.base_model_path),
        "checkpoint": str(args.checkpoint),
        "thinkmorph_root": str(THINKMORPH_ROOT),
        "max_memory_per_gpu": args.max_memory_per_gpu,
        # By default a one-GPU child assembles the complete BF16 model in host
        # memory and then moves it, which costs a full 29GB host allocation and
        # a second pass over every tensor.  --single-gpu-direct-load instead
        # lets accelerate place each tensor straight into GPU memory, which
        # makes max_memory_per_gpu meaningful for a single-GPU child too.
        "cpu_stage_single_gpu": not args.single_gpu_direct_load,
        "enable_image_generation": enable_image_generation,
        "tool_prompt_protocol": args.tool_prompt_protocol,
        "route_policy": getattr(args, "route_policy", "default"),
        "accept_direct_option_answers": bool(
            getattr(args, "accept_direct_option_answers", False)
        ),
        "crop_coordinate_mode": args.crop_coordinate_mode,
        "image_seed_base": 42,
        "offload_folder": str(shard_root / "offload"),
    }
    decoding = decoding_record(args)
    if decoding["do_sample"]:
        # Sampled runs also vary the reasoning-image seeds, so two samples of
        # the same question differ in every stochastic step, not only the text.
        model_args.update(
            {
                "text_do_sample": True,
                "text_temperature": decoding["temperature"],
                "text_sampling_seed": decoding["sampling_seed"],
                "image_seed_base": decoding["sampling_seed"],
            }
        )
        if "top_p" in decoding:
            model_args["text_top_p"] = decoding["top_p"]
        if "top_k" in decoding:
            model_args["text_top_k"] = decoding["top_k"]
    if "max_new_tokens" in decoding:
        model_args["text_max_new_tokens"] = decoding["max_new_tokens"]
    if "restart_after_capped_rounds" in decoding:
        model_args["restart_after_capped_rounds"] = decoding["restart_after_capped_rounds"]
        model_args["max_question_restarts"] = decoding["max_question_restarts"]
    for key in ("max_round_redraws", "max_question_redraws", "runaway_stop", "abandon_runaway"):
        if key in decoding:
            model_args[key] = decoding[key]
    model_args.update(generation_batching(args))
    model_args.update(drawing_record(args))
    model_args.update(forced_route_record(args))
    model_args.update(route_retry_record(args))
    if enable_image_generation:
        model_args.update(
            {
                "max_internal_image_rounds": 3,
                "image_num_timesteps": 50,
                "image_timestep_shift": 3.0,
                "image_cfg_text_scale": 3.0,
                "image_cfg_img_scale": 1.5,
            }
        )
    return model_args


def jigsaw_manifest(args) -> dict:
    """Dataset copy and question wording of a VisPuzzle, BLINK Jigsaw or Uni-MMMU Jigsaw run."""
    record = {}
    if "vispuzzle" in args.tasks:
        record["vispuzzle_dataset"] = os.environ.get("ADAEVAL_VISPUZZLE_DATASET", "task config default")
    if "jigsaw_blink" in args.tasks:
        record["jigsaw_blink_dataset"] = os.environ.get("ADAEVAL_BLINK_JIGSAW_DATASET", "task config default")
        record["jigsaw_question_format"] = os.environ.get(
            "ADAEVAL_JIGSAW_QUESTION_FORMAT", "task config default"
        )
    if "unimmmu_jigsaw" in args.tasks:
        record["unimmmu_jigsaw_dataset"] = os.environ.get("ADAEVAL_UNIMMMU_JIGSAW_DATASET", "task config default")
    return record


def depth_manifest(args) -> dict:
    """Dataset copies of an AURORA Depth 10-13 run (aurora_depth_test, blink_depth, hardblink_depth, cvbench_depth), a
    Counting 10-12 run (countbenchqa, fsc147), an HR-Bench or TreeBench run (hrbench_4k, hrbench_8k, treebench) or a
    Uni-MMMU Maze run (unimmmu_maze)."""
    keys = {"aurora_depth_test": "ADAEVAL_AURORA_DEPTH_TEST", "blink_depth": "ADAEVAL_BLINK_DEPTH_DATASET",
            "hardblink_depth": "ADAEVAL_HARDBLINK_DATASET", "countbenchqa": "ADAEVAL_COUNTBENCHQA_DATASET",
            "fsc147": "ADAEVAL_FSC147_DATASET", "hrbench_4k": "ADAEVAL_HRBENCH_4K_DATASET",
            "hrbench_8k": "ADAEVAL_HRBENCH_8K_DATASET", "treebench": "ADAEVAL_TREEBENCH_DATASET",
            "cvbench_depth": "ADAEVAL_CVBENCH_DATASET", "unimmmu_maze": "ADAEVAL_UNIMMMU_MAZE_DATASET"}
    return {f"{task}_dataset": os.environ.get(keys[task], "task config default") for task in args.tasks if task in keys}


def build_shard_config(args, shard_index: int, shard_root: Path) -> dict:
    checkpoints = {
        task: str(shard_root / f"{task}.checkpoint.jsonl") for task in args.tasks
    }
    image_dirs = {task: str(shard_root / "images" / task) for task in args.tasks}
    return {
        "model_args": {
            "model": "thinkmorph_bagel",
            "model_args": mode_model_args(args, shard_root),
            "batch_size": args.batch_size,
            "max_rounds": (
                0 if getattr(args, "unlimited_tool_calls", False)
                else getattr(args, "max_tool_rounds", DEFAULT_MAX_TOOL_ROUNDS)
            ),
            "unlimited_tool_calls": getattr(args, "unlimited_tool_calls", False),
            "model_mode": "general",
        },
        "task_args": {
            "task_name": ",".join(args.tasks),
            "num_shards": args.num_shards,
            "shard_index": shard_index,
            "max_samples": args.max_samples,
            "tool_selection": ",".join(args.tool_selection),
            "resume_from_ckpt": checkpoints,
            "save_to_ckpt": checkpoints,
            "middle_images_save_dir": image_dirs,
        },
        "script_args": {
            "verbosity": args.verbosity,
            "output_path": str(shard_root / "metrics.jsonl"),
            "controller_addr": getattr(args, "controller_addr", None),
            "if_use_tool": True,
            "if_randomize_tool": False,
        },
    }


def checkpoint_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def validate_tool_manager(expected, controller_addr=None, required_online_tools=None):
    """Fail before model loading if the requested tool surface is incomplete."""
    from tool_server.tool_workers.tool_manager.base_manager_randomize import ToolManager

    expected = list(expected)
    manager = ToolManager(controller_url_location=controller_addr, tools=expected)
    required_online_tools = list(required_online_tools or [])
    missing_online = [
        tool for tool in required_online_tools
        if tool not in manager.available_online_tools
    ]
    if missing_online:
        raise RuntimeError(
            "visual-search controller did not provide required online tools: "
            f"{missing_online}; available={manager.available_online_tools}"
        )
    if manager.available_tools != expected:
        raise RuntimeError(
            f"visual-search tools mismatch: expected={expected}, "
            f"actual={manager.available_tools}"
        )
    definitions = manager.get_tool_instructions()
    if list(definitions) != expected:
        raise RuntimeError(
            f"visual-search tool-definition order mismatch: "
            f"expected={expected}, actual={list(definitions)}"
        )
    return manager


def read_shard_results(path: Path, task_name: str) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"missing shard checkpoint: {path}")
    results = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("task_name") != task_name:
                raise ValueError(
                    f"{path}:{line_number} contains task {record.get('task_name')!r}, "
                    f"expected {task_name!r}"
                )
            results.append(record["results"])
    return results


def select_meta_data(meta_data: list[dict], max_samples, sample_ids_override=None) -> list[dict]:
    """Use the same ordered ID selection as the AdaEval dataset loader."""
    if sample_ids_override:
        requested_ids = [item.strip() for item in sample_ids_override.split(",") if item.strip()]
        if len(requested_ids) != len(set(requested_ids)):
            raise ValueError("TF_EVAL_SAMPLE_IDS contains duplicate IDs")
        data_by_id = {item["idx"]: item for item in meta_data}
        missing_ids = [sample_id for sample_id in requested_ids if sample_id not in data_by_id]
        if missing_ids:
            raise ValueError("TF_EVAL_SAMPLE_IDS contains unknown IDs: " + ", ".join(missing_ids))
        meta_data = [data_by_id[sample_id] for sample_id in requested_ids]
    if max_samples is not None:
        meta_data = meta_data[:max_samples]
    return meta_data


def merge_task(run_root: Path, task_name: str, num_shards: int, max_samples):
    from tool_server.tf_eval.tasks import get_task_functions
    from tool_server.tf_eval.utils.utils import remove_non_serializable

    task = get_task_functions(task_name)
    meta_data = select_meta_data(
        task["load_data_function"](), max_samples, os.environ.get("TF_EVAL_SAMPLE_IDS")
    )
    expected_ids = [item["idx"] for item in meta_data]

    records_by_id = {}
    owner_by_id = {}
    for shard_index in range(num_shards):
        checkpoint = run_root / f"shard_{shard_index}" / f"{task_name}.checkpoint.jsonl"
        for result in read_shard_results(checkpoint, task_name):
            sample_id = result["idx"]
            previous_owner = owner_by_id.get(sample_id)
            if previous_owner is not None and previous_owner != shard_index:
                raise RuntimeError(
                    f"sample {sample_id!r} occurs in shards {previous_owner} and "
                    f"{shard_index}"
                )
            owner_by_id[sample_id] = shard_index
            records_by_id[sample_id] = result

    expected_set = set(expected_ids)
    missing_ids = [sample_id for sample_id in expected_ids if sample_id not in records_by_id]
    extra_ids = sorted(set(records_by_id) - expected_set)
    if missing_ids or extra_ids:
        raise RuntimeError(
            f"{task_name} shard coverage mismatch: missing={missing_ids[:10]}, "
            f"extra={extra_ids[:10]}"
        )

    ordered_results = [records_by_id[sample_id] for sample_id in expected_ids]
    by_route = {}
    if any("route_retry" in result["results"] for result in ordered_results):
        from tool_server.tf_eval.utils.route_retry import split_routes

        ordered_results, by_route = split_routes(ordered_results)
    metrics = task["evaluate_function"](results=ordered_results, meta_data=meta_data)
    metrics["task_name"] = task_name
    metrics["model_name"] = "thinkmorph_bagel"
    metrics = remove_non_serializable(metrics)
    write_combined_checkpoint(run_root, task_name, ordered_results)
    if by_route:
        metrics["routes"] = {
            route: merge_route(run_root / "routes" / task_name / route, route, task, task_name, rows, meta_data)
            for route, rows in by_route.items()
        }
    return metrics


def merge_route(route_root: Path, route: str, task: dict, task_name: str, rows: list[dict], meta_data) -> dict:
    from tool_server.tf_eval.utils.utils import remove_non_serializable

    route_root.mkdir(parents=True, exist_ok=True)
    found = {row["idx"] for row in rows}
    missing = [item["idx"] for item in meta_data if item["idx"] not in found]
    forced = [row["idx"] for row in rows if row["results"].get("route_forced")]
    record = {
        "route": route,
        "questions": len(meta_data),
        "found": len(rows),
        "forced": len(forced),
        "mean_attempt": (
            round(sum(row["results"]["route_attempt"] + 1 for row in rows) / len(rows), 3) if rows else None
        ),
    }
    metrics = {}
    if rows:
        metrics = task["evaluate_function"](
            results=rows, meta_data=[item for item in meta_data if item["idx"] in found]
        )
        metrics = remove_non_serializable(metrics)
        record.update({key: value for key, value in metrics.items() if isinstance(value, (int, float))})
    metrics = {**metrics, "task_name": task_name, "model_name": "thinkmorph_bagel"}
    write_combined_checkpoint(route_root, task_name, rows)
    (route_root / "metrics.jsonl").write_text(json.dumps(metrics, ensure_ascii=False) + "\n", encoding="utf-8")
    (route_root / "missing_ids.txt").write_text(",".join(map(str, missing)) + "\n", encoding="utf-8")
    (route_root / "forced_ids.txt").write_text(",".join(map(str, forced)) + "\n", encoding="utf-8")
    (route_root / "summary.json").write_text(
        json.dumps({**record, "missing_ids": missing, "forced_ids": forced, "metrics": [metrics]},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return record


def write_combined_checkpoint(run_root: Path, task_name: str, results: list[dict]) -> None:
    combined_checkpoint = run_root / f"{task_name}.checkpoint.jsonl"
    with combined_checkpoint.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(
                json.dumps(
                    {
                        "task_name": task_name,
                        "model_name": "thinkmorph_bagel",
                        "results": result,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def terminate_processes(processes):
    for process in processes:
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + 15
    for process in processes:
        if process.poll() is None:
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()


def tool_parser_sha256() -> str:
    # Do not import the GPU/native inference stack just to fingerprint it.
    source = ADA_ROOT / "tool_server/tf_eval/tool_inferencer/base_inferencer.py"
    return hashlib.sha256(source.read_bytes()).hexdigest()


def validate_resume_protocol(args) -> bool:
    """Never mix old trajectories with a changed prompt or parser silently.
    False when there are no trajectories yet, so nothing was checked."""
    checkpoints = list(args.output_root.glob("shard_*/*.checkpoint.jsonl"))
    if not any(path.stat().st_size for path in checkpoints):
        return False
    manifests = list(args.output_root.glob("*manifest.json"))
    if not manifests:
        raise ValueError("Existing trajectories have no protocol manifest; use a new output directory")
    expected = {
        "tool_prompt_protocol": args.tool_prompt_protocol,
        "crop_coordinate_mode": args.crop_coordinate_mode,
        "tool_parser_sha256": tool_parser_sha256(),
    }
    for path in manifests:
        previous = json.loads(path.read_text())
        changed = [key for key, value in expected.items() if previous.get(key) != value]
        if previous.get("route_policy", "default") != getattr(args, "route_policy", "default"):
            changed.append("route_policy")
        if previous.get("forced_route") != getattr(args, "forced_route", None):
            changed.append("forced_route")
        if previous.get("forced_route") and previous.get("forced_route_rule", "tags") != getattr(
                args, "forced_route_rule", "decision"):
            changed.append("forced_route_rule")
        retry = route_retry_record(args)
        keys = ("retry_routes", "retry_attempts", "retry_fallback") + (
            ("forced_route_rule",) if retry.get("retry_fallback") else ())
        changed += [key for key in keys if previous.get(key) != retry.get(key)]
        if bool(previous.get("accept_direct_option_answers", False)) != bool(
            getattr(args, "accept_direct_option_answers", False)
        ):
            changed.append("accept_direct_option_answers")
        # Manifests written before decoding was recorded come from greedy runs.
        if previous.get("decoding", {"do_sample": False}) != decoding_record(args):
            changed.append("decoding")
        # The VAE samples: a context kept (--context-cache-gib) keeps an image's
        # first draw where a rebuild draws again, so another cache setting
        # gives other trajectories.
        if previous.get("context_cache_gib") != generation_batching(args).get("context_cache_gib"):
            changed.append("context_cache_gib")
        if changed:
            raise ValueError(
                f"Cannot resume {path}: changed/missing {', '.join(changed)}; "
                "use a new output directory. Existing results are not modified."
            )
    return True


def run(args) -> dict:
    validate_resume_protocol(args)
    if len(args.shard_indices) != len(args.cuda_devices):
        raise ValueError(
            "the number of active shard indices must equal the number of CUDA devices"
        )
    for path_name, path in (
        ("base model", args.base_model_path),
        ("checkpoint", args.checkpoint),
        ("Python", Path(args.python_bin)),
    ):
        if not path.exists():
            raise FileNotFoundError(f"missing {path_name}: {path}")
    os.environ.setdefault(
        "ADAEVAL_DIAGNOSTIC_DIR", str(args.output_root / "diagnostics" / f"supervisor-{os.getpid()}")
    )
    diagnostic_event("supervisor", "tool_preflight_started")
    manager = validate_tool_manager(
        args.tool_selection,
        controller_addr=args.controller_addr,
        required_online_tools=args.required_online_tools,
    )
    print(
        "Tool preflight passed: " + ",".join(args.tool_selection)
        + f"; online={manager.available_online_tools}",
        flush=True,
    )
    diagnostic_event("supervisor", "tool_preflight_passed")

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "mode": args.mode,
        "tasks": args.tasks,
        "num_shards": args.num_shards,
        "active_shard_indices": args.shard_indices,
        "cuda_devices": args.cuda_devices,
        "single_gpu_direct_load": bool(args.single_gpu_direct_load),
        "batch_size": args.batch_size,
        "unlimited_tool_calls": getattr(args, "unlimited_tool_calls", False),
        "max_tool_rounds": (
            None if getattr(args, "unlimited_tool_calls", False)
            else getattr(args, "max_tool_rounds", DEFAULT_MAX_TOOL_ROUNDS)
        ),
        "stop_on_repeated_crop": not getattr(args, "unlimited_tool_calls", False),
        "max_samples": args.max_samples,
        "base_model_path": str(args.base_model_path),
        "checkpoint": str(args.checkpoint),
        "tool_selection": args.tool_selection,
        "controller_addr": args.controller_addr,
        "required_online_tools": args.required_online_tools,
        "tool_prompt_protocol": args.tool_prompt_protocol,
        "tool_parser_sha256": tool_parser_sha256(),
        "route_policy": getattr(args, "route_policy", "default"),
        "accept_direct_option_answers": bool(
            getattr(args, "accept_direct_option_answers", False)
        ),
        "crop_coordinate_mode": args.crop_coordinate_mode,
        "decoding": decoding_record(args),
        "parallelism": "independent_single_gpu_full_model_shards",
        **generation_batching(args),
        **drawing_record(args),
        **forced_route_record(args),
        **route_retry_record(args),
    }
    if "vsp" in args.tasks:
        manifest["vsp_dataset"] = os.environ.get("ADAEVAL_VSP_DATASET", "task config default")
        manifest["vsp_question_format"] = os.environ.get(
            "ADAEVAL_VSP_QUESTION_FORMAT", "task config default"
        )
    manifest.update(jigsaw_manifest(args))
    manifest.update(depth_manifest(args))
    if os.environ.get("TF_EVAL_SAMPLE_IDS"):
        manifest["requested_sample_ids"] = parse_csv(os.environ["TF_EVAL_SAMPLE_IDS"])
    if args.tool_prompt_protocol == "unified":
        from prompt_protocol import build_unified_system_prompt

        prompt_args = dict(
            tool_definitions=manager.get_tool_instructions(),
            tool_names=args.tool_selection,
            enable_tools=True,
            enable_image_generation=args.mode == "unified",
            crop_coordinate_mode=args.crop_coordinate_mode,
        )
        rendered_prompt = build_unified_system_prompt(
            **prompt_args, route_policy=getattr(args, "route_policy", "default")
        )
        manifest["system_prompt_sha256"] = hashlib.sha256(rendered_prompt.encode()).hexdigest()
        (args.output_root / "system_prompt.txt").write_text(rendered_prompt, encoding="utf-8")
        if getattr(args, "route_policy", "default") != "default":
            baseline_prompt = build_unified_system_prompt(**prompt_args)
            (args.output_root / "neutral_system_prompt.txt").write_text(baseline_prompt, encoding="utf-8")
            manifest["neutral_system_prompt_sha256"] = hashlib.sha256(baseline_prompt.encode()).hexdigest()
    elif args.tool_prompt_protocol == "four_mode_0917":
        from prompt_protocol import build_four_mode_visual_search_prompt

        rendered_prompt = build_four_mode_visual_search_prompt()
        manifest["system_prompt_sha256"] = hashlib.sha256(
            rendered_prompt.encode()
        ).hexdigest()
        (args.output_root / "system_prompt.txt").write_text(
            rendered_prompt, encoding="utf-8"
        )
    elif args.tool_prompt_protocol in {"frozen_lake_1001", "jigsaw_1006", "chart_1006", "aurora_depth_1013",
                                       "counting_1012"}:
        from prompt_protocol import (build_aurora_depth_1013_prompt, build_chart_1006_prompt,
                                     build_counting_1012_prompt, build_frozen_lake_1001_prompt,
                                     build_jigsaw_1006_prompt)

        rendered_prompt = {
            "frozen_lake_1001": build_frozen_lake_1001_prompt,
            "jigsaw_1006": build_jigsaw_1006_prompt,
            "chart_1006": build_chart_1006_prompt,
            "aurora_depth_1013": build_aurora_depth_1013_prompt,
            "counting_1012": build_counting_1012_prompt,
        }[args.tool_prompt_protocol]()
        manifest["system_prompt_sha256"] = hashlib.sha256(
            rendered_prompt.encode()
        ).hexdigest()
        (args.output_root / "system_prompt.txt").write_text(
            rendered_prompt, encoding="utf-8"
        )
    elif args.tool_prompt_protocol == "ada_native_crop":
        from prompt_protocol import build_ada_native_crop_system_prompt

        training_prompt = build_ada_native_crop_system_prompt(
            args.crop_coordinate_mode
        )
        manifest["system_prompt_sha256"] = hashlib.sha256(
            training_prompt.encode()
        ).hexdigest()
    elif args.tool_prompt_protocol == "ada_native_tools":
        from prompt_protocol import build_ada_native_tools_system_prompt

        manifest["system_prompt_sha256"] = hashlib.sha256(
            build_ada_native_tools_system_prompt(
                manager.get_tool_instructions(),
                crop_coordinate_mode=args.crop_coordinate_mode,
            ).encode()
        ).hexdigest()
    elif args.tool_prompt_protocol == "joint_sft_crop":
        from prompt_protocol import build_joint_visual_search_sft_prompt

        manifest["system_prompt_sha256"] = hashlib.sha256(
            build_joint_visual_search_sft_prompt(
                args.crop_coordinate_mode
            ).encode()
        ).hexdigest()
    all_shards = list(range(args.num_shards))
    resume_provenance = os.environ.get("ADAEVAL_RESUME_PROVENANCE")
    if resume_provenance:
        resume_record = json.loads(Path(resume_provenance).read_text())
        manifest["resume_provenance"] = resume_provenance
        manifest["mixed_tool_round_budgets"] = resume_record["mixed_tool_round_budgets"]
    manifest_name = (
        "run_manifest.json"
        if args.shard_indices == all_shards
        else "continuation_manifest.json"
    )
    (args.output_root / manifest_name).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    env_base = os.environ.copy()
    env_base["PYTHONPATH"] = ":".join(
        [
            str(ADA_ROOT),
            str(ADA_ROOT / "tool_server"),
            str(THINKMORPH_ROOT),
            env_base.get("PYTHONPATH", ""),
        ]
    ).rstrip(":")
    env_base["TOKENIZERS_PARALLELISM"] = "false"

    processes = []
    logs = []
    try:
        for shard_index, cuda_device in zip(
            args.shard_indices, args.cuda_devices
        ):
            shard_root = args.output_root / f"shard_{shard_index}"
            shard_root.mkdir(parents=True, exist_ok=True)
            config_path = shard_root / "config.json"
            config_path.write_text(
                json.dumps(
                    build_shard_config(args, shard_index, shard_root),
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            log_handle = (shard_root / "evaluator.log").open("a", encoding="utf-8")
            logs.append(log_handle)
            env = env_base.copy()
            env["CUDA_VISIBLE_DEVICES"] = cuda_device
            command = [
                args.python_bin,
                "-u",
                str(REPO_ROOT / "scripts/adaeval_diagnostics.py"),
                "bootstrap", "--label", f"shard_{shard_index}",
                "--module", "tool_server.tf_eval", "--",
                "--config",
                str(config_path),
            ]
            print(
                f"Starting logical shard {shard_index}/{args.num_shards} on "
                f"physical GPU "
                f"{cuda_device}: {' '.join(command)}",
                flush=True,
            )
            processes.append(
                subprocess.Popen(
                    command,
                    cwd=REPO_ROOT,
                    env=env,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
            )
            diagnostic_event(f"shard_{shard_index}", "child_launched",
                             target_pid=processes[-1].pid, cuda_device=cuda_device,
                             log_path=str(shard_root / "evaluator.log"))

        while True:
            return_codes = [process.poll() for process in processes]
            failures = {
                index: code
                for index, code in enumerate(return_codes)
                if code not in (None, 0)
            }
            if failures:
                for active_index, code in failures.items():
                    shard_index = args.shard_indices[active_index]
                    log_path = args.output_root / f"shard_{shard_index}" / "evaluator.log"
                    diagnostic_event(f"shard_{shard_index}", "child_exited",
                                     target_pid=processes[active_index].pid, exit_code=code,
                                     signal=(-code if code < 0 else None),
                                     note="Observed before supervisor cleanup")
                    with log_path.open(errors="replace") as handle:
                        from collections import deque
                        print(f"=== Failed shard log: {log_path} ===\n" + "".join(deque(handle, maxlen=100)), flush=True)
                raise RuntimeError(
                    f"evaluation shards failed: {failures}; inspect {args.output_root}"
                )
            counts = {
                task: [
                    checkpoint_count(
                        args.output_root
                        / f"shard_{shard_index}"
                        / f"{task}.checkpoint.jsonl"
                    )
                    for shard_index in range(args.num_shards)
                ]
                for task in args.tasks
            }
            print(
                "Progress "
                + ", ".join(
                    f"{task}={sum(task_counts)} shards={task_counts}"
                    for task, task_counts in counts.items()
                ),
                flush=True,
            )
            if all(code is not None for code in return_codes):
                diagnostic_event("supervisor", "all_shards_exited", exit_codes=return_codes)
                break
            time.sleep(args.progress_interval)
    except (KeyboardInterrupt, SystemExit):
        print("Stopping evaluator shards; completed checkpoint rows are preserved.")
        terminate_processes(processes)
        raise
    except Exception:
        terminate_processes(processes)
        raise
    finally:
        for log_handle in logs:
            log_handle.close()

    diagnostic_event("merge", "stage_started")
    metrics = [
        merge_task(args.output_root, task, args.num_shards, args.max_samples)
        for task in args.tasks
    ]
    metrics_path = args.output_root / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as handle:
        for item in metrics:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = dict(manifest)
    summary["metrics_path"] = str(metrics_path)
    summary["metrics"] = metrics
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    diagnostic_event("merge", "stage_passed", summary_path=str(args.output_root / "summary.json"))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=sorted(DEFAULT_CHECKPOINTS), required=True)
    parser.add_argument("--tasks", type=parse_csv, default=parse_csv("vstar"))
    parser.add_argument("--cuda-devices", type=parse_csv, default=parse_csv("0,1"))
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument(
        "--shard-indices",
        type=parse_csv,
        default=None,
        help=(
            "Logical shard indices to launch on cuda-devices. Defaults to all "
            "indices 0..num_shards-1. Use this for checkpoint continuation."
        ),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--base-model-path", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--max-tool-rounds", type=int, default=DEFAULT_MAX_TOOL_ROUNDS,
        help=(
            "External tool-interaction rounds per sample before the controller "
            f"forces a final answer (default {DEFAULT_MAX_TOOL_ROUNDS})."
        ),
    )
    parser.add_argument(
        "--unlimited-tool-calls", action="store_true",
        help=(
            "Remove the tool-round budget AND the repeated-Crop early stop. "
            "Neither the runner nor the evaluator then has any termination "
            "rule other than the model emitting an answer tag, so a sample "
            "that loops runs until the context OOMs. Only job "
            "walltime bounds it. Prefer --max-tool-rounds."
        ),
    )
    parser.add_argument("--max-memory-per-gpu", default="76GiB")
    parser.add_argument(
        "--single-gpu-direct-load", action="store_true",
        help="Place tensors directly on the GPU instead of staging the whole "
             "model in host memory first. Requires the model to fit within "
             "--max-memory-per-gpu on one card.",
    )
    parser.add_argument("--progress-interval", type=int, default=30)
    parser.add_argument(
        "--do-sample", action="store_true",
        help="Sample the text instead of taking the task file's decoding. "
             "Requires --temperature and --sampling-seed.",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument(
        "--sampling-seed", type=int, default=None,
        help="Base seed; each question, round and retry derives its own stream "
             "from it, so results do not depend on the shard or job layout.",
    )
    parser.add_argument(
        "--top-p", type=float, default=None,
        help="Nucleus sampling: draw each sampled token from the smallest set of "
             "tokens whose probability reaches this value. Requires --do-sample; "
             "omitted, the whole distribution is sampled.",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=None,
        help="Token budget of one assistant round, replacing the task file's "
             "max_new_tokens.",
    )
    parser.add_argument(
        "--restart-after-capped-rounds", type=int, default=None,
        help="Start a question over from its first round, with new random "
             "streams, when this many consecutive rounds ran into the token "
             "budget. Requires --do-sample; omitted, questions never restart.",
    )
    parser.add_argument(
        "--max-question-restarts", type=int, default=2,
        help="Restarts allowed per question (default 2); after them a question "
             "runs to its end.",
    )
    parser.add_argument(
        "--round-redraws", type=int, default=None,
        help="Draw a round again, with new random streams, when it ran into the "
             "token budget, its tool call could not be parsed or executed, or it "
             "took no action, at most this many times per round; after them the "
             "round gets the error result or continuation nudge. Requires "
             "--do-sample; omitted, rounds are never redrawn.",
    )
    parser.add_argument(
        "--question-redraws", type=int, default=None,
        help="At most this many --round-redraws per question in all.",
    )
    parser.add_argument(
        "--runaway-stop", type=parse_runaway_stop, default=None, metavar="WINDOW,COUNT,PROB",
        help="Stop a text segment as soon as COUNT of its last WINDOW sampled "
             "tokens each had probability below PROB (e.g. 32,12,0.01); its "
             "round counts as run away and is redrawn like one that hit the "
             "token budget. Requires --do-sample.",
    )
    parser.add_argument(
        "--abandon-runaway", action="store_true",
        help="End a question unanswered (scored wrong) when a round ran away or "
             "into the token budget and has no redraw left, instead of keeping "
             "that round as context for further rounds.",
    )
    parser.add_argument(
        "--batched-generation", action="store_true",
        help="Run the questions of one model call (--batch-size) together: "
             "every text step and every image generation is one batched pass "
             "over the questions waiting for it, each question drawing from "
             "its own random streams. The evaluation is unchanged; the batched "
             "matmuls round differently from one-question passes.",
    )
    parser.add_argument(
        "--max-batched-images", type=int, default=None,
        help="With --batched-generation, at most this many images per pass "
             "(default: all waiting images).",
    )
    parser.add_argument(
        "--fast-decode", default=None, choices=("lean", "graphs"),
        help="With --batched-generation, decode the batched text steps with "
             "ThinkMorph's fast_decode (modeling/bagel/fast_decode.py): lean "
             "waits on the GPU once a step, graphs adds CUDA graphs. The same "
             "tokens, stops and log-probs as without it.",
    )
    parser.add_argument(
        "--context-cache-gib", type=float, default=None,
        help="With --batched-generation, start a question's round from the "
             "contexts its last round started from, extended by the segments "
             "added since, instead of prefilling the whole conversation again "
             "(ThinkMorphBagel ContextCache), keeping at most this many GiB of "
             "them on the GPU between rounds. The evaluation VAE samples its "
             "latents, so a kept context keeps each image's first draw where a "
             "rebuild draws again: results differ from runs without it, so do "
             "not use it to reproduce earlier runs, and a run resumes only with "
             "the setting it started with.",
    )
    parser.add_argument(
        "--fast-draw", default=None, choices=("nosync", "fused", "graphs"),
        help="Denoise the reasoning images with ThinkMorph's fast_draw "
             "(modeling/bagel/fast_draw.py): nosync drops the per-layer waits "
             "on the GPU, fused also runs each layer's element-wise work as "
             "Triton kernels, graphs also replays each CFG branch from a CUDA "
             "graph. The same images as without it; a level the model cannot "
             "run steps down with a warning (a model split across GPUs draws "
             "as without it).",
    )
    parser.add_argument(
        "--forced-route", default=None,
        choices=("answer_only", "text_only", "tool_only", "image_editing"),
        help="Decode every question along this route by masking the tokens "
             "that would take another one (ThinkMorphBagel._forced_route_bans); "
             "omitted, the model picks its route.",
    )
    parser.add_argument(
        "--forced-route-rule", default="decision",
        choices=("decision", "tags", "opening", "depth", "frozen_lake", "depth_1022", "jigsaw_1022",
                 "visual_search", "frozen_lake_tool_switch", "jigsaw_1027", "depth_1031", "depth_1103"),
        help="With --forced-route: 'decision' also masks the token that picks "
             "the route after the first </think>; 'tags' (the first Jigsaw "
             "run) masks only the other routes' tags, so redraws do part of "
             "the forcing; 'opening' is 'decision' plus, for tool_only, the "
             "text_only / image editing opening words of <think>; "
             "'jigsaw_1022' is 'decision' plus, for tool_only, a first <think> "
             "opening as the tool_only corpus does (ThinkMorphBagel.REQUIRED_OPENINGS); "
             "'visual_search' (V*) is 'decision' plus the opening words of the "
             "0917 corpus: required for tool_only and image editing, image "
             "editing's denied to text_only; 'frozen_lake_tool_switch' is "
             "'frozen_lake' with forced tool_only free to switch to image "
             "editing once a tool has answered.",
    )
    parser.add_argument(
        "--retry-routes", type=parse_csv, default=None,
        help="Route-wise accuracy without masking: decode every question "
             "freely, again and again, until each of these comma-separated "
             "routes has one trajectory. A trajectory counts for the route it "
             "starts with, whichever route is still missing; the first attempt "
             "is the ordinary pass@1 decode. Results per route are written to "
             "<output-root>/routes/<task>/<route>/. Requires --do-sample.",
    )
    parser.add_argument(
        "--retry-attempts", type=int, default=None,
        help="With --retry-routes: at most this many attempts per question, "
             "all routes together (default 32). A route not seen by then is "
             "listed in its missing_ids.txt and left out of its accuracy.",
    )
    parser.add_argument(
        "--retry-fallback", action="store_true",
        help="With --retry-routes: a route still missing after --retry-attempts "
             "is decoded once more by masking (--forced-route-rule, as "
             "--forced-route does). Such trajectories are listed in the "
             "route's forced_ids.txt; one that still leaves the route stays "
             "missing.",
    )
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="Draw each sampled token from this many most likely tokens "
             "(before --top-p). Requires --do-sample; omitted, all tokens.",
    )
    parser.add_argument("--verbosity", default="INFO")
    parser.add_argument(
        "--tool-prompt-protocol",
        choices=(
            "unified",
            "four_mode_0917",
            "ada_native_crop",
            "ada_native_tools",
            "joint_sft_crop",
            "frozen_lake_1001",
            "jigsaw_1006",
            "chart_1006",
            "aurora_depth_1013",
            "counting_1012",
        ),
        default="unified",
    )
    parser.add_argument(
        "--route-policy", default="default",
        choices=("default", "visual_explore_v1", "generation_encourage_v1"),
        help="Optional soft prompt preference; does not mask answers or force actions.",
    )
    parser.add_argument(
        "--accept-direct-option-answers", action="store_true",
        help="Treat a bare option letter as terminal. Off by default: it ends "
             "the sample at round 0 before the generation or tool route can run.",
    )
    parser.add_argument(
        "--crop-coordinate-mode",
        choices=CROP_COORDINATE_MODES,
        default=CROP_COORDINATE_MODE_RELATIVE,
        help=(
            "Model-facing Crop coordinate protocol. absolute_pixels preserves "
            "AdaReasoner's native behavior; relative_0_1 converts normalized "
            "coordinates using the referenced img_n before tool execution."
        ),
    )
    parser.add_argument(
        "--tool-selection",
        type=parse_csv,
        default=None,
        help="Offline tools to expose. Defaults to the training-time Crop-only surface.",
    )
    parser.add_argument(
        "--controller-addr",
        default=None,
        help="Ada tool controller URL. Registered workers override local stubs.",
    )
    parser.add_argument(
        "--required-online-tools",
        type=parse_csv,
        default=None,
        help="Tools that must be backed by registered controller workers.",
    )
    args = parser.parse_args(argv)
    args.output_root = args.output_root.resolve()
    args.base_model_path = args.base_model_path.resolve()
    args.checkpoint = (args.checkpoint or DEFAULT_CHECKPOINTS[args.mode]).resolve()
    args.tool_selection = args.tool_selection or ["Crop"]
    # "none": no tool is served; a tool call gets "There is no tool ...".
    if args.tool_selection == ["none"]:
        args.tool_selection = []
    if args.do_sample:
        if args.temperature is None or args.temperature <= 0:
            parser.error("--do-sample requires a positive --temperature")
        if args.sampling_seed is None or args.sampling_seed < 0:
            parser.error("--do-sample requires a non-negative --sampling-seed")
    elif args.temperature is not None or args.sampling_seed is not None:
        parser.error("--temperature and --sampling-seed only apply with --do-sample")
    if args.top_p is not None and not (args.do_sample and 0 < args.top_p <= 1):
        parser.error("--top-p needs --do-sample and a value in (0, 1]")
    if args.top_k is not None and not (args.do_sample and args.top_k > 0):
        parser.error("--top-k needs --do-sample and a positive value")
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.restart_after_capped_rounds is not None and not (
            args.do_sample and args.restart_after_capped_rounds > 0 and args.max_question_restarts >= 0):
        parser.error("--restart-after-capped-rounds needs --do-sample, a positive value and "
                     "a non-negative --max-question-restarts")
    if args.round_redraws is not None and not (args.do_sample and args.round_redraws > 0):
        parser.error("--round-redraws needs --do-sample and a positive value")
    if args.question_redraws is not None and not (args.round_redraws and args.question_redraws > 0):
        parser.error("--question-redraws needs --round-redraws and a positive value")
    if args.runaway_stop is not None and not args.do_sample:
        parser.error("--runaway-stop needs --do-sample")
    if args.route_policy != "default" and (args.mode != "unified" or args.tool_prompt_protocol != "unified"):
        parser.error(f"{args.route_policy} requires --mode unified "
                     "--tool-prompt-protocol unified")
    if args.tool_prompt_protocol == "four_mode_0917":
        if args.mode != "unified":
            parser.error(
                "four_mode_0917 advertises the image-generation mode and "
                "requires --mode unified"
            )
        if args.tool_selection != ["Crop"]:
            parser.error(
                "four_mode_0917 has the Crop definition frozen into its text; "
                "it requires --tool-selection Crop"
            )
        if args.crop_coordinate_mode != "relative_0_1":
            parser.error(
                "four_mode_0917 states normalized [0,1] coordinates; "
                "it requires --crop-coordinate-mode relative_0_1"
            )
    if args.tool_prompt_protocol == "frozen_lake_1001":
        from prompt_protocol import FROZEN_LAKE_1001_TASKS

        if args.mode != "unified":
            parser.error(
                "frozen_lake_1001 advertises the image-generation mode and "
                "requires --mode unified"
            )
        if len(args.tasks) != 1 or args.tasks[0] not in FROZEN_LAKE_1001_TASKS:
            parser.error(f"frozen_lake_1001 evaluates one of --tasks {','.join(FROZEN_LAKE_1001_TASKS)}")
        if args.tool_selection != ["Point", "Draw2DPath"]:
            parser.error(
                "frozen_lake_1001 has the Point and Draw2DPath definitions frozen "
                "into its text; it requires --tool-selection Point,Draw2DPath"
            )
        if "Point" not in (args.required_online_tools or []):
            # Without the Molmo worker, Point resolves to a local stub that
            # only reports itself unavailable.
            parser.error("frozen_lake_1001 requires --required-online-tools Point")
        if args.tasks == ["vsp"] and os.environ.get("ADAEVAL_VSP_QUESTION_FORMAT") != "neutral":
            parser.error(
                "frozen_lake_1001 was trained on the neutral question wording; "
                "set ADAEVAL_VSP_QUESTION_FORMAT=neutral"
            )
    if args.tool_prompt_protocol == "jigsaw_1006":
        from prompt_protocol import JIGSAW_1006_TASKS, JIGSAW_1006_TOOLS

        if args.mode != "unified":
            parser.error(
                "jigsaw_1006 advertises the image-generation mode and "
                "requires --mode unified"
            )
        if len(args.tasks) != 1 or args.tasks[0] not in JIGSAW_1006_TASKS:
            parser.error(f"jigsaw_1006 evaluates one of --tasks {','.join(JIGSAW_1006_TASKS)}")
        if args.tool_selection not in ([], list(JIGSAW_1006_TOOLS)):
            parser.error(
                "jigsaw_1006 has the DetectBlackArea, InsertImage and RearrangeTiles "
                "definitions frozen into its text; it requires --tool-selection none "
                "or --tool-selection " + ",".join(JIGSAW_1006_TOOLS)
            )
        if args.tasks == ["jigsaw_blink"] and os.environ.get("ADAEVAL_JIGSAW_QUESTION_FORMAT") != "neutral":
            parser.error(
                "jigsaw_1006 was trained on the neutral BLINK question wording; "
                "set ADAEVAL_JIGSAW_QUESTION_FORMAT=neutral"
            )
    if args.tool_prompt_protocol == "chart_1006":
        from prompt_protocol import CHART_1006_TASKS, CHART_1006_TOOLS

        if args.mode != "unified":
            parser.error(
                "chart_1006 advertises the image-generation mode and "
                "requires --mode unified"
            )
        if len(args.tasks) != 1 or args.tasks[0] not in CHART_1006_TASKS:
            parser.error(f"chart_1006 evaluates one of --tasks {','.join(CHART_1006_TASKS)}")
        if args.tool_selection not in ([], list(CHART_1006_TOOLS)):
            parser.error(
                "chart_1006 has the HighlightBox and DrawShape definitions frozen "
                "into its text; it requires --tool-selection none or "
                "--tool-selection " + ",".join(CHART_1006_TOOLS)
            )
        if args.required_online_tools:
            # HighlightBox and DrawShape run in-process (offline_workers/
            # chart_marking.py, ReFocus rendering); the online workers draw in
            # another style.
            parser.error("chart_1006 runs its tools in-process; drop --required-online-tools")
    if args.tool_prompt_protocol == "aurora_depth_1013":
        from prompt_protocol import AURORA_DEPTH_1013_TASKS, AURORA_DEPTH_1013_TOOLS

        if args.mode != "unified":
            parser.error(
                "aurora_depth_1013 advertises the image-generation mode and "
                "requires --mode unified"
            )
        if len(args.tasks) != 1 or args.tasks[0] not in AURORA_DEPTH_1013_TASKS:
            parser.error(f"aurora_depth_1013 evaluates one of --tasks {','.join(AURORA_DEPTH_1013_TASKS)}")
        if args.tool_selection not in ([], list(AURORA_DEPTH_1013_TOOLS)):
            parser.error(
                "aurora_depth_1013 has the EstimateDepth definition frozen into its "
                "text; it requires --tool-selection none or --tool-selection EstimateDepth"
            )
        if args.required_online_tools:
            # EstimateDepth runs in-process (offline_workers/estimate_depth.py).
            parser.error("aurora_depth_1013 runs its tool in-process; drop --required-online-tools")
    if args.tool_prompt_protocol == "counting_1012":
        from prompt_protocol import COUNTING_1012_TASKS, COUNTING_1012_TOOLS

        if args.mode != "unified":
            parser.error(
                "counting_1012 advertises the image-generation mode and "
                "requires --mode unified"
            )
        if len(args.tasks) != 1 or args.tasks[0] not in COUNTING_1012_TASKS:
            parser.error(f"counting_1012 evaluates one of --tasks {','.join(COUNTING_1012_TASKS)}")
        if args.tool_selection not in ([], list(COUNTING_1012_TOOLS)):
            parser.error(
                "counting_1012 has the MarkPoints definition frozen into its "
                "text; it requires --tool-selection none or --tool-selection MarkPoints"
            )
        if args.required_online_tools:
            # MarkPoints runs in-process (offline_workers/counting_marking.py).
            parser.error("counting_1012 runs its tool in-process; drop --required-online-tools")
    if args.tool_prompt_protocol == "ada_native_crop":
        if args.mode != "tool_only":
            parser.error("ada_native_crop is only valid for --mode tool_only")
        if args.tool_selection != ["Crop"]:
            parser.error("ada_native_crop requires --tool-selection Crop")
    if args.tool_prompt_protocol == "ada_native_tools":
        if args.mode != "tool_only":
            parser.error("ada_native_tools is only valid for --mode tool_only")
    if args.tool_prompt_protocol == "joint_sft_crop":
        if args.mode != "unified":
            parser.error("joint_sft_crop is only valid for --mode unified")
        if args.tool_selection != ["Crop"]:
            parser.error("joint_sft_crop requires --tool-selection Crop")
    args.num_shards = args.num_shards or len(args.cuda_devices)
    if args.num_shards < 1:
        parser.error("--num-shards must be positive")
    if args.shard_indices is None:
        args.shard_indices = list(range(args.num_shards))
    else:
        try:
            args.shard_indices = [int(index) for index in args.shard_indices]
        except ValueError:
            parser.error("--shard-indices must contain comma-separated integers")
    if len(args.shard_indices) != len(args.cuda_devices):
        parser.error(
            "--shard-indices count must equal --cuda-devices count"
        )
    if len(args.shard_indices) != len(set(args.shard_indices)):
        parser.error("--shard-indices must be unique")
    invalid_shards = [
        index
        for index in args.shard_indices
        if index < 0 or index >= args.num_shards
    ]
    if invalid_shards:
        parser.error(
            f"--shard-indices outside [0, {args.num_shards}): {invalid_shards}"
        )
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_batched_images is not None and (args.max_batched_images < 1 or not args.batched_generation):
        parser.error("--max-batched-images must be positive and needs --batched-generation")
    if args.fast_decode is not None and not args.batched_generation:
        parser.error("--fast-decode needs --batched-generation")
    if args.context_cache_gib is not None and (args.context_cache_gib <= 0 or not args.batched_generation):
        parser.error("--context-cache-gib must be positive and needs --batched-generation")
    if args.fast_draw is not None and args.mode != "unified":
        parser.error("--fast-draw needs --mode unified (image generation)")
    if args.forced_route == "image_editing" and args.mode != "unified":
        parser.error("--forced-route image_editing needs --mode unified (image generation)")
    if args.retry_routes:
        from tool_server.tf_eval.utils.route_retry import DEFAULT_MAX_ATTEMPTS, check_routes

        try:
            check_routes(args.retry_routes)
        except ValueError as error:
            parser.error(f"--retry-routes: {error}")
        if args.forced_route:
            parser.error("--retry-routes and --forced-route are mutually exclusive")
        if not args.do_sample:
            parser.error("--retry-routes needs --do-sample")
        if "image_editing" in args.retry_routes and args.mode != "unified":
            parser.error("--retry-routes image_editing needs --mode unified (image generation)")
        if args.retry_attempts is None:
            args.retry_attempts = DEFAULT_MAX_ATTEMPTS
        if args.retry_attempts < 1:
            parser.error("--retry-attempts must be positive")
    elif args.retry_attempts is not None or args.retry_fallback:
        parser.error("--retry-attempts and --retry-fallback need --retry-routes")
    if args.max_tool_rounds < 1:
        # 0 is the evaluator's "unlimited" sentinel; reaching it must be an
        # explicit --unlimited-tool-calls, never a stray budget of 0.
        parser.error("--max-tool-rounds must be at least 1")
    if args.unlimited_tool_calls and args.max_tool_rounds != DEFAULT_MAX_TOOL_ROUNDS:
        parser.error(
            "--max-tool-rounds and --unlimited-tool-calls are mutually exclusive"
        )
    if args.max_samples is not None and args.max_samples < args.num_shards:
        parser.error("--max-samples must be at least num-shards")
    if args.progress_interval < 1:
        parser.error("--progress-interval must be positive")
    return args


def handle_sigterm(signum, frame):
    del signum, frame
    raise SystemExit(143)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, handle_sigterm)
    run(parse_args())
