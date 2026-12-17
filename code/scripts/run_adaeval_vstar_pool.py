#!/usr/bin/env python3
"""Evaluate sampled AdaEval runs on one node with resident model workers.

The plan lists runs: a checkpoint, its cost per question and the output
directory and base seed of each of its samples. Every sample is cut into
units, shard j of M, of a few minutes each. Each GPU hosts --workers-per-gpu
worker processes (scripts/adaeval_pool_worker.py). A worker loads one
checkpoint once and then evaluates units of that checkpoint one after another,
so a checkpoint is loaded once per worker instead of once per sample, and
handing units to whichever worker is free removes the tail that statically
split shards leave. A worker whose checkpoint runs out of units is restarted on
a checkpoint that still has enough work to repay the reload.

A sample directory has the layout of a run_adaeval_visual_search_sharded.py
run with num_shards = M: shard configs and checkpoint rows under shard_<j>/,
then the merged checkpoint, metrics.jsonl and summary.json. A rerun resumes:
finished samples are skipped and every unit continues from its checkpoint
rows. Worker logs and an event log are written per job under --log-dir.

The task follows the prompt protocol of the runner options (PROTOCOL_TASKS):
four_mode_0917 evaluates V*, HR-Bench 4K / 8K or TreeBench, frozen_lake_1001
evaluates AdaEval-VSP or Uni-MMMU Maze, and jigsaw_1006 evaluates VisPuzzle,
BLINK Jigsaw or Uni-MMMU Jigsaw (one per run).
A GPU in --single-worker-gpus (the one that also serves the Point backend)
hosts a single worker whatever --workers-per-gpu says.

A generation failure, CUDA out-of-memory included, does not stop a worker: the
model marks the question GENERATION_ERROR and moves on. Such rows are moved to
shard_<j>/generation_errors.jsonl and their questions are evaluated once more
at the end with one worker per GPU; the retry draws the same random streams. A
GPU whose worker logged an out-of-memory error keeps a single worker from then
on. An error that persists on its own GPU stays in the results.

    run_adaeval_vstar_pool.py --plan plan.json --gpus 0,1 --log-dir DIR \\
        --job-tag TAG -- <run_adaeval_visual_search_sharded.py options>

The options after -- are the evaluation protocol, including --do-sample and
--temperature; the pool supplies --output-root, --checkpoint, --num-shards
and --sampling-seed per sample.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import selectors
import signal
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADA_ROOT = REPO_ROOT / "AdaReasoner"
THINKMORPH_ROOT = REPO_ROOT / "ThinkMorph"
for code_root in (REPO_ROOT, ADA_ROOT, ADA_ROOT / "tool_server", THINKMORPH_ROOT):
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))

from scripts import run_adaeval_visual_search_sharded as sharded  # noqa: E402

# The prompt protocols the pool evaluates, each with the task(s) it is used
# for; a run evaluates exactly one of them.
PROTOCOL_TASKS = {"four_mode_0917": ("vstar", "hrbench_4k", "hrbench_8k", "treebench"),
                  "frozen_lake_1001": ("vsp", "unimmmu_maze"),
                  "jigsaw_1006": ("vispuzzle", "jigsaw_blink", "unimmmu_jigsaw"), "chart_1006": ("chartqa",),
                  "aurora_depth_1013": ("aurora_depth_test", "blink_depth", "hardblink_depth", "cvbench_depth"),
                  "counting_1012": ("countbenchqa", "fsc147")}
WORKER_SCRIPT = REPO_ROOT / "scripts/adaeval_pool_worker.py"
DIAG_SCRIPT = REPO_ROOT / "scripts/adaeval_diagnostics.py"


@dataclass(eq=False)
class Unit:
    sample: "Sample"
    shard: int
    config: Path
    checkpoint: Path
    expected_ids: frozenset
    state: str = "pending"  # pending | running | retry | done | failed
    attempts: int = 0
    started: float = 0.0
    exclusive: bool = False  # run only on a GPU without another worker
    error_retries: int = 0
    speculative: bool = False  # early stop: started before the samples ahead of it were scored
    dropped: bool = False      # early stop: an earlier sample of all its questions was right; discard when it ends
    # early stop: questions taken out of the unit while it ran (an earlier sample of theirs was right); their rows
    # are set aside when it ends
    dropped_ids: set = field(default_factory=set)

    def remaining(self) -> int:
        return len(self.expected_ids - finished_ids(self.checkpoint))


@dataclass(eq=False)
class Sample:
    run: "Run"
    root: Path
    seed: int
    args: argparse.Namespace | None
    units: list = field(default_factory=list)
    merge: str = "waiting"  # waiting | merging | merged | failed | empty (early stop: no question left)
    unit_ids: set = field(default_factory=set)  # early stop: the questions this sample has units for
    next_shard: int = 0


@dataclass(eq=False)
class Run:
    name: str
    checkpoint: Path
    seconds_per_question: float
    samples: list = field(default_factory=list)
    # Runner options of this run, appended to the pool's (the later value of an option wins).
    options: list = field(default_factory=list)
    # Early stopping (pass@k): {"k", "pass_dir", "seed0", "score_key"}; see prepare_early_stop.
    early_stop: dict | None = None
    pool_record: dict | None = None
    task: str = ""
    order: list = field(default_factory=list)       # question ids in dataset order
    meta_by_id: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)      # question -> [correct of sample 0, 1, ...]
    results: dict = field(default_factory=dict)     # question -> {sample: correct}, in any order (speculation)
    speculated: int = 0
    dropped: int = 0      # early stop: question samples dropped (an earlier sample of the question was right)
    # Early stop: questions per unit, the run's --batch-size when it decodes them together (--batched-generation),
    # else 1. Sample j+1 of a question joins a pending unit of that sample until it holds this many.
    group: int = 1

    @property
    def speculate(self) -> bool:
        return bool(self.early_stop and self.early_stop.get("speculate"))

    def units(self, *states):
        return [u for s in self.samples for u in s.units if u.state in states]

    def pending_seconds(self) -> float:
        return sum(len(u.expected_ids) for u in self.units("pending")) * self.seconds_per_question


@dataclass(eq=False)
class Slot:
    gpu: str
    index: int
    worker: "Worker | None" = None
    next_run: Run | None = None
    failures: int = 0
    disabled: bool = False

    @property
    def label(self) -> str:
        return f"gpu{self.gpu}s{self.index}"


@dataclass(eq=False)
class Worker:
    slot: Slot
    run: Run
    process: subprocess.Popen
    reply_fd: int
    log_path: Path
    spawned: float
    state: str = "loading"  # loading | idle | busy | exiting | exited
    unit: Unit | None = None
    buffer: bytes = b""
    log_offset: int = 0


def finished_ids(checkpoint: Path) -> set:
    if not checkpoint.is_file():
        return set()
    ids = set()
    with checkpoint.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                ids.add(json.loads(line)["results"]["idx"])
    return ids


def is_generation_error(payload: dict) -> bool:
    responses = payload.get("model_response") or [""]
    return payload.get("final_answer") == "GENERATION_ERROR" or "GENERATION_ERROR" in str(responses[-1])


def take_generation_errors(unit: Unit, note: dict) -> int:
    """Move the unit's GENERATION_ERROR rows aside so a rerun evaluates them again."""
    if not unit.checkpoint.is_file():
        return 0
    keep, errors = [], []
    # Split on "\n" only: str.splitlines() also breaks at U+2028 and other
    # separators that sampled text can contain and json may write unescaped.
    for line in unit.checkpoint.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        result = row["results"]
        if result["idx"] in unit.expected_ids and is_generation_error(result.get("results", {})):
            errors.append({**row, "pool_retry": note})
        else:
            keep.append(line)
    if errors:
        with (unit.checkpoint.parent / "generation_errors.jsonl").open("a", encoding="utf-8") as handle:
            for row in errors:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        staged = unit.checkpoint.with_suffix(".jsonl.tmp")
        staged.write_text("".join(line + "\n" for line in keep), encoding="utf-8")
        staged.replace(unit.checkpoint)
    return len(errors)


OUT_OF_MEMORY = ("OutOfMemoryError", "CUDA out of memory")


def seed_option(options: list, seed) -> list:
    """--sampling-seed of a sampled protocol; a greedy one (no --do-sample, PASSK_GREEDY=1) takes no seed."""
    return ["--sampling-seed", str(seed)] if "--do-sample" in options else []


def pool_task(args) -> str:
    """The one task a run of a supported protocol evaluates (sampled, or greedy for pass@1)."""
    tasks = PROTOCOL_TASKS.get(args.tool_prompt_protocol)
    if tasks is None:
        raise ValueError(f"the pool evaluates {' or '.join(PROTOCOL_TASKS)} runs only")
    if len(args.tasks) != 1 or args.tasks[0] not in tasks:
        raise ValueError(f"{args.tool_prompt_protocol} evaluates --tasks {' or '.join(tasks)}, "
                         f"not {','.join(args.tasks)}")
    return args.tasks[0]


def pool_manifest(args, pool_record: dict) -> dict:
    """The manifest run_adaeval_visual_search_sharded.run() writes, for a pool run."""
    from prompt_protocol import (build_aurora_depth_1013_prompt, build_chart_1006_prompt,
                                 build_counting_1012_prompt, build_four_mode_visual_search_prompt,
                                 build_frozen_lake_1001_prompt, build_jigsaw_1006_prompt)
    import hashlib

    prompt = {
        "four_mode_0917": build_four_mode_visual_search_prompt,
        "frozen_lake_1001": build_frozen_lake_1001_prompt,
        "jigsaw_1006": build_jigsaw_1006_prompt,
        "chart_1006": build_chart_1006_prompt,
        "aurora_depth_1013": build_aurora_depth_1013_prompt,
        "counting_1012": build_counting_1012_prompt,
    }[args.tool_prompt_protocol]()
    (args.output_root / "system_prompt.txt").write_text(prompt, encoding="utf-8")
    manifest = {
        "mode": args.mode,
        "tasks": args.tasks,
        "num_shards": args.num_shards,
        "active_shard_indices": list(range(args.num_shards)),
        "cuda_devices": "resident worker pool",
        "single_gpu_direct_load": bool(args.single_gpu_direct_load),
        "batch_size": args.batch_size,
        "unlimited_tool_calls": args.unlimited_tool_calls,
        "max_tool_rounds": None if args.unlimited_tool_calls else args.max_tool_rounds,
        "stop_on_repeated_crop": not args.unlimited_tool_calls,
        "max_samples": args.max_samples,
        "base_model_path": str(args.base_model_path),
        "checkpoint": str(args.checkpoint),
        "tool_selection": args.tool_selection,
        "controller_addr": args.controller_addr,
        "required_online_tools": args.required_online_tools,
        "tool_prompt_protocol": args.tool_prompt_protocol,
        "tool_parser_sha256": sharded.tool_parser_sha256(),
        "route_policy": args.route_policy,
        "accept_direct_option_answers": bool(args.accept_direct_option_answers),
        "crop_coordinate_mode": args.crop_coordinate_mode,
        "decoding": sharded.decoding_record(args),
        "parallelism": "resident_worker_pool",
        **sharded.generation_batching(args),
        **sharded.drawing_record(args),
        # 10-31: without these a stopped forced-route run could not resume (validate_resume_protocol checks them)
        **sharded.forced_route_record(args),
        **sharded.route_retry_record(args),
        "pool": pool_record,
        "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    if "vsp" in args.tasks:
        manifest["vsp_dataset"] = os.environ.get("ADAEVAL_VSP_DATASET", "task config default")
        manifest["vsp_question_format"] = os.environ.get("ADAEVAL_VSP_QUESTION_FORMAT", "task config default")
    manifest.update(sharded.jigsaw_manifest(args))
    manifest.update(sharded.depth_manifest(args))
    if os.environ.get("TF_EVAL_SAMPLE_IDS"):
        manifest["requested_sample_ids"] = sharded.parse_csv(os.environ["TF_EVAL_SAMPLE_IDS"])
    return manifest


def shard_count(questions: int, seconds_per_question: float, unit_seconds: float) -> int:
    return max(1, min(questions, round(questions * seconds_per_question / unit_seconds)))


def question_ids(task: str, max_samples) -> list:
    from tool_server.tf_eval.tasks import get_task_functions

    meta_data = sharded.select_meta_data(
        get_task_functions(task)["load_data_function"](),
        max_samples,
        os.environ.get("TF_EVAL_SAMPLE_IDS"),
    )
    return [item["idx"] for item in meta_data]


def prepare(plan: dict, runner_options: list, pool_record: dict) -> list:
    """Write manifests and unit configs; return the runs with their units."""
    runs = []
    ids = None
    for spec in plan["runs"]:
        run = Run(spec["name"], Path(spec["checkpoint"]).resolve(), float(spec["seconds_per_question"]),
                  options=list(runner_options) + list(spec.get("runner_options", [])),
                  early_stop=spec.get("early_stop"), pool_record=pool_record)
        runs.append(run)
        if run.early_stop:
            prepare_early_stop(run)
            continue
        for sample_spec in spec["samples"]:
            root = Path(sample_spec["output_root"]).resolve()
            seed = int(sample_spec["sampling_seed"])
            sample = Sample(run, root, seed, None)
            run.samples.append(sample)
            if (root / "summary.json").is_file():
                sample.merge = "merged"
                continue
            if ids is None:
                probe = sharded.parse_args(run.options + ["--output-root", str(root)] + seed_option(run.options, seed))
                ids = question_ids(pool_task(probe), probe.max_samples)
            manifest_path = root / "run_manifest.json"
            previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
            shards = (
                int(previous["num_shards"]) if previous
                else shard_count(len(ids), run.seconds_per_question, float(plan.get("unit_seconds", 240)))
            )
            if not previous:
                batch = sharded.parse_args(run.options + ["--output-root", str(root)] + seed_option(run.options, seed))
                if getattr(batch, "batched_generation", False) and batch.batch_size > 1:
                    # questions decoded together: every unit holds at least one batch
                    shards = max(1, min(shards, len(ids) // batch.batch_size))
            args = sharded.parse_args(
                run.options + [
                    "--output-root", str(root),
                    "--checkpoint", str(run.checkpoint),
                    "--num-shards", str(shards),
                    "--cuda-devices", ",".join(["pool"] * shards),
                ] + seed_option(run.options, seed)
            )
            task = pool_task(args)
            sample.args = args
            if previous and previous.get("checkpoint") != str(args.checkpoint):
                raise ValueError(
                    f"{root} was started with {previous.get('checkpoint')}, "
                    f"not {args.checkpoint}; use a new output directory"
                )
            # 11-09: rows are checked against every manifest, also a sharded run's continuation_manifest.json (its
            # only one when it ran some --shard-indices). With no rows yet the manifest is rewritten, so the settings
            # of a start stopped before its first row do not reach summary.json or later resume checks.
            if not sharded.validate_resume_protocol(args) or not previous:
                root.mkdir(parents=True, exist_ok=True)
                manifest_path.write_text(
                    json.dumps(pool_manifest(args, pool_record), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            for shard in range(shards):
                shard_root = root / f"shard_{shard}"
                shard_root.mkdir(parents=True, exist_ok=True)
                config = shard_root / "config.json"
                config.write_text(
                    json.dumps(sharded.build_shard_config(args, shard, shard_root), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                unit = Unit(sample, shard, config, shard_root / f"{task}.checkpoint.jsonl",
                            frozenset(ids[shard::shards]))
                if unit.remaining() == 0:
                    unit.state = "done"
                sample.units.append(unit)
    return runs


def merge_sample(sample: Sample) -> dict:
    """Merge a finished sample exactly as the sharded runner does."""
    args = sample.args
    metrics = [sharded.merge_task(args.output_root, pool_task(args), args.num_shards, args.max_samples)]
    metrics_path = args.output_root / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as handle:
        for item in metrics:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = json.loads((args.output_root / "run_manifest.json").read_text())
    summary["metrics_path"] = str(metrics_path)
    summary["metrics"] = metrics
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metrics[0]


# ---- early stopping (pass@k) ---------------------------------------------------------------------------------
# A run with "early_stop": {"k": K, "pass_dir": D, "seed0": S, "score_key": "strict_score"} evaluates the samples
# D/sample_0 .. sample_<K-1> with seeds S+j; sample_0 must already be merged (a pass@1 of the checkpoint, usually
# a symlink), unless the spec has "decode_sample_0": true (2026-10-18): then sample_0 is decoded by the same run, every
# question queued into it in batches, so the pass@1 and the later samples share one pool and no GPU waits for the
# last pass@1 unit before the samples after it start. Every question draws its own seeded streams (question, round, redraw, base seed), so its sample j
# does not depend on which questions run beside it. Sample j+1 of a question is queued as soon as its sample j is
# scored wrong; no sample waits for the rest of the previous one. It joins a pending unit of sample j+1 that has
# room (run.group questions: the run's batch when it decodes questions together, --batched-generation, else 1), so
# a worker decodes up to a batch of questions at once. A sample is merged once
# no question can still reach it. pass@k is then the full pass@k for every k <= K, without the decodes that
# cannot change it. A GENERATION_ERROR row is evaluated once more (any worker, same streams), then kept as wrong.
#
# With "speculate": true a worker that would otherwise wait takes a later sample of an unsolved question ahead of
# time (the one closest to the question's scored samples): the streams are the question's own, so the sample is the
# one it would decode later. Scores are kept per sample and read in sample order; once a sample of a question is
# right, its later samples are dropped -- taken out of their units (out of a running one when it ends), their rows
# set aside in dropped_rows.jsonl and a unit left empty renamed dropped_shard_<j>_<ns> -- so every merged sample holds exactly the questions the samples before it all missed and
# pass@k is the one without speculation. A worker without such work loads the run with the most open questions per
# worker. Speculation only fills GPUs that would idle; queued work always goes first.


def score_of(run: Run, log: dict) -> bool:
    key = run.early_stop.get("score_key", "strict_score")
    return float(log.get(key, log.get("score", 0))) >= 1


def score_rows(run: Run, rows: list) -> dict:
    """Whether each result row is correct, by the task's own evaluation."""
    from tool_server.tf_eval.tasks import get_task_functions

    if not rows:
        return {}
    metrics = get_task_functions(run.task)["evaluate_function"](
        results=rows, meta_data=[run.meta_by_id[row["idx"]] for row in rows])
    return {log["idx"]: score_of(run, log) for log in metrics["compare_logs"]}


def note_score(run: Run, question: str, j: int, correct: bool) -> None:
    """Record sample j of a question; its scores advance in sample order up to the first right one."""
    results = run.results.setdefault(question, {})
    if j in results:
        raise RuntimeError(f"{run.name}: {question} scored twice for sample {j}")
    results[j] = correct
    scores = run.scores.setdefault(question, [])
    while not any(scores) and len(scores) in results:
        scores.append(results[len(scores)])
    if not run.speculate and len(scores) <= j and not any(scores):
        raise RuntimeError(f"{run.name}: {question} scored for sample {j} after {len(scores)} samples")


def reached(run: Run, question: str) -> int:
    """The last sample that holds (or will hold) the question."""
    return max(j for j, sample in enumerate(run.samples) if question in sample.unit_ids)


def remove_unit(run: Run, unit: Unit) -> None:
    """Take a unit that is not running out of its sample; its shard directory is renamed, not deleted."""
    sample = unit.sample
    if unit in sample.units:
        sample.units.remove(unit)
    sample.unit_ids -= unit.expected_ids
    j = run.samples.index(sample)
    for question in unit.expected_ids:
        run.results.get(question, {}).pop(j, None)
    shard_root = unit.config.parent
    if shard_root.is_dir():
        shard_root.rename(shard_root.with_name(f"dropped_{shard_root.name}_{time.time_ns()}"))
    unit.state = "dropped"
    run.dropped += len(unit.expected_ids)


def set_rows_aside(unit: Unit, questions: set, reason: str) -> int:
    """Move the unit's rows of these questions to dropped_rows.jsonl in its shard directory."""
    if not questions or not unit.checkpoint.is_file():
        return 0
    keep, moved = [], []
    for line in unit.checkpoint.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        (moved if json.loads(line)["results"]["idx"] in questions else keep).append(line)
    if moved:
        with (unit.checkpoint.parent / "dropped_rows.jsonl").open("a", encoding="utf-8") as handle:
            for line in moved:
                handle.write(json.dumps({**json.loads(line), "pool_dropped": reason}, ensure_ascii=False) + "\n")
        staged = unit.checkpoint.with_suffix(".jsonl.tmp")
        staged.write_text("".join(line + "\n" for line in keep), encoding="utf-8")
        staged.replace(unit.checkpoint)
    return len(moved)


def write_early_stop_config(run: Run, unit: Unit) -> None:
    """(Re)write the config of an early-stop unit for its questions, in dataset order."""
    args = early_stop_args(run, unit.sample)
    unit.config.parent.mkdir(parents=True, exist_ok=True)
    config = sharded.build_shard_config(args, 0, unit.config.parent)
    config["pool_sample_ids"] = [question for question in run.order if question in unit.expected_ids]
    unit.config.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def drop_question(run: Run, unit: Unit, question: str) -> None:
    """Take one question out of an early-stop unit (an earlier sample of it is right). A running unit sets its
    row aside when it ends (settle_ended_unit); one left without questions is dropped as a whole."""
    j = run.samples.index(unit.sample)
    unit.expected_ids = unit.expected_ids - {question}
    unit.sample.unit_ids.discard(question)
    run.results.get(question, {}).pop(j, None)
    run.dropped += 1
    if unit.state == "running":
        unit.dropped_ids.add(question)
        unit.dropped = not unit.expected_ids
        return
    set_rows_aside(unit, {question}, "an earlier sample is right")
    if not unit.expected_ids:
        remove_unit(run, unit)
    elif unit.state in ("pending", "retry", "failed", "done"):  # a done (speculative) unit too, so its config
        write_early_stop_config(run, unit)                       # lists only the questions it still holds


def settle_ended_unit(run: Run, unit: Unit) -> None:
    """After a unit stopped running: set aside the rows of the questions dropped meanwhile, and drop them from
    its config so a rerun leaves them out."""
    if not unit.dropped_ids:
        return
    set_rows_aside(unit, unit.dropped_ids, "an earlier sample is right")
    unit.dropped_ids = set()
    if unit.expected_ids:
        write_early_stop_config(run, unit)


def settle_question(run: Run, question: str) -> list:
    """After a question's scores moved: drop its samples past a right one, or queue its next sample.
    Returns the dropped units; a running one is only marked and removed when it ends."""
    scores = run.scores.get(question, [])
    if not any(scores):
        extend_early_stop(run, question)
        return []
    first = scores.index(True)
    affected = [u for sample in run.samples[first + 1:] for u in sample.units
                if question in u.expected_ids and not u.dropped]
    for unit in affected:
        drop_question(run, unit, question)
    return affected


def speculative_questions(run: Run):
    """([questions], sample): the unsolved question whose next unstarted sample is closest to its scored samples,
    with up to run.group - 1 more whose next unstarted sample is the same one (closest first); or None. Questions
    with queued work are left to it."""
    if not run.speculate:
        return None
    pending = {q for u in run.units("pending") for q in u.expected_ids}
    candidates = []
    for question in run.order:
        scores = run.scores.get(question, [])
        if any(scores) or question in pending:
            continue
        top = reached(run, question)
        if top + 1 >= len(run.samples):
            continue
        candidates.append(((top + 1 - len(scores), top), question, top + 1))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])
    j = candidates[0][2]
    return [question for _, question, sample in candidates if sample == j][: run.group], j


def open_questions(run: Run) -> int:
    """Questions of an early-stop run that are unsolved and can still reach a later sample."""
    if not run.early_stop:
        return 0
    return sum(1 for q in run.order if not any(run.scores.get(q, [])) and reached(run, q) + 1 < len(run.samples))


def early_stop_args(run: Run, sample: Sample) -> argparse.Namespace:
    """Runner arguments of one early-stop sample; its manifest is (re)written while it has no rows."""
    if sample.args is not None:
        return sample.args
    args = sharded.parse_args(run.options + [
        "--output-root", str(sample.root), "--checkpoint", str(run.checkpoint),
        "--num-shards", "1", "--cuda-devices", "pool", "--sampling-seed", str(sample.seed)])
    manifest_path = sample.root / "run_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if previous and previous.get("checkpoint") != str(args.checkpoint):
        raise ValueError(f"{sample.root} was started with {previous.get('checkpoint')}, "
                         f"not {args.checkpoint}; use a new output directory")
    if not sharded.validate_resume_protocol(args) or not previous:  # as in prepare()
        sample.root.mkdir(parents=True, exist_ok=True)
        manifest = pool_manifest(args, run.pool_record)
        manifest.update(num_shards=None, active_shard_indices=None, early_stop={
            **run.early_stop, "sample": sample.root.name, "sampling_seed": sample.seed,
            "shards": "one question each: the questions every earlier sample answered wrong"})
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sample.args = args
    return args


def add_early_stop_unit(run: Run, sample: Sample, questions, speculative: bool = False) -> Unit:
    shard, sample.next_shard = sample.next_shard, sample.next_shard + 1
    shard_root = sample.root / f"shard_{shard}"
    unit = Unit(sample, shard, shard_root / "config.json", shard_root / f"{run.task}.checkpoint.jsonl",
                frozenset(questions), speculative=speculative)
    write_early_stop_config(run, unit)
    sample.units.append(unit)
    sample.unit_ids.update(questions)
    return unit


def extend_early_stop(run: Run, question: str) -> None:
    """Queue the next sample of a question that every sample so far answered wrong: into a pending unit of that
    sample with room (never started), else into a new one."""
    scores = run.scores.get(question, [])  # none yet: sample_0 of a run that decodes it ("decode_sample_0")
    if any(scores) or len(scores) >= len(run.samples):
        return
    sample = run.samples[len(scores)]
    if question in sample.unit_ids:
        return
    room = [u for u in sample.units if u.state == "pending" and u.attempts == 0 and not u.error_retries
            and len(u.expected_ids) < run.group]
    if room:
        unit = room[-1]
        unit.expected_ids = unit.expected_ids | {question}
        sample.unit_ids.add(question)
        write_early_stop_config(run, unit)
    else:
        add_early_stop_unit(run, sample, [question])


def record_early_stop_unit(run: Run, unit: Unit) -> list:
    """Score a finished unit, queue the next sample of its wrong questions and drop the samples past a right
    one; returns the dropped units."""
    j = run.samples.index(unit.sample)
    rows = {row["idx"]: row for row in sharded.read_shard_results(unit.checkpoint, run.task)
            if row["idx"] in unit.expected_ids}
    dropped = []
    for question, correct in score_rows(run, list(rows.values())).items():
        note_score(run, question, j, correct)
        dropped += settle_question(run, question)
    return dropped


def prepare_early_stop(run: Run) -> None:
    """Rebuild the samples of an early-stop run from disk and queue what is left."""
    from tool_server.tf_eval.tasks import get_task_functions

    spec = run.early_stop
    if "--do-sample" not in run.options:
        raise ValueError(f"{run.name}: early stopping draws new samples, it needs a sampled protocol (--do-sample)")
    pass_dir = Path(spec["pass_dir"]).resolve()
    seed0 = int(spec["seed0"])
    probe = sharded.parse_args(run.options + ["--output-root", str(pass_dir), "--sampling-seed", str(seed0)])
    if probe.retry_routes:
        raise ValueError(f"{run.name}: early stopping does not support --retry-routes")
    run.task = pool_task(probe)
    run.group = max(1, int(probe.batch_size)) if getattr(probe, "batched_generation", False) else 1
    # 2026-10-27: PASSK_UNIT_BATCHES=F makes a unit F batches of questions. The worker refills its batch as
    # questions end, so a batch is no longer left with the few multi-round questions of its unit (FL: 10-25 of 48
    # after the first round, the GPU at about half power).
    run.group *= max(1, int(os.environ.get("PASSK_UNIT_BATCHES", "1")))
    meta = sharded.select_meta_data(get_task_functions(run.task)["load_data_function"](), probe.max_samples, None)
    run.order = [item["idx"] for item in meta]
    run.meta_by_id = {item["idx"]: item for item in meta}
    run.samples = [Sample(run, pass_dir / f"sample_{j}", seed0 + j, None) for j in range(int(spec["k"]))]
    if not (run.samples[0].root / "summary.json").is_file() and not spec.get("decode_sample_0"):
        raise ValueError(f"{run.samples[0].root} is not a merged sample; early stopping starts from it")
    scored_units = []
    for j, sample in enumerate(run.samples):
        if (sample.root / "summary.json").is_file():
            sample.merge = "merged"
            metrics = json.loads((sample.root / "metrics.jsonl").read_text().split("\n", 1)[0])
            for log in metrics["compare_logs"]:
                note_score(run, log["idx"], j, score_of(run, log))
                sample.unit_ids.add(log["idx"])
            if j == 0 and sample.unit_ids != set(run.order):
                raise ValueError(f"{sample.root} does not hold every question of {run.task}")
            continue
        if not sample.root.is_dir():
            continue
        early_stop_args(run, sample)
        shards = sorted((int(p.name.split("_")[1]), p) for p in sample.root.glob("shard_*") if p.is_dir())
        # dropped_shard_<j>_<ns> keeps its number taken, so a new shard never reuses it
        used = [shard for shard, _ in shards] + [int(p.name.split("_")[2]) for p in sample.root.glob("dropped_shard_*")]
        used += [int(p.name.split("_")[2]) for p in sample.root.glob("regrouped_shard_*")]
        sample.next_shard = max(used) + 1 if used else 0
        for shard, shard_root in shards:
            if not (shard_root / "config.json").is_file():
                continue
            questions = json.loads((shard_root / "config.json").read_text())["pool_sample_ids"]
            if (os.environ.get("PASSK_UNIT_BATCHES") and len(questions) < run.group
                    and not (shard_root / f"{run.task}.checkpoint.jsonl").exists()):
                # 2026-10-27: a unit an earlier pool queued but never started (no rows) is set aside as
                # regrouped_shard_<n>; its questions are queued again below into units of this pool's size.
                shard_root.rename(sample.root / f"regrouped_shard_{shard}")
                continue
            unit = Unit(sample, shard, shard_root / "config.json",
                        shard_root / f"{run.task}.checkpoint.jsonl", frozenset(questions))
            sample.units.append(unit)
            sample.unit_ids.update(questions)
            if unit.remaining() == 0:
                unit.state = "done"
                scored_units.append(unit)
            else:
                # 2026-10-26: a unit left open by an earlier pool (another job, code snapshot or controller port)
                # gets this pool's config; a resident worker rejects a unit configured for another tool service,
                # and two such rejections disable its GPU. Its rows so far are kept (resume_from_ckpt).
                # 2026-10-27: GENERATION_ERROR rows of a unit stopped mid-run (an out-of-memory worker whose
                # decoder then had no free slot) are set aside too, so the rerun decodes them instead of keeping them.
                take_generation_errors(unit, {"resumed_open_unit": True})
                write_early_stop_config(run, unit)
    for unit in scored_units:  # in sample order
        j = run.samples.index(unit.sample)
        rows = [row for row in sharded.read_shard_results(unit.checkpoint, run.task) if row["idx"] in unit.expected_ids]
        for question, correct in score_rows(run, rows).items():
            note_score(run, question, j, correct)
    for question in run.order:  # nothing runs yet: samples past a right one go now
        settle_question(run, question)


def merge_early_stop_sample(sample: Sample) -> dict:
    """Merge one early-stop sample over its questions (dataset order), as merge_sample does."""
    from tool_server.tf_eval.tasks import get_task_functions
    from tool_server.tf_eval.utils.utils import remove_non_serializable

    run = sample.run
    ids = [question for question in run.order if question in sample.unit_ids]
    records, owner = {}, {}
    for unit in sample.units:
        for row in sharded.read_shard_results(unit.checkpoint, run.task):
            question = row["idx"]
            if question not in unit.expected_ids or owner.get(question, unit.shard) != unit.shard:
                raise RuntimeError(f"{unit.checkpoint}: question {question} does not belong to this shard")
            owner[question], records[question] = unit.shard, row
    missing = [question for question in ids if question not in records]
    if missing:
        raise RuntimeError(f"{sample.root}: no result for {missing[:10]}")
    ordered = [records[question] for question in ids]
    metrics = get_task_functions(run.task)["evaluate_function"](
        results=ordered, meta_data=[run.meta_by_id[question] for question in ids])
    metrics.update(task_name=run.task, model_name="thinkmorph_bagel")
    metrics = remove_non_serializable(metrics)
    with (sample.root / f"{run.task}.checkpoint.jsonl").open("w", encoding="utf-8") as handle:
        for result in ordered:
            handle.write(json.dumps({"task_name": run.task, "model_name": "thinkmorph_bagel", "results": result},
                                    ensure_ascii=False) + "\n")
    metrics_path = sample.root / "metrics.jsonl"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False) + "\n", encoding="utf-8")
    ids_path = sample.root.parent / f"{sample.root.name}_ids.txt"
    if ids_path.is_file() and ids_path.read_text().strip() != ",".join(ids):
        raise RuntimeError(f"{ids_path} lists other questions than {sample.root} holds")
    ids_path.write_text(",".join(ids) + "\n")
    summary = json.loads((sample.root / "run_manifest.json").read_text())
    summary.update(num_shards=len(sample.units), requested_sample_ids=ids, metrics_path=str(metrics_path),
                   metrics=[metrics])
    (sample.root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    return metrics


class Pool:
    def __init__(self, runs, options):
        self.runs = runs
        self.options = options
        self.slots = [
            Slot(gpu, index) for index in range(options.workers_per_gpu) for gpu in options.gpus
            if index == 0 or gpu not in options.single_worker_gpus
        ]
        self.selector = selectors.DefaultSelector()
        self.merges = ThreadPoolExecutor(max_workers=1)
        self.pending_merges = {}
        self.events = (options.log_dir / f"{options.job_tag}-pool-events.jsonl").open("a", encoding="utf-8")
        self.last_progress = 0.0
        self.retry_phase = False

    # ---- bookkeeping -------------------------------------------------
    def event(self, name, **fields):
        record = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "event": name, **fields}
        self.events.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.events.flush()

    def say(self, text):
        print(f"[pool {datetime.now():%H:%M:%S}] {text}", flush=True)

    def workers(self, run=None):
        return [
            s.worker for s in self.slots
            if s.worker is not None and s.worker.state in ("loading", "idle", "busy")
            and (run is None or s.worker.run is run)
        ]

    def alone(self, worker: Worker) -> bool:
        """No other worker process holds memory on this worker's GPU."""
        return not any(s.worker is not None and s.worker is not worker for s in self.slots if s.gpu == worker.slot.gpu)

    def target_run(self, exclude=None):
        """The run a free slot should load, or None when no reload pays off."""
        best, best_seconds = None, 0.0
        for run in self.runs:
            if run is exclude or not run.units("pending"):
                continue
            # Slots already switching to this run count as its workers.
            live = len(self.workers(run)) + sum(s.next_run is run for s in self.slots)
            if live == 0:
                return run
            seconds = run.pending_seconds() / live
            if seconds > self.options.load_seconds and seconds > best_seconds:
                best, best_seconds = run, seconds
        return best

    def spare_run(self, exclude=None):
        """For a slot with nothing else to do: the speculating run with the most open questions per worker,
        if it has more open questions than workers."""
        best, best_share = None, 0.0
        for run in self.runs:
            if run is exclude or not run.speculate or not run.units("pending", "running", "done"):
                continue
            live = len(self.workers(run)) + sum(s.next_run is run for s in self.slots)
            questions = open_questions(run) + len(run.units("pending"))
            if questions > live and questions / (live + 1) > best_share:
                best, best_share = run, questions / (live + 1)
        return best

    def has_work(self, run: Run) -> bool:
        return bool(run.units("pending")) or speculative_questions(run) is not None

    # ---- workers -----------------------------------------------------
    def spawn(self, slot: Slot, run: Run) -> None:
        unit = (run.units("pending") or run.units("running", "done"))[0]
        read_fd, write_fd = os.pipe()
        log_path = self.options.log_dir / f"{self.options.job_tag}-{slot.label}.out"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = slot.gpu
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONPATH"] = ":".join(
            [str(ADA_ROOT), str(ADA_ROOT / "tool_server"), str(THINKMORPH_ROOT), env.get("PYTHONPATH", "")]
        ).rstrip(":")
        env["ADAEVAL_DIAGNOSTIC_DIR"] = str(
            self.options.log_dir / f"{self.options.job_tag}-diagnostics" / f"{slot.label}-{int(time.time())}"
        )
        command = [
            self.options.python_bin, "-u", str(DIAG_SCRIPT), "bootstrap", "--label", slot.label,
            "--script", str(self.options.worker_script), "--",
            "--config", str(unit.config), "--reply-fd", str(write_fd),
        ]
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"=== {datetime.now().isoformat(timespec='seconds')} {slot.label} loads {run.name} ===\n")
            log.flush()
            process = subprocess.Popen(
                command, cwd=REPO_ROOT, env=env, stdin=subprocess.PIPE,
                stdout=log, stderr=subprocess.STDOUT, pass_fds=(write_fd,),
            )
        os.close(write_fd)
        os.set_blocking(read_fd, False)
        worker = Worker(slot, run, process, read_fd, log_path, time.monotonic())
        slot.worker = worker
        self.selector.register(read_fd, selectors.EVENT_READ, worker)
        self.event("spawn", slot=slot.label, run=run.name, pid=process.pid)
        self.say(f"{slot.label}: loading {run.name} (pid {process.pid})")

    def command(self, worker: Worker, message: dict) -> bool:
        try:
            worker.process.stdin.write((json.dumps(message) + "\n").encode())
            worker.process.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def assign(self, worker: Worker) -> None:
        if worker.slot.disabled:
            worker.slot.next_run = None
            self.retire(worker)
            return
        pending = worker.run.units("pending")
        if pending:
            allowed = [u for u in pending if not u.exclusive or self.alone(worker)]
            if not allowed:
                worker.state = "idle"  # an exclusive unit waits until the GPU is free
                return
            # 2026-10-26: a unit under half a batch (the late samples of an early-stopping run) runs the GPU at a
            # fraction of its power; when another run has more pending units of at least half a batch than workers
            # (its own and those switching to it), load that one and let the small unit keep filling with newly
            # missed questions until a worker takes it. Only towards large units, so two runs with small units
            # never trade workers back and forth.
            group = getattr(worker.run, "group", 1)
            if group > 1 and max(len(u.expected_ids) for u in allowed) * 2 < group:
                def spare_large(r):
                    large = sum(1 for u in r.units("pending") if len(u.expected_ids) * 2 >= group)
                    return large - len(self.workers(r)) - sum(s.next_run is r for s in self.slots)
                fresh = sorted((r for r in self.runs if r is not worker.run and spare_large(r) > 0),
                               key=spare_large, reverse=True)
                if fresh:
                    self.event("switch_from_small_unit", slot=worker.slot.label, run=worker.run.name,
                               questions=max(len(u.expected_ids) for u in allowed), to=fresh[0].name)
                    worker.slot.next_run = fresh[0]
                    self.retire(worker)
                    return
            self.start(worker, allowed[0])
            return
        next_run = self.target_run(exclude=worker.run)
        if next_run is None:
            spec = speculative_questions(worker.run)
            if spec is not None:
                questions, j = spec
                run = worker.run
                unit = add_early_stop_unit(run, run.samples[j], questions, speculative=True)
                run.speculated += len(questions)
                self.event("speculate", slot=worker.slot.label, run=run.name, questions=questions,
                           sample=run.samples[j].root.name,
                           scored=[len(run.scores.get(q, [])) for q in questions])
                self.start(worker, unit)
                return
            next_run = self.spare_run(exclude=worker.run)
        if next_run is None and worker.run.early_stop and worker.run.units("running"):
            # Its run's running questions queue their next samples; reloading would cost more than waiting.
            worker.state = "idle"
            return
        worker.slot.next_run = next_run
        self.retire(worker)

    def start(self, worker: Worker, unit: Unit) -> None:
        unit.state, unit.started = "running", time.monotonic()
        unit.attempts += 1
        worker.unit, worker.state = unit, "busy"
        try:
            worker.log_offset = worker.log_path.stat().st_size
        except OSError:
            worker.log_offset = 0
        if not self.command(worker, {"unit": str(unit.config)}):
            self.kill(worker, "stdin closed")

    def discard(self, unit: Unit, reason: str) -> None:
        """A dropped unit ended (or its worker did): its rows are not used."""
        remove_unit(unit.sample.run, unit)
        self.event("dropped", run=unit.sample.run.name, sample=str(unit.sample.root), shard=unit.shard,
                   questions=sorted(unit.expected_ids), reason=reason)
        self.maybe_merge_run(unit.sample.run)

    def note_dropped(self, run: Run, dropped: list) -> None:
        for unit in dropped:
            if unit.state == "dropped":
                self.event("dropped", run=run.name, sample=str(unit.sample.root), shard=unit.shard,
                           questions=sorted(unit.expected_ids), reason="an earlier sample is right")

    def retire(self, worker: Worker) -> None:
        worker.state = "exiting"
        if not self.command(worker, {"exit": True}):
            self.kill(worker, "stdin closed")
        self.event("retire", slot=worker.slot.label, run=worker.run.name,
                   next_run=worker.slot.next_run.name if worker.slot.next_run else None)

    def kill(self, worker: Worker, reason: str) -> None:
        self.say(f"{worker.slot.label}: stopping worker ({reason})")
        self.event("kill", slot=worker.slot.label, reason=reason)
        if worker.process.poll() is None:
            worker.process.terminate()

    def on_message(self, worker: Worker, message: dict) -> None:
        if message.get("event") == "ready":
            seconds = round(time.monotonic() - worker.spawned, 1)
            self.event("ready", slot=worker.slot.label, run=worker.run.name, load_seconds=seconds)
            self.say(f"{worker.slot.label}: {worker.run.name} loaded in {seconds:.0f}s")
            worker.state = "idle"
            self.assign(worker)
        elif message.get("event") == "done":
            unit = worker.unit
            if unit is None or message.get("unit") != str(unit.config):
                self.kill(worker, f"unexpected reply {message}")
                return
            worker.unit, worker.state = None, "idle"
            if unit.dropped:
                self.discard(unit, "an earlier sample is right")
                self.assign(worker)
                return
            if unit.sample.run.early_stop:
                settle_ended_unit(unit.sample.run, unit)
            missing = unit.remaining()
            self.event("unit_done", slot=worker.slot.label, run=unit.sample.run.name,
                       sample=unit.sample.root.name, shard=unit.shard,
                       questions=len(unit.expected_ids), seconds=message.get("seconds"), missing=missing)
            if missing:
                self.requeue(unit, f"{missing} questions have no checkpoint row")
            else:
                self.finish_unit(worker, unit)
            self.assign(worker)

    def logged_out_of_memory(self, worker: Worker) -> bool:
        try:
            with worker.log_path.open("rb") as handle:
                handle.seek(worker.log_offset)
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            return False
        return any(marker in text for marker in OUT_OF_MEMORY)

    def note_out_of_memory(self, worker: Worker, unit: Unit) -> bool:
        oom = self.logged_out_of_memory(worker)
        if oom:
            self.event("out_of_memory", slot=worker.slot.label, sample=str(unit.sample.root), shard=unit.shard)
            for slot in self.slots:
                if slot.gpu == worker.slot.gpu and slot is not worker.slot and not slot.disabled:
                    slot.disabled = True
                    self.say(f"{slot.label}: retired after an out-of-memory error on GPU {slot.gpu}")
                    if slot.worker is not None and slot.worker.state == "idle":
                        self.retire(slot.worker)
        return oom

    def finish_early_stop_unit(self, worker: Worker, unit: Unit) -> None:
        oom = self.note_out_of_memory(worker, unit)
        if unit.error_retries == 0:
            errors = take_generation_errors(unit, {
                "job_tag": self.options.job_tag, "slot": worker.slot.label,
                "out_of_memory_logged": oom, "unit_attempt": unit.attempts,
            })
            if errors:
                unit.error_retries += 1
                unit.state = "pending"  # once more on any worker, with the same streams
                self.say(f"{unit.sample.run.name}/{unit.sample.root.name}/shard_{unit.shard}: "
                         f"GENERATION_ERROR set aside, evaluated once more" + (" (out of memory logged)" if oom else ""))
                self.event("generation_errors", sample=str(unit.sample.root), shard=unit.shard,
                           rows=errors, out_of_memory=oom)
                return
        unit.state = "done"
        try:
            self.note_dropped(unit.sample.run, record_early_stop_unit(unit.sample.run, unit))
        except Exception as error:  # a scoring failure must not stop the other runs
            unit.state = "failed"
            self.say(f"scoring {unit.checkpoint} FAILED: {type(error).__name__}: {error}")
            self.event("score_failed", sample=str(unit.sample.root), shard=unit.shard, error=repr(error))
            return
        self.maybe_merge_run(unit.sample.run)

    def finish_unit(self, worker: Worker, unit: Unit) -> None:
        if unit.sample.run.early_stop:
            self.finish_early_stop_unit(worker, unit)
            return
        oom = self.note_out_of_memory(worker, unit)
        if unit.error_retries == 0:
            errors = take_generation_errors(unit, {
                "job_tag": self.options.job_tag, "slot": worker.slot.label,
                "out_of_memory_logged": oom, "unit_attempt": unit.attempts,
            })
            if errors:
                unit.error_retries += 1
                unit.state = "retry"
                self.say(f"{unit.sample.run.name}/{unit.sample.root.name}/shard_{unit.shard}: "
                         f"{errors} GENERATION_ERROR rows set aside for a retry on a free GPU"
                         + (" (out of memory logged)" if oom else ""))
                self.event("generation_errors", sample=str(unit.sample.root), shard=unit.shard,
                           rows=errors, out_of_memory=oom)
                return
        else:
            kept = sum(
                is_generation_error(json.loads(line)["results"].get("results", {}))
                for line in unit.checkpoint.read_text(encoding="utf-8").split("\n") if line.strip()
            )
            if kept:
                self.say(f"{unit.sample.run.name}/{unit.sample.root.name}/shard_{unit.shard}: "
                         f"{kept} GENERATION_ERROR rows persist on a free GPU and are kept")
                self.event("generation_errors_kept", sample=str(unit.sample.root), shard=unit.shard, rows=kept)
        unit.state = "done"
        self.maybe_merge(unit.sample)

    def start_retry_phase(self) -> None:
        """Once everything else is done, rerun failed questions one worker per GPU."""
        if any(r.units("pending", "running") for r in self.runs):
            return
        retry = [u for r in self.runs for u in r.units("retry")]
        if not retry:
            return
        if not self.retry_phase:
            self.retry_phase = True
            self.say(f"retry phase: {len(retry)} units with GENERATION_ERROR rows, one worker per GPU")
            self.event("retry_phase", units=len(retry))
            for slot in self.slots:
                if slot.index > 0 and not slot.disabled:
                    slot.disabled = True
                    if slot.worker is not None and slot.worker.state == "idle":
                        self.retire(slot.worker)
        for unit in retry:
            unit.state, unit.exclusive = "pending", True

    def requeue(self, unit: Unit, reason: str) -> None:
        if unit.dropped:
            self.discard(unit, f"an earlier sample is right ({reason})")
            return
        if unit.sample.run.early_stop:
            settle_ended_unit(unit.sample.run, unit)
        if unit.attempts >= self.options.unit_attempts:
            unit.state = "failed"
            self.say(f"unit {unit.sample.root.name}/shard_{unit.shard} FAILED: {reason}")
        else:
            unit.state = "pending"
            self.say(f"unit {unit.sample.root.name}/shard_{unit.shard} re-queued: {reason}")
        self.event("unit_requeued", sample=str(unit.sample.root), shard=unit.shard,
                   reason=reason, state=unit.state)

    def on_exit(self, worker: Worker) -> None:
        self.selector.unregister(worker.reply_fd)
        os.close(worker.reply_fd)
        code = worker.process.wait()
        slot = worker.slot
        planned = worker.state == "exiting" and code == 0
        worker.state = "exited"
        slot.worker = None
        self.event("exit", slot=slot.label, run=worker.run.name, code=code, planned=planned)
        if not planned:
            slot.failures += 1
            with worker.log_path.open(errors="replace") as handle:
                tail = "".join(deque(handle, maxlen=40))
            self.say(f"{slot.label}: worker exited with {code}; last log lines:\n{tail}")
            if worker.unit is not None:
                self.requeue(worker.unit, f"worker exited with {code}")
            if slot.failures >= self.options.slot_failures:
                slot.disabled = True
                self.say(f"{slot.label}: disabled after {slot.failures} failures")
                slot.next_run = None
                return
            slot.next_run = slot.next_run or self.target_run() or self.spare_run()
        if slot.next_run is not None:
            run, slot.next_run = slot.next_run, None
            if self.has_work(run):
                self.spawn(slot, run)

    # ---- merging -----------------------------------------------------
    def maybe_merge(self, sample: Sample) -> None:
        if sample.run.early_stop:
            self.maybe_merge_run(sample.run)
            return
        if sample.merge != "waiting" or any(u.state != "done" for u in sample.units):
            return
        sample.merge = "merging"
        self.pending_merges[sample] = self.merges.submit(merge_sample, sample)

    def maybe_merge_run(self, run: Run) -> None:
        """Merge, or close as empty, every early-stop sample no question can still reach: a sample grows only
        when a unit of the one before it is scored, so a sample whose units and earlier samples' units are all
        done is final."""
        for sample in run.samples:
            if any(u.state != "done" for u in sample.units):
                return
            if sample.merge != "waiting":
                continue
            if not sample.units:
                sample.merge = "empty"
                self.say(f"{run.name}/{sample.root.name}: no question left; not evaluated")
                self.event("sample_empty", sample=str(sample.root))
                continue
            sample.merge = "merging"
            self.pending_merges[sample] = self.merges.submit(merge_early_stop_sample, sample)

    def collect_merges(self) -> None:
        for sample, future in list(self.pending_merges.items()):
            if not future.done():
                continue
            del self.pending_merges[sample]
            try:
                metrics = future.result()
            except Exception as error:  # a merge failure must not stop the other samples
                sample.merge = "failed"
                self.say(f"merge of {sample.root} FAILED: {type(error).__name__}: {error}")
                self.event("merge_failed", sample=str(sample.root), error=repr(error))
            else:
                sample.merge = "merged"
                accuracy = metrics.get("overall_accuracy")
                strict = metrics.get("strict_overall_accuracy")
                self.say(f"{sample.run.name}/{sample.root.name}: merged, official accuracy {accuracy:.4f}"
                         + ("" if strict is None else f", strict {strict:.4f}"))
                self.event("merged", sample=str(sample.root), accuracy=accuracy, strict_accuracy=strict)

    # ---- main loop ---------------------------------------------------
    def progress(self, force=False) -> None:
        now = time.monotonic()
        if not force and now - self.last_progress < self.options.progress_interval:
            return
        self.last_progress = now
        for run in self.runs:
            done = run.units("done")
            early = ""
            if run.early_stop:
                solved = sum(any(scores) for scores in run.scores.values())
                early = (f"; solved {solved}/{len(run.order)}, questions per sample "
                         + "/".join(str(len(s.unit_ids)) for s in run.samples))
                if run.speculate:
                    early += f", speculative units {run.speculated} (dropped {run.dropped})"
            self.say(
                f"{run.name}: units done {len(done)} running {len(run.units('running'))} "
                f"pending {len(run.units('pending'))} retry {len(run.units('retry'))} "
                f"failed {len(run.units('failed'))}; "
                f"samples merged {sum(s.merge == 'merged' for s in run.samples)}/{len(run.samples)}; "
                f"workers {len(self.workers(run))}{early}"
            )

    def check_workers(self) -> None:
        now = time.monotonic()
        for slot in self.slots:
            worker = slot.worker
            if worker is None:
                if not slot.disabled and slot.next_run is None:
                    run = self.target_run() or self.spare_run()
                    if run is not None:
                        self.spawn(slot, run)
                continue
            if worker.state == "idle":
                self.assign(worker)
            if worker.state == "busy" and now - worker.unit.started > self.unit_timeout(worker.unit):
                self.kill(worker, f"unit exceeded {self.unit_timeout(worker.unit) / 60:.0f} min")
            if worker.process.poll() is not None and worker.reply_fd in self.selector.get_map():
                self.drain(worker)
                if worker.state != "exited":
                    self.on_exit(worker)

    def unit_timeout(self, unit: Unit) -> float:
        """Seconds one attempt may take: the floor, or four times the plan."""
        planned = len(unit.expected_ids) * unit.sample.run.seconds_per_question
        return max(self.options.unit_timeout * 60, 4 * planned)

    def drain(self, worker: Worker) -> bool:
        """Read replies; return False at end of file."""
        while True:
            try:
                chunk = os.read(worker.reply_fd, 65536)
            except BlockingIOError:
                return True
            if not chunk:
                return False
            worker.buffer += chunk
            while b"\n" in worker.buffer:
                line, worker.buffer = worker.buffer.split(b"\n", 1)
                if line.strip():
                    self.on_message(worker, json.loads(line))

    def finished(self) -> bool:
        busy = any(r.units("pending", "running", "retry") for r in self.runs)
        return not busy and not self.pending_merges

    def run(self) -> int:
        # Samples whose units all finished before an interruption still need merging.
        for run in self.runs:
            if run.early_stop:
                self.maybe_merge_run(run)
                continue
            for sample in run.samples:
                if sample.args is not None:
                    self.maybe_merge(sample)
        self.distribute()
        while True:
            self.start_retry_phase()
            if self.finished():
                break
            if not self.workers() and not any(s.worker for s in self.slots):
                if all(s.disabled for s in self.slots) or not any(r.units("pending") for r in self.runs):
                    break
            for key, _ in self.selector.select(timeout=5):
                worker = key.data
                if not self.drain(worker) and worker.state != "exited":
                    self.on_exit(worker)
            self.check_workers()
            self.collect_merges()
            self.progress()
        self.shutdown()
        self.merges.shutdown(wait=True)
        self.collect_merges()
        self.progress(force=True)
        incomplete = [s for r in self.runs for s in r.samples if s.merge not in ("merged", "empty")]
        for sample in incomplete:
            self.say(f"NOT FINISHED: {sample.root} ({sample.merge})")
        self.event("finished", incomplete=[str(s.root) for s in incomplete])
        return 1 if incomplete else 0

    def distribute(self) -> None:
        """Give each run a share of the slots proportional to its pending work."""
        active = [r for r in self.runs if r.units("pending")]
        if not active:
            return
        counts = {run: 1 for run in active[: len(self.slots)]}
        for _ in range(len(self.slots) - len(counts)):
            open_runs = [r for r in counts if counts[r] < len(r.units("pending"))]
            if not open_runs:
                break
            run = max(open_runs, key=lambda r: r.pending_seconds() / counts[r])
            counts[run] += 1
        order = sorted(counts, key=lambda r: counts[r])
        slots = iter(self.slots)
        for run in order:
            for _ in range(counts[run]):
                self.spawn(next(slots), run)
        self.say("initial slots: " + ", ".join(f"{r.name}={counts[r]}" for r in order))

    def shutdown(self) -> None:
        live = [s.worker for s in self.slots if s.worker is not None and s.worker.state != "exited"]
        for worker in live:
            if worker.state in ("idle", "loading", "busy"):
                worker.state = "exiting"
                if not self.command(worker, {"exit": True}):
                    worker.process.terminate()
        deadline = time.monotonic() + 60
        for worker in live:
            try:
                worker.process.wait(timeout=max(1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                worker.process.kill()
                worker.process.wait()

    def terminate(self) -> None:
        for slot in self.slots:
            if slot.worker is not None and slot.worker.process.poll() is None:
                slot.worker.process.terminate()
        deadline = time.monotonic() + 15
        for slot in self.slots:
            if slot.worker is not None:
                try:
                    slot.worker.process.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    slot.worker.process.kill()


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("usage: run_adaeval_vstar_pool.py [pool options] -- <runner options>")
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--gpus", type=sharded.parse_csv, required=True)
    parser.add_argument("--workers-per-gpu", type=int, default=2)
    parser.add_argument("--single-worker-gpus", type=sharded.parse_csv, default=[],
                        help="GPUs that host one worker only, e.g. the one serving the Point backend.")
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--job-tag", required=True)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--worker-script", type=Path, default=WORKER_SCRIPT)
    parser.add_argument("--load-seconds", type=float, default=300,
                        help="Reload cost; a free worker switches checkpoint only if the "
                             "other checkpoint has more work left per worker than this.")
    parser.add_argument("--unit-timeout", type=float, default=90,
                        help="Minimum minutes per unit attempt; a unit may take four times its planned time.")
    parser.add_argument("--unit-attempts", type=int, default=2)
    parser.add_argument("--slot-failures", type=int, default=2)
    parser.add_argument("--progress-interval", type=float, default=120)
    options = parser.parse_args(argv[:split])
    options.runner_options = argv[split + 1:]
    if options.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be positive")
    if not set(options.single_worker_gpus) <= set(options.gpus):
        parser.error("--single-worker-gpus must name GPUs of --gpus")
    options.log_dir.mkdir(parents=True, exist_ok=True)
    return options


def handle_sigterm(signum, frame):
    del signum, frame
    raise SystemExit(143)


def main(argv=None) -> int:
    options = parse_args(argv)
    plan = json.loads(options.plan.read_text())
    from scripts.adaeval_pool_worker import cache_task_data

    cache_task_data()
    runner = sharded.parse_args(options.runner_options + ["--output-root", str(options.log_dir)]
                                + seed_option(options.runner_options, 0))
    manager = sharded.validate_tool_manager(
        runner.tool_selection, controller_addr=runner.controller_addr,
        required_online_tools=runner.required_online_tools,
    )
    print(f"Tool preflight passed: {','.join(runner.tool_selection)}; online={manager.available_online_tools}", flush=True)
    pool_record = {
        "job_tag": options.job_tag,
        "workers_per_gpu": options.workers_per_gpu,
        "single_worker_gpus": options.single_worker_gpus,
        "unit_seconds": plan.get("unit_seconds", 240),
        "plan": str(options.plan),
    }
    runs = prepare(plan, options.runner_options, pool_record)
    for run in runs:
        units = run.units("pending", "done")
        print(
            f"{run.name}: {len(run.samples)} samples, {len(run.units('pending'))} of {len(units)} "
            f"units to run, {run.seconds_per_question:g} s/question planned",
            flush=True,
        )
    pool = Pool(runs, options)
    signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        return pool.run()
    except BaseException:
        pool.terminate()
        raise


if __name__ == "__main__":
    sys.exit(main())
