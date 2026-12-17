#!/usr/bin/env python3
"""Observability for AdaEval startup; does not fix or bypass readiness failures.

The bootstrap imports only stdlib before entering the original module. The
probe is ONE original requests-based attempt; the shell retains retry counts,
sleep intervals, HTTP timeouts and proxy behavior.
"""

import argparse
import datetime as dt
import faulthandler
import importlib.metadata
import json
import os
from pathlib import Path
import re
import runpy
import signal
import socket
import subprocess
import sys
import time
import traceback


# /proc states a process cannot leave on its own timescale: uninterruptible
# sleep, stopped, and traced.  `R` (running) and `S` (interruptible sleep) mean
# the target is working or waiting normally, and an all-threads dump walks the
# frames of threads that keep running while it reads them -- that race can
# segfault the target (CPython #116008).  Only a stuck process is worth that
# risk, so `snapshot` never aims SIGUSR1 at an `R`/`S` sibling: on 2026-08-31
# one shard's SIGSEGV would otherwise have fanned the same dump out to the
# healthy shard still producing results.  For a process hung in `S`, sample it
# from outside (py-spy, /proc/<pid>/stack) instead.
STUCK_STATES = frozenset({"D", "T", "t"})


def redact(value):
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [redact(v) for v in value]
    if isinstance(value, str):
        value = re.sub(r"(https?://)[^\s/@]+@", r"\1<credentials>@", value)
        value = re.sub(r"(https?://[^\s?'\"]+)\?[^\s'\"]+", r"\1?<query-redacted>", value)
        value = re.sub(r"(?i)(Bearer\s+)\S+", r"\1<redacted>", value)
    return value


def root():
    path = Path(os.environ["ADAEVAL_DIAGNOSTIC_DIR"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def save(name, value):
    path = root() / name
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(redact(value), ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def emit(stage, event, **fields):
    record = redact({
        "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "monotonic_seconds": time.monotonic(), "pid": os.getpid(),
        "stage": stage, "event": event, **fields,
    })
    line = json.dumps(record, ensure_ascii=False)
    # Bypass the worker's stdout/stderr logger redirection.
    print("[ADAEVAL_DIAG] " + line, file=sys.__stderr__, flush=True)
    descriptor = os.open(root() / "events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, (line + "\n").encode())
    finally:
        os.close(descriptor)
    return record


def capture(command, timeout=3):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return {"exit_code": result.returncode, "stdout": result.stdout[-16000:],
                "stderr": result.stderr[-2000:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def process_state(pid):
    if not isinstance(pid, int) or pid <= 0:
        raise ValueError("process PID must be a positive integer")
    result = {"pid": pid}
    try:
        os.kill(pid, 0)
        result["exists"] = True
    except ProcessLookupError:
        result["exists"] = False
        return result
    except PermissionError:
        result["exists"] = True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        result.update(state=stat[0], start_ticks=stat[19])
        result["wchan"] = Path(f"/proc/{pid}/wchan").read_text().strip()
        result["status"] = "\n".join(
            line for line in Path(f"/proc/{pid}/status").read_text().splitlines()
            if line.startswith(("State:", "VmRSS:", "VmSize:", "Threads:", "PPid:"))
        )
    except (OSError, IndexError) as exc:
        result["procfs_error"] = str(exc)
    return result


def init_manifest():
    allowed = ["SLURM_JOB_ID", "SLURMD_NODENAME", "CUDA_VISIBLE_DEVICES", "PYTHONPATH",
               "EVAL_MODE", "EVAL_CHECKPOINT", "EVAL_BASE_MODEL_PATH", "EVAL_POINT_MODEL_PATH",
               "EVAL_TOOL_PROMPT_PROTOCOL", "EVAL_CROP_COORDINATE_MODE",
               "EVAL_BATCH_SIZE", "EVAL_MAX_SAMPLES", "EVAL_CONTROLLER_READY_TIMEOUT",
               "EVAL_POINT_READY_TIMEOUT", "EVAL_READINESS_RESERVE",
               "EVAL_READINESS_FALLBACK", "CONTROLLER_ADDR", "POINT_WORKER_PORT"]
    versions = {}
    for package in ("requests", "torch", "transformers", "supervision", "scipy", "uvicorn", "fastapi"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    manifest = {
        "python": sys.executable, "python_version": sys.version, "hostname": socket.gethostname(),
        "cwd": os.getcwd(), "git_commit": capture(["git", "rev-parse", "HEAD"]),
        "git_dirty": capture(["git", "status", "--porcelain", "--untracked-files=no"]),
        "environment": {k: os.environ[k] for k in allowed if k in os.environ},
        "proxy_variables_present": [k for k in os.environ if k.lower() in
                                    ("http_proxy", "https_proxy", "all_proxy", "no_proxy")],
        "versions": versions, "limits": capture(["sh", "-c", "ulimit -a"]),
        # The effective deadline is derived when each stage starts and is
        # recorded in that stage's stage_started detail, not here.
        "policy": {"controller_gate": "wall_clock_deadline",
                   "point_gate": "wall_clock_deadline",
                   "deadline_default": "slurm_time_left_minus_reserve",
                   "readiness_reserve_seconds": os.environ.get("EVAL_READINESS_RESERVE", "300"),
                   "readiness_fallback_seconds": os.environ.get("EVAL_READINESS_FALLBACK", "86400"),
                   "controller_ready_timeout_override": os.environ.get("EVAL_CONTROLLER_READY_TIMEOUT", ""),
                   "point_ready_timeout_override": os.environ.get("EVAL_POINT_READY_TIMEOUT", ""),
                   "controller_sleep_seconds": 1, "point_sleep_seconds": 2,
                   "requests_trust_env": True, "automatic_proxy_bypass": False},
    }
    save("startup_manifest.json", manifest)
    emit("setup", "manifest_saved", path=str(root() / "startup_manifest.json"))


def bootstrap(label, module=None, script=None, arguments=(), stack_interval=0):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
        raise ValueError("invalid diagnostic label")
    started = time.monotonic()
    # Fatal-signal handler only: it runs after the process is already dying, so
    # it cannot race a healthy interpreter. This is the one dump that is free.
    faulthandler.enable(file=sys.__stderr__, all_threads=True)
    if hasattr(signal, "SIGUSR1"):
        # On-demand, last-resort stacks. `all_threads=True` walks the frames of
        # threads that keep running during the dump, so this carries the same
        # race as the periodic dump below (CPython #116008) and can itself
        # segfault the target. Only `snapshot()` fires it, and only after a
        # failure was already observed; do not aim it at a healthy process.
        faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
    if stack_interval > 0:
        # Opt-in only, and never for a run that must survive.
        # `dump_traceback_later` does not stop the world: a watchdog thread
        # walks every other thread's frame stack while those threads execute.
        # Under a hot model forward the frames churn faster than the dumper
        # reads them, so it prints impossible (file, line, function) triples
        # and then dereferences a freed code object -> SIGSEGV, with output cut
        # mid-`  File `. That killed the 2026-08-31 unified A10 run on its
        # third dump; see runs/adaeval_visual_search/
        # modal_unified_a10_rpc_crash_20260831/README.md. Use an out-of-process
        # sampler (py-spy, /proc/<pid>/stack) for live snapshots instead.
        faulthandler.dump_traceback_later(stack_interval, repeat=True, file=sys.__stderr__)
    save(f"{label}.bootstrap.json", {**process_state(os.getpid()), "label": label,
                                    "module": module, "script": script})
    emit(label, "python_started", python=sys.executable, module=module, script=script,
         stack_interval=stack_interval,
         note=("Periodic in-process stack dumps are disabled; they can segfault "
               "the interpreter they observe."
               if stack_interval <= 0 else
               "Periodic Timeout stack dumps are diagnostic snapshots, not "
               "failures, but they can segfault the process being observed."))
    sys.argv = [module or script, *arguments]
    try:
        if module:
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        else:
            sys.path.insert(0, str(Path(script).resolve().parent))
            runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        emit(label, "python_system_exit", exit_code=exc.code,
             elapsed_seconds=time.monotonic() - started)
        raise
    except BaseException as exc:
        emit(label, "python_exception", exception_type=type(exc).__name__,
             message=str(exc), traceback=traceback.format_exc(),
             elapsed_seconds=time.monotonic() - started)
        raise
    else:
        emit(label, "python_main_returned", elapsed_seconds=time.monotonic() - started)
    finally:
        faulthandler.cancel_dump_traceback_later()


def failure_category(exc):
    message = str(exc).lower()
    if "proxy" in type(exc).__name__.lower():
        return "proxy_error"
    if "connection refused" in message:
        return "connection_refused"
    if "timed out" in message or "timeout" in type(exc).__name__.lower():
        return "request_timeout"
    if "Point not registered" in str(exc):
        return "point_not_registered"
    if type(exc).__name__ == "HTTPError":
        return "http_status_error"
    return "probe_exception"


def probe(stage, address, attempt, service_pids=()):
    started = time.monotonic()
    step = "import_requests"
    emit(stage, "probe_started", attempt=attempt, address=address, step=step,
         service_processes=[process_state(pid) for pid in service_pids])
    try:
        import requests
        emit(stage, "requests_imported", attempt=attempt,
             elapsed_seconds=time.monotonic() - started)

        def post(endpoint, payload=None, timeout=2):
            nonlocal step
            step = endpoint.rsplit("/", 1)[-1]
            # Deliberately preserve requests' default proxy behavior and the
            # original HTTP timeouts. Do not silently retry without proxies.
            response = requests.post(endpoint, timeout=timeout, **({"json": payload} if payload else {}))
            emit(stage, "http_response", attempt=attempt, endpoint=endpoint,
                 http_status=response.status_code, elapsed_seconds=time.monotonic() - started)
            return response

        response = post(address + "/list_models")
        if stage == "controller":
            response.raise_for_status()  # Original controller readiness contract.
        else:
            models = response.json()["models"]
            if "Point" not in models:
                raise AssertionError(f"Point not registered; models={models!r}")
            worker = post(address + "/get_worker_address", {"model": "Point"}).json()["address"]
            post(worker + "/worker_get_status", timeout=5).raise_for_status()
        result = emit(stage, "probe_success", attempt=attempt,
                      elapsed_seconds=time.monotonic() - started)
        save(f"{stage}.last_probe.json", result)
        return 0
    except Exception as exc:
        result = emit(stage, "probe_failure", attempt=attempt, step=step,
                      category=failure_category(exc), exception_type=type(exc).__name__,
                      message=str(exc), traceback=traceback.format_exc(),
                      elapsed_seconds=time.monotonic() - started)
        save(f"{stage}.last_probe.json", result)
        return 1


def snapshot(stage, exit_code):
    events_path = root() / "events.jsonl"
    events = []
    if events_path.exists():
        for line in events_path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # A killed writer may leave a final partial line.
    processes = []
    for path in root().glob("*.bootstrap.json"):
        data = json.loads(path.read_text())
        current = process_state(data["pid"])
        current["label"] = data["label"]
        current["has_bootstrap_record"] = True
        current["same_process"] = bool(data.get("start_ticks") and
                                       data.get("start_ticks") == current.get("start_ticks"))
        processes.append(current)
    known_pids = {p["pid"] for p in processes}
    for event in events:
        pid = event.get("target_pid")
        if event["event"] == "child_launched" and pid and pid not in known_pids:
            processes.append({**process_state(pid), "label": event["stage"],
                              "has_bootstrap_record": False, "same_process": False})
            known_pids.add(pid)
    memory = {}
    for path in ("/sys/fs/cgroup/memory.events", "/sys/fs/cgroup/memory.current",
                 "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.failcnt"):
        try:
            memory[path] = Path(path).read_text()[:4000]
        except OSError as exc:
            memory[path] = str(exc)
    ports = []
    for value in (os.environ.get("CONTROLLER_ADDR", "").rsplit(":", 1)[-1],
                  os.environ.get("POINT_WORKER_PORT", "")):
        if value.isdigit():
            ports.append(int(value))
    listeners = {str(port): capture(["ss", "-ltnp", f"sport = :{port}"]) for port in ports}
    probes = {p.stem: json.loads(p.read_text()) for p in root().glob("*.last_probe.json")}
    exited_pids = {event["target_pid"] for event in events
                   if event["event"] == "child_exited" and event.get("target_pid")}
    for process in processes:
        state = process.get("state")
        if not process.get("exists"):
            skip = "process_gone"
        elif not process["same_process"]:
            skip = "pid_reused_or_no_bootstrap_record"
        elif process["pid"] in exited_pids:
            skip = "already_exited"
        elif state == "Z":
            skip = "zombie"
        elif state not in STUCK_STATES:
            # `R`/`S`: alive and possibly healthy. Dumping it can kill it.
            skip = f"state_{state or 'unknown'}_is_not_stuck"
        else:
            skip = None
        process["stack_request"] = ({"sent": False, "skipped_because": skip}
                                    if skip else {"sent": True, "state": state})
    result = {"stage": stage, "exit_code": exit_code, "processes": processes,
              "recent_events": events[-24:],
              "observed_child_exits": [e for e in events if e["event"] == "child_exited"],
              "last_probes": probes, "listening_ports": listeners, "cgroup_memory": memory,
              "gpu": capture(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv"]),
              "interpretation": "Evidence snapshot, not an automatic root-cause diagnosis; cleanup has not begun."}
    save("failure_summary.json", result)
    emit(stage, "failure_snapshot_saved", exit_code=exit_code,
         path=str(root() / "failure_summary.json"))
    for process in processes:
        if not process["stack_request"]["sent"]:
            emit(stage, "stack_request_skipped", target_pid=process["pid"],
                 label=process["label"],
                 reason=process["stack_request"]["skipped_because"])
            continue
        try:
            os.kill(process["pid"], signal.SIGUSR1)
            emit(stage, "stack_requested", target_pid=process["pid"],
                 label=process["label"], state=process.get("state"))
        except ProcessLookupError:
            # It exited between the state read and here; failure_summary.json
            # was already written, so correct the record in the event stream.
            emit(stage, "stack_request_skipped", target_pid=process["pid"],
                 label=process["label"], reason="process_gone")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    p = sub.add_parser("mark")
    p.add_argument("--stage", required=True)
    p.add_argument("--event", required=True)
    p.add_argument("--detail", default="")
    p.add_argument("--exit-code", type=int)
    p.add_argument("--target-pid", type=int)
    p.add_argument("--shell-seconds", type=int)
    p = sub.add_parser("snapshot")
    p.add_argument("--stage", required=True)
    p.add_argument("--exit-code", type=int, required=True)
    p = sub.add_parser("bootstrap")
    p.add_argument("--label", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--module")
    group.add_argument("--script")
    p.add_argument(
        "--stack-interval", type=float, default=0,
        help=("Seconds between in-process all-thread stack dumps. Default 0 "
              "(disabled): the dumper races the threads it walks and can "
              "segfault them. Enable only for short debug runs whose loss is "
              "acceptable."))
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    p = sub.add_parser("probe")
    p.add_argument("--stage", choices=["controller", "point"], required=True)
    p.add_argument("--address", required=True)
    p.add_argument("--attempt", type=int, required=True)
    p.add_argument("--service-pid", action="append", type=int, default=[])
    args = parser.parse_args()
    if args.command == "init":
        init_manifest()
    elif args.command == "mark":
        fields = vars(args).copy()
        fields.pop("command")
        record = emit(**fields)
        if args.event == "run_finished":
            save("completion.json", record)
    elif args.command == "snapshot":
        snapshot(args.stage, args.exit_code)
    elif args.command == "probe":
        return probe(args.stage, args.address, args.attempt, args.service_pid)
    else:
        arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        bootstrap(args.label, args.module, args.script, arguments, args.stack_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
