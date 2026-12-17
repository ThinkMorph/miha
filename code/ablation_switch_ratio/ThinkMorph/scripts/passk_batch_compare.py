"""Batched pass@1 against one-question-at-a-time pass@1 of the same checkpoint.

For each run directory under --root with both a pass1_step_<N><suffix>/ and a pass1_step_<N><suffix>_batched/ on
hardblink_depth: strict accuracy of each, a two-sided exact McNemar test on the questions only one of them got
right, rows without an answer, GENERATION_ERROR rows and mean response length; then, from the pool event logs,
questions per GPU-hour of each (unit seconds summed over workers; the one-at-a-time pools ran two workers per GPU),
and peak memory and mean utilization from --gpu-csv. Prints a table; reads only.
"""

import argparse
import csv
import json
from collections import defaultdict
from math import comb
from pathlib import Path

TASK = "hardblink_depth"


def rows(sample0: Path):
    metrics = json.loads((sample0 / "metrics.jsonl").read_text().splitlines()[0])
    logs = {log["idx"]: log for log in metrics["compare_logs"]}
    out = {}
    for line in (sample0 / f"{TASK}.checkpoint.jsonl").read_text().split("\n"):
        if not line.strip():
            continue
        result = json.loads(line)["results"]
        payload = result.get("results", {})
        responses = payload.get("model_response") or [""]
        text = " ".join(str(r) for r in responses)
        out[result["idx"]] = {
            "right": float(logs[result["idx"]].get("strict_score", 0)) >= 1,
            "unanswered": logs[result["idx"]].get("strict_extracted") is None,
            "error": payload.get("final_answer") == "GENERATION_ERROR" or "GENERATION_ERROR" in str(responses[-1]),
            "chars": len(text),
        }
    return out


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def gpu_hours(eval_logs: Path, names: set, since: str, batched: bool):
    """Sum of unit seconds of the pool runs named like the run (pass@1 pools), split by batched or not."""
    seconds, questions = 0.0, 0
    for events in eval_logs.glob("*/*pool-events.jsonl"):
        stamp = events.parent.name
        if batched != (stamp >= since):
            continue
        for line in events.read_text().splitlines():
            event = json.loads(line)
            if event.get("event") == "unit_done" and event.get("run") in names \
                    and event.get("sample") == "sample_0" and "pass1" in str(events.name):
                seconds += float(event.get("seconds") or 0)
                questions += int(event.get("questions") or 0)
    return seconds, questions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu-csv", type=Path)
    parser.add_argument("--eval-logs", type=Path)
    parser.add_argument("--since", default="99999999_999999", help="invocation stamp of the batched pools")
    args = parser.parse_args()
    print(f"{'run':44s} {'one-at-a-time':>14s} {'batched':>9s} {'only1/only2':>11s} {'McNemar p':>9s} "
          f"{'unanswered':>10s} {'gen.err':>7s} {'chars':>11s} {'q/GPU-h':>13s}")
    for batched_dir in sorted(args.root.glob(f"*/{TASK}/pass1_step_*_batched")):
        plain_dir = batched_dir.with_name(batched_dir.name[: -len("_batched")])
        if not (batched_dir / "sample_0/metrics.jsonl").is_file() or not (plain_dir / "sample_0/metrics.jsonl").is_file():
            continue
        a, b = rows(plain_dir / "sample_0"), rows(batched_dir / "sample_0")
        common = sorted(set(a) & set(b))
        only_a = sum(a[q]["right"] and not b[q]["right"] for q in common)
        only_b = sum(b[q]["right"] and not a[q]["right"] for q in common)
        acc = lambda r: 100 * sum(r[q]["right"] for q in common) / len(common)
        count = lambda r, key: sum(r[q][key] for q in common)
        chars = lambda r: sum(r[q]["chars"] for q in common) / len(common)
        run = batched_dir.parent.parent.name
        rate = "-"
        if args.eval_logs:
            names = {f"{run}_{TASK}", f"{run}_s{batched_dir.name.split('_')[2]}_{TASK}"}  # older and newer pool names
            s_plain, q_plain = gpu_hours(args.eval_logs, names, args.since, batched=False)
            s_batch, q_batch = gpu_hours(args.eval_logs, names, args.since, batched=True)
            # one-at-a-time pools: two workers share a GPU, so a GPU-second is two worker-seconds
            plain = q_plain / (s_plain / 2 / 3600) if s_plain else 0
            batch = q_batch / (s_batch / 3600) if s_batch else 0
            rate = f"{plain:5.0f}->{batch:5.0f}"
        print(f"{run:44s} {acc(a):13.1f}% {acc(b):8.1f}% {only_a:5d}/{only_b:<5d} {mcnemar(only_a, only_b):9.3f} "
              f"{count(a, 'unanswered'):4d}/{count(b, 'unanswered'):<5d} {count(a, 'error'):3d}/{count(b, 'error'):<3d} "
              f"{chars(a):5.0f}/{chars(b):<5.0f} {rate:>13s}")
    if args.gpu_csv and args.gpu_csv.is_file():
        peak, util = defaultdict(int), defaultdict(list)
        for row in csv.reader(args.gpu_csv.open()):
            if len(row) < 4:
                continue
            gpu, used = row[1].strip(), int(row[3].strip().split()[0])
            peak[gpu] = max(peak[gpu], used)
            if used > 1000:
                util[gpu].append(int(row[2].strip().split()[0]))
        print("GPU peak memory (MiB) and mean utilization while loaded: " + ", ".join(
            f"gpu{g} {peak[g]} / {sum(util[g]) / max(1, len(util[g])):.0f}%" for g in sorted(peak)))


if __name__ == "__main__":
    main()
