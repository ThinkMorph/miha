#!/usr/bin/env python3
"""Merge independent VSP checkpoints and apply the official VSP scorer."""

import argparse
import json
import os
import sys
from pathlib import Path

ADA_ROOT = Path(__file__).resolve().parents[3]
if str(ADA_ROOT) not in sys.path:
    sys.path.insert(0, str(ADA_ROOT))


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=1100)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--sample-ids", default=None)
    parser.add_argument("--model-name", default="thinkmorph_bagel")
    parser.add_argument(
        "--dataset",
        default="/path/to/home/mllm/unified_toolcall/data/raw/AdaEval-VSP",
    )
    args = parser.parse_args()

    os.environ["ADAEVAL_VSP_DATASET"] = args.dataset
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from tool_server.tf_eval.tasks.vsp.task import (
        evaluate_function,
        load_data_function,
    )
    from tool_server.tf_eval.utils.utils import remove_non_serializable

    by_idx = {}
    for shard in range(args.num_shards):
        checkpoint = args.run_root / f"shard{shard}" / "checkpoint.jsonl"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        for entry in read_jsonl(checkpoint):
            result = entry.get("results")
            if not isinstance(result, dict) or "idx" not in result:
                raise ValueError(f"Malformed checkpoint entry in {checkpoint}: {entry}")
            idx = result["idx"]
            if idx in by_idx:
                raise ValueError(f"Duplicate result idx across shards: {idx}")
            by_idx[idx] = result

    if len(by_idx) != args.expected_count:
        raise ValueError(
            f"Expected {args.expected_count} unique results, found {len(by_idx)}"
        )

    meta_data = load_data_function()
    if args.sample_ids:
        requested_ids = [
            sample_id.strip()
            for sample_id in args.sample_ids.split(",")
            if sample_id.strip()
        ]
        data_by_id = {item["idx"]: item for item in meta_data}
        missing_ids = [
            sample_id for sample_id in requested_ids if sample_id not in data_by_id
        ]
        if missing_ids:
            raise ValueError(f"Unknown requested sample IDs: {missing_ids}")
        meta_data = [data_by_id[sample_id] for sample_id in requested_ids]
    else:
        meta_data = meta_data[: args.expected_count]
    data_ids = {item["idx"] for item in meta_data}
    if data_ids != set(by_idx):
        missing = sorted(data_ids - set(by_idx))[:10]
        extra = sorted(set(by_idx) - data_ids)[:10]
        raise ValueError(f"Result IDs mismatch; missing={missing}, extra={extra}")

    ordered_results = [by_idx[item["idx"]] for item in meta_data]
    merged_path = args.run_root / "merged_checkpoint.jsonl"
    with merged_path.open("w", encoding="utf-8") as sink:
        for result in ordered_results:
            sink.write(
                json.dumps(
                    {
                        "task_name": "vsp",
                        "model_name": args.model_name,
                        "results": result,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    metrics = remove_non_serializable(evaluate_function(ordered_results, meta_data))
    metrics["task_name"] = "vsp"
    metrics["model_name"] = args.model_name
    metrics_path = args.run_root / "official_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Merged {len(ordered_results)} results into {merged_path}")
    print(f"Official metrics written to {metrics_path}")
    print(f"Overall accuracy: {metrics['overall_accuracy']:.6f}")


if __name__ == "__main__":
    main()
