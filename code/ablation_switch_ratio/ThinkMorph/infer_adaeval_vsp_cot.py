"""Run SFT-BAGEL on AdaEval-VSP and save raw first-turn COT."""

import argparse
import io
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from PIL import Image

from eval_ada_toolcall import load_vit_only_inferencer, resolve_checkpoint

THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.DOTALL)


def load_system_prompt(path):
    row = pq.read_table(path).to_pylist()[0]
    for segment in row["segments"]:
        if segment["type"] == "system_text":
            return segment["text"]
    raise ValueError(f"no system_text found in {path}")


def decode_image(value):
    from data.data_utils import pil_img2rgb

    if isinstance(value, Image.Image):
        return pil_img2rgb(value.convert("RGB"))
    if isinstance(value, dict) and value.get("bytes"):
        with Image.open(io.BytesIO(value["bytes"])) as image:
            return pil_img2rgb(image.convert("RGB"))
    if isinstance(value, dict) and value.get("path"):
        with Image.open(value["path"]) as image:
            return pil_img2rgb(image.convert("RGB"))
    raise TypeError(f"unsupported image value: {type(value)!r}")


def load_rows(dataset_name, splits):
    rows = []
    dataset_path = Path(dataset_name)
    for split in splits:
        if dataset_path.is_dir():
            parquet = dataset_path / "data" / f"{split}-00000-of-00001.parquet"
            dataset = load_dataset(
                "parquet", data_files={split: str(parquet)}, split=split
            )
        else:
            dataset = load_dataset(dataset_name, split=split)
        rows.extend((split, row) for row in dataset)
    return rows


def main(args):
    rows = load_rows(args.dataset, args.splits)
    if args.download_only:
        print(f"cached {len(rows)} samples from {args.dataset}")
        return

    required = ("base_model_path", "checkpoint", "system_prompt_source", "output")
    for name in required:
        if getattr(args, name) is None:
            raise ValueError(f"--{name.replace('_', '-')} is required")

    if args.max_samples is not None:
        rows = rows[:args.max_samples]
    indexed_rows = [
        item for item in enumerate(rows)
        if item[0] % args.num_shards == args.shard_index
    ]

    checkpoint = resolve_checkpoint(args.checkpoint)
    inferencer = load_vit_only_inferencer(
        args.base_model_path, checkpoint, args.max_memory_per_gpu, None
    )
    system_prompt = load_system_prompt(args.system_prompt_source)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as sink:
        for local_index, (global_index, (split, row)) in enumerate(indexed_rows, 1):
            context = inferencer.init_gen_context()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                context = inferencer.update_context_text(system_prompt, context)
                context = inferencer.update_context_image(
                    decode_image(row["image"]), context, vae=False, vit=True
                )
                context = inferencer.update_context_text(row["text"], context)
                raw_output = inferencer.gen_text(
                    context,
                    max_length=args.max_new_tokens,
                    do_sample=False,
                    temperature=1.0,
                )

            match = THINK_RE.search(raw_output)
            record = {
                "global_index": global_index,
                "idx": row["idx"],
                "original_id": row.get("original_id"),
                "split": split,
                "task_type": row.get("task_type"),
                "size": row.get("size"),
                "level": row.get("level"),
                "prompt": row["text"],
                "reference_answer": row.get("answer"),
                "checkpoint": str(checkpoint),
                "raw_output": raw_output,
                "cot": match.group(1) if match else None,
            }
            sink.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            sink.flush()
            print(
                f"[{local_index}/{len(indexed_rows)}] {split}:{row['idx']} "
                f"cot={match is not None}",
                flush=True,
            )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model-path", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--system-prompt-source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset", default="hitsmy/AdaEval-VSP")
    parser.add_argument(
        "--splits", nargs="+", default=["verify_test", "navigation_test"]
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-memory-per-gpu", default="34GiB")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--download-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
