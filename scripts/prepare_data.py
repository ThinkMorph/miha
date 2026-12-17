#!/usr/bin/env python3
"""Convert the released data into the files that train_sft.sh and train_rl.sh read.

    prepare_data.py sft --release DIR --out DIR [--tasks depth,frozen_lake,...] [--miha-sft]
    prepare_data.py rl  --release DIR --out DIR [--tasks ...]
"""

import argparse
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

TASKS = ("depth", "frozen_lake", "jigsaw", "visual_search")
ROUTE_FOLDERS = {
    "nothink": "answer_only",
    "text_reasoning": "text_only",
    "tool": "tool_only",
    "image_editing": "image_editing",
    "switch": "tool_imageediting_switch",
}
TILE = 64
TILE_RED = {"S": 219.1, "F": 233.8, "H": 133.8, "G": 197.9}
MAX_GROUP_ROWS = 32
MAX_GROUP_BYTES = 8 * 1024 * 1024

IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
SFT_SCHEMA = pa.schema([
    ("pid", pa.string()),
    ("variant", pa.string()),
    ("segments", pa.list_(pa.struct([("type", pa.string()), ("text", pa.string()), ("image", IMAGE)]))),
])
RL_SCHEMA = pa.schema([
    ("pid", pa.string()),
    ("task", pa.string()),
    ("system_text", pa.string()),
    ("images", pa.list_(pa.binary())),
    ("text", pa.string()),
    ("answer", pa.string()),
    ("meta", pa.string()),
    ("source", pa.string()),
])


class GroupedWriter:
    def __init__(self, path, schema):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.schema, self.rows, self.size, self.groups = schema, [], 0, []
        self.writer = pq.ParquetWriter(path, schema)

    def add(self, row, size):
        if self.rows and (len(self.rows) == MAX_GROUP_ROWS or self.size + size > MAX_GROUP_BYTES):
            self.flush()
        self.rows.append(row)
        self.size += size

    def flush(self):
        if self.rows:
            table = pa.Table.from_pylist(self.rows, schema=self.schema)
            self.writer.write_table(table, row_group_size=len(self.rows))
            self.groups.append(len(self.rows))
            self.rows, self.size = [], 0

    def close(self):
        self.flush()
        self.writer.close()


def read_rows(path):
    source = pq.ParquetFile(path)
    for batch in source.iter_batches(batch_size=16):
        yield from batch.to_pylist()


def prepare_sft(args):
    out = args.out / "parquet_info.json"
    if out.exists():
        sys.exit(f"{args.out} already holds prepared data")
    info, counts = {}, {folder: 0 for folder in ROUTE_FOLDERS.values()}
    for route, folder in ROUTE_FOLDERS.items():
        files = [path for task in args.tasks for path in sorted((args.release / "sft" / task).glob(f"{route}-*.parquet"))]
        part = 0
        for path in files:
            name = f"{folder}/train/part-{part:05d}.parquet"
            writer = GroupedWriter(args.out / name, SFT_SCHEMA)
            for row in read_rows(path):
                if args.miha_sft and not row["miha_sft"]:
                    continue
                size, segments = 0, []
                for segment in row["segments"]:
                    image = segment["image"]
                    if image is not None:
                        size += len(image["bytes"])
                        image = {"bytes": image["bytes"], "path": image.get("path") or ""}
                    segments.append({"type": segment["type"], "text": segment["text"], "image": image})
                writer.add({"pid": row["id"], "variant": route, "segments": segments}, size)
            writer.close()
            if not writer.groups:
                (args.out / name).unlink()
                continue
            info[name] = {"num_rows": sum(writer.groups), "num_row_groups": len(writer.groups),
                          "row_group_rows": writer.groups}
            counts[folder] += sum(writer.groups)
            part += 1
            print(f"{name}: {sum(writer.groups)} trajectories from {path.name}", flush=True)
    if not all(counts[folder] for folder in list(ROUTE_FOLDERS.values())[:4]):
        sys.exit(f"every route except switch needs trajectories, got {counts}")
    (args.out / "rows.txt").write_text(",".join(str(count) for count in counts.values()) + "\n")
    temporary = out.with_suffix(".tmp")
    temporary.write_text(json.dumps(info, indent=1) + "\n")
    os.replace(temporary, out)
    print(f"{sum(counts.values())} trajectories: {counts}")


def frozen_lake_map(data):
    """Read the map rows (S start, F ice, H hole, G goal) back from the rendered 64-pixel tiles."""
    red = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.float64)[:, :, 0]
    size = red.shape[0] // TILE
    if red.shape != (size * TILE, size * TILE):
        raise ValueError(f"unexpected Frozen Lake image size {red.shape}")
    means = red.reshape(size, TILE, size, TILE).mean(axis=(1, 3))
    rows = []
    for line in means:
        tiles = [min(TILE_RED, key=lambda name: abs(TILE_RED[name] - value)) for value in line]
        if any(abs(TILE_RED[name] - value) > 1 for name, value in zip(tiles, line)):
            raise ValueError("unexpected Frozen Lake tile")
        rows.append("".join(tiles))
    if sum(row.count("S") for row in rows) != 1 or sum(row.count("G") for row in rows) != 1:
        raise ValueError(f"unexpected Frozen Lake map {rows}")
    return rows


def prepare_rl(args):
    files = sorted((args.release / "rl").glob("questions-*.parquet"))
    if not files:
        sys.exit(f"no questions-*.parquet under {args.release / 'rl'}")
    prompts = {task: (args.release / "system_prompts" / f"{task}.txt").read_text() for task in args.tasks}
    args.out.mkdir(parents=True, exist_ok=True)
    writer = GroupedWriter(args.out / "questions.parquet", RL_SCHEMA)
    keys, counts = {}, {task: 0 for task in args.tasks}
    with open(args.out / "prompts.jsonl", "w") as stream:
        for path in files:
            for row in read_rows(path):
                task, pid = row["task"], row["question_id"]
                if task not in counts:
                    continue
                images = [image["bytes"] for image in row["images"]]
                writer.add({"pid": pid, "task": task, "system_text": prompts[task], "images": images,
                            "text": row["question"], "answer": row["answer"], "meta": "{}",
                            "source": row["source"]}, sum(map(len, images)))
                metadata = {"pid": pid, "task": task, "answer": row["answer"]}
                if task == "frozen_lake":
                    navigation = set(row["answer"]) <= set("LRUD,")
                    metadata["task_type"] = "navigation" if navigation else "verify"
                    metadata["grid"] = frozen_lake_map(images[0])
                stream.write(json.dumps({"prompt_id": pid, "prompt": pid, "metadata": metadata}) + "\n")
                if row["answer_key"]:
                    keys[pid] = json.loads(row["answer_key"])
                counts[task] += 1
    writer.close()
    (args.out / "answer_keys.json").write_text(json.dumps({"keys": keys}) + "\n")
    print(f"{sum(counts.values())} questions: {counts}, {len(keys)} with answer keys")


def task_list(text):
    tasks = text.split(",")
    unknown = sorted(set(tasks) - set(TASKS))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown tasks {unknown}, expected some of {TASKS}")
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("sft", "rl"))
    parser.add_argument("--release", type=Path, required=True, help="downloaded dataset folder (holds sft/ and rl/)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", type=task_list, default=list(TASKS), help="comma-separated, default: all four")
    parser.add_argument("--miha-sft", action="store_true", help="sft: keep only the subset that trains MiHa-SFT")
    args = parser.parse_args()
    (prepare_sft if args.kind == "sft" else prepare_rl)(args)


if __name__ == "__main__":
    main()
