#!/usr/bin/env python3
"""Measure which route a checkpoint wants to take, without running an evaluation.

A full V*-bench run decodes whole trajectories, synthesizes images and calls a
tool server, so it is far too expensive to put in a training loop.  But the
route is decided by a single token: after the model closes ``</think>`` it
emits ``<image_start>``, ``<tool_call>`` or ``<response>``, and everything that
follows is a consequence of that choice.

This reads the distribution at exactly that position.  Each sample costs one
prefill plus a handful of forced decode steps, so a few hundred samples take
minutes on one GPU and the answer is a probability rather than a count of
sampled trajectories.  Because every checkpoint is scored on an identical
prefix, two runs can be compared directly.

The prefix is built the way ``InterleaveInferencer.interleave_inference``
builds it, and the think block is taken from the row's own assistant text, so
the model is asked the same question at the same point every time.

Usage:
    python probe_route_propensity.py \
        --model-path /path/to/BAGEL-7B-MoT \
        --checkpoint /path/to/checkpoints/0001074/model.safetensors \
        --parquet /path/to/tool_gen_capability/validation \
        --samples 128 --out v1_routes.json

    python probe_route_propensity.py ... --out routes.json \
        --compare-to v1_routes.json

    python probe_route_propensity.py --self-test    # no GPU, no model
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

THINKMORPH_ROOT = Path(__file__).resolve().parent
if str(THINKMORPH_ROOT) not in sys.path:
    sys.path.insert(0, str(THINKMORPH_ROOT))

DEFAULT_MARKERS = ("<image_start>", "<tool_call>", "<response>", "<answer>")
# Which route each marker starts.  <response> and <answer> are the same route
# under two prompt protocols, so they are folded together when reporting.
MARKER_ROUTE = {
    "<image_start>": "generation",
    "<tool_call>": "tool",
    "<response>": "direct",
    "<answer>": "direct",
}


def shared_prefix_length(sequences: list[list[int]]) -> int:
    """How many leading tokens every candidate agrees on.

    The candidates all begin with ``<``, and often more than that, so the
    decision is not visible until the first position where they disagree.
    """
    if not sequences:
        return 0
    shortest = min(len(sequence) for sequence in sequences)
    depth = 0
    while depth < shortest and len({sequence[depth] for sequence in sequences}) == 1:
        depth += 1
    return depth


def branch_plan(marker_tokens: dict[str, list[int]]) -> dict:
    """Where the candidates separate, and which token identifies each one."""
    sequences = list(marker_tokens.values())
    depth = shared_prefix_length(sequences)
    too_short = [name for name, ids in marker_tokens.items() if len(ids) <= depth]
    deciding = {}
    collisions: dict[int, list[str]] = defaultdict(list)
    for name, ids in marker_tokens.items():
        if len(ids) <= depth:
            continue
        deciding[name] = ids[depth]
        collisions[ids[depth]].append(name)
    return {
        "prefix": sequences[0][:depth] if sequences else [],
        "prefix_length": depth,
        "deciding_token": deciding,
        "indistinguishable": [names for names in collisions.values() if len(names) > 1],
        "shorter_than_prefix": too_short,
    }


def classify(segments) -> str:
    """Route of one row, by the same rule the corpus builder uses."""
    assistant = [
        item.get("text") or ""
        for item in segments
        if item.get("type") == "assistant_text"
    ]
    has_tool = any("<tool_call>" in text for text in assistant)
    has_generation = any(item.get("type") == "generated_image" for item in segments)
    if has_tool and has_generation:
        return "hybrid_tool_generation"
    if has_tool:
        return "tool"
    if has_generation:
        return "generation"
    return "direct"


def think_prefix(segments) -> str | None:
    """The row's own reasoning up to and including ``</think>``.

    Holding this fixed is what makes two checkpoints comparable: both are asked
    to choose at the same point after the same words, rather than after
    whatever each one happened to write for itself.
    """
    for item in segments:
        if item.get("type") != "assistant_text":
            continue
        text = item.get("text") or ""
        end = text.find("</think>")
        if end >= 0:
            return text[: end + len("</think>")]
        return None
    return None


def load_samples(parquet_target: Path, limit: int) -> list[dict]:
    import pyarrow.parquet as pq
    from PIL import Image
    from data.data_utils import pil_img2rgb

    paths = (
        sorted(parquet_target.glob("*.parquet"))
        if parquet_target.is_dir()
        else [parquet_target]
    )
    if not paths:
        raise SystemExit(f"no Parquet under {parquet_target}")

    samples: list[dict] = []
    skipped = Counter()
    for path in paths:
        if len(samples) >= limit:
            break
        for row in pq.ParquetFile(path).read().to_pylist():
            if len(samples) >= limit:
                break
            segments = row.get("segments") or []
            system_text = user_text = image = None
            for item in segments:
                kind = item.get("type")
                if kind == "system_text" and system_text is None:
                    system_text = item.get("text")
                elif kind == "user_text" and user_text is None:
                    user_text = item.get("text")
                elif kind == "input_image" and image is None:
                    payload = (item.get("image") or {}).get("bytes")
                    if payload:
                        with Image.open(io.BytesIO(payload)) as handle:
                            image = pil_img2rgb(handle.copy())
            think = think_prefix(segments)
            if user_text is None or image is None:
                skipped["missing prompt or image"] += 1
                continue
            if think is None:
                skipped["no </think> in the first assistant turn"] += 1
                continue
            samples.append({
                "pid": row.get("pid"),
                "variant": row.get("variant"),
                "intended_route": classify(segments),
                "system_text": system_text,
                "user_text": user_text,
                "image": image,
                "think": think,
            })
    if skipped:
        for reason, count in skipped.items():
            print(f"  skipped {count} rows: {reason}", file=sys.stderr)
    return samples


def load_model(model_path: Path, checkpoint: Path, max_memory_per_gpu: str,
               offload_folder: Path):
    import torch
    from accelerate import infer_auto_device_map, init_empty_weights
    from accelerate import load_checkpoint_and_dispatch

    from data.data_utils import add_special_tokens
    from data.transforms import ImageTransform
    from modeling.autoencoder import load_ae
    from modeling.bagel import (
        BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM,
        SiglipVisionConfig, SiglipVisionModel,
    )
    from modeling.qwen2 import Qwen2Tokenizer
    from inferencer import InterleaveInferencer

    llm_config = Qwen2Config.from_json_file(str(model_path / "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(str(model_path / "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    vae_model, vae_config = load_ae(local_path=str(model_path / "ae.safetensors"))
    config = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=64,
    )
    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(
            vit_config, meta=True
        )

    tokenizer = Qwen2Tokenizer.from_pretrained(str(model_path))
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    device_map = infer_auto_device_map(
        model,
        max_memory={i: max_memory_per_gpu for i in range(torch.cuda.device_count())},
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )
    together = [
        "language_model.model.embed_tokens", "time_embedder", "latent_pos_embed",
        "vae2llm", "llm2vae", "connector", "vit_pos_embed",
    ]
    first_device = device_map.get(together[0], "cuda:0")
    for name in together:
        if name in device_map or torch.cuda.device_count() == 1:
            device_map[name] = first_device

    offload_folder.mkdir(parents=True, exist_ok=True)
    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=str(checkpoint),
        device_map=device_map,
        offload_buffers=True,
        dtype=torch.bfloat16,
        force_hooks=True,
        offload_folder=str(offload_folder),
    ).eval()

    inferencer = InterleaveInferencer(
        model=model, vae_model=vae_model, tokenizer=tokenizer,
        vae_transform=ImageTransform(1024, 512, 16),
        vit_transform=ImageTransform(980, 224, 14),
        new_token_ids=new_token_ids,
    )
    return inferencer


def build_context(inferencer, sample: dict, vae_context: bool):
    from data.data_utils import pil_img2rgb

    context = inferencer.init_gen_context()
    if sample["system_text"]:
        context = inferencer.update_context_text(sample["system_text"], context)
    image = inferencer.vae_transform.resize_transform(pil_img2rgb(sample["image"]))
    context = inferencer.update_context_image(
        image, context, vae=vae_context, vit=True
    )
    context = inferencer.update_context_text(sample["user_text"], context)
    return inferencer.update_context_text(sample["think"], context)


def forced_pass(model, gen_context, forced_ids, new_token_ids):
    """Logits at every position along a forced continuation.

    This mirrors ``Bagel.generate_text`` but forces each token instead of
    sampling it, and keeps the logits rather than a choice.  Entry ``i`` of the
    result is the distribution over the token at offset ``i``, so entry 0
    predicts ``forced_ids[0]`` and the last entry predicts the token that would
    come after the whole forced run.
    """
    import torch

    context = deepcopy(gen_context)
    generation_input = model.prepare_start_tokens(
        context["kv_lens"], context["ropes"], new_token_ids
    )
    past_key_values = context["past_key_values"]
    packed_key_value_indexes = generation_input["packed_key_value_indexes"]
    key_values_lens = generation_input["key_values_lens"]
    curr_tokens = generation_input["packed_start_tokens"]
    query_position_ids = generation_input["packed_query_position_ids"]

    collected = []
    for step in range(len(forced_ids) + 1):
        embedding = model.language_model.model.embed_tokens(curr_tokens)
        query_lens = torch.ones_like(curr_tokens)
        packed_query_indexes = torch.cumsum(key_values_lens, dim=0) + torch.arange(
            0, len(key_values_lens),
            device=key_values_lens.device, dtype=key_values_lens.dtype,
        )
        unpacked = list(packed_key_value_indexes.split(key_values_lens.tolist(), dim=0))
        for index in range(len(unpacked)):
            unpacked[index] = unpacked[index] + index
        packed_key_value_indexes = torch.cat(unpacked, dim=0)

        extra = {"mode": "und"} if model.use_moe else {}
        output = model.language_model.forward_inference(
            packed_query_sequence=embedding,
            query_lens=query_lens,
            packed_query_position_ids=query_position_ids,
            packed_query_indexes=packed_query_indexes,
            past_key_values=past_key_values,
            key_values_lens=key_values_lens,
            packed_key_value_indexes=packed_key_value_indexes,
            update_past_key_values=True,
            is_causal=True,
            **extra,
        )
        past_key_values = output.past_key_values
        collected.append(
            model.language_model.lm_head(output.packed_query_sequence).float()[0]
        )
        if step == len(forced_ids):
            break

        curr_tokens = torch.tensor(
            [forced_ids[step]], device=curr_tokens.device, dtype=curr_tokens.dtype
        )
        unpacked = list(packed_key_value_indexes.split(key_values_lens.tolist(), dim=0))
        for index in range(len(unpacked)):
            tail = torch.tensor(
                [unpacked[index][-1] + 1], device=unpacked[index].device
            )
            unpacked[index] = torch.cat([unpacked[index], tail], dim=0)
        packed_key_value_indexes = torch.cat(unpacked, dim=0)
        key_values_lens = key_values_lens + 1
        query_position_ids = query_position_ids + 1

    del context, past_key_values
    return collected


def sequence_logprob(model, gen_context, token_ids, new_token_ids) -> float:
    """Total log-probability the model assigns to one whole marker."""
    import torch

    steps = forced_pass(model, gen_context, token_ids, new_token_ids)
    total = 0.0
    for position, token in enumerate(token_ids):
        total += torch.log_softmax(steps[position], dim=-1)[token].item()
    return total


def probe(args) -> dict:
    import torch

    inferencer = load_model(
        args.model_path, args.checkpoint, args.max_memory_per_gpu,
        args.offload_folder,
    )
    tokenizer = inferencer.tokenizer
    marker_tokens = {
        marker: tokenizer.encode(marker, add_special_tokens=False)
        for marker in args.marker
    }
    for marker, ids in marker_tokens.items():
        print(f"  {marker:>15} -> {ids}")
    plan = branch_plan(marker_tokens)
    # One shared forward is enough only when a single token tells the markers
    # apart.  When two of them still agree there, or one ends before the branch,
    # each marker is scored in full instead: slower, but it cannot conflate two
    # routes into one number.
    exact = bool(
        args.exact or plan["indistinguishable"] or plan["shorter_than_prefix"]
    )
    if exact:
        if plan["indistinguishable"] or plan["shorter_than_prefix"]:
            print("  markers are not separated by one token "
                  f"(same token: {plan['indistinguishable']}, "
                  f"too short: {plan['shorter_than_prefix']})")
        print("  scoring each marker in full")
    else:
        print(f"  candidates share {plan['prefix_length']} leading token(s); "
              f"the next one decides the route")

    samples = load_samples(args.parquet, args.samples)
    print(f"  scoring {len(samples)} samples\n", flush=True)

    records = []
    for index, sample in enumerate(samples, start=1):
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            context = build_context(inferencer, sample, args.vae_context)
            if exact:
                logprobs = {
                    marker: sequence_logprob(
                        inferencer.model, context, ids, inferencer.new_token_ids
                    )
                    for marker, ids in marker_tokens.items()
                }
                first = forced_pass(
                    inferencer.model, context, [], inferencer.new_token_ids
                )[0]
                scores = {
                    marker: math.exp(value) for marker, value in logprobs.items()
                }
                probabilities = torch.softmax(first, dim=-1)
            else:
                steps = forced_pass(
                    inferencer.model, context, plan["prefix"],
                    inferencer.new_token_ids,
                )
                probabilities = torch.softmax(steps[-1], dim=-1)
                scores = {
                    marker: probabilities[token].item()
                    for marker, token in plan["deciding_token"].items()
                }
        by_route: dict[str, float] = defaultdict(float)
        for marker, value in scores.items():
            by_route[MARKER_ROUTE.get(marker, marker)] += value
        top = torch.topk(probabilities, k=5)
        records.append({
            "pid": sample["pid"],
            "variant": sample["variant"],
            "intended_route": sample["intended_route"],
            "marker_probability": scores,
            "route_probability": dict(by_route),
            "argmax_route": max(by_route, key=by_route.get),
            "top_tokens": [
                {"token": tokenizer.decode([index_]), "probability": value}
                for index_, value in zip(top.indices.tolist(), top.values.tolist())
            ],
        })
        del context, probabilities
        if index % 16 == 0:
            torch.cuda.empty_cache()
            print(f"  {index}/{len(samples)}", file=sys.stderr, flush=True)

    return {
        "checkpoint": str(args.checkpoint),
        "parquet": str(args.parquet),
        "vae_context": args.vae_context,
        "scoring": "exact" if exact else "branch_token",
        "branch": {
            "prefix": plan["prefix"],
            "deciding_token": plan["deciding_token"],
            "marker_tokens": marker_tokens,
        },
        "samples": records,
    }


def summarize(report: dict) -> dict:
    routes = sorted({
        route
        for record in report["samples"]
        for route in record["route_probability"]
    })
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in report["samples"]:
        grouped[record["intended_route"]].append(record)
    table = {}
    for intended, records in sorted(grouped.items()):
        mean = {
            route: sum(r["route_probability"].get(route, 0.0) for r in records)
            / len(records)
            for route in routes
        }
        table[intended] = {
            "samples": len(records),
            "mean_probability": mean,
            "argmax": dict(Counter(r["argmax_route"] for r in records)),
        }
    overall = dict(Counter(r["argmax_route"] for r in report["samples"]))
    return {"routes": routes, "by_intended_route": table, "argmax_overall": overall}


def print_summary(report: dict, label: str) -> dict:
    stats = summarize(report)
    routes = stats["routes"]
    print(f"\n{label}")
    print(f"  {report['checkpoint']}")
    header = f"    {'intended':<14}{'n':>5}  " + "".join(f"{'P(' + r + ')':>16}" for r in routes)
    print(header)
    for intended, entry in stats["by_intended_route"].items():
        row = f"    {intended:<14}{entry['samples']:>5}  "
        row += "".join(f"{entry['mean_probability'][r]:>16.4f}" for r in routes)
        print(row)
    total = sum(stats["argmax_overall"].values()) or 1
    share = ", ".join(
        f"{route} {count} ({count / total:.0%})"
        for route, count in sorted(stats["argmax_overall"].items(),
                                   key=lambda item: -item[1])
    )
    print(f"    most likely route per sample: {share}")
    return stats


def print_comparison(current: dict, previous: dict) -> None:
    here = summarize(current)
    there = summarize(previous)
    routes = sorted(set(here["routes"]) | set(there["routes"]))
    print("\nside by side, mean probability at the decision point")
    print(f"  {'intended':<14}{'route':<14}{'reference':>12}{'this':>12}{'change':>12}")
    for intended in sorted(set(here["by_intended_route"]) | set(there["by_intended_route"])):
        for route in routes:
            a = there["by_intended_route"].get(intended, {}).get(
                "mean_probability", {}).get(route)
            b = here["by_intended_route"].get(intended, {}).get(
                "mean_probability", {}).get(route)
            if a is None or b is None:
                continue
            print(f"  {intended:<14}{route:<14}{a:>12.4f}{b:>12.4f}{b - a:>+12.4f}")


def self_test() -> int:
    """Check the branch-point logic without a GPU or a model."""
    cases = [
        # markers that split right after the shared "<"
        ({"<image_start>": [27, 1805, 4906],
          "<tool_call>": [27, 14172, 13544],
          "<response>": [27, 2322]},
         1, {"<image_start>": 1805, "<tool_call>": 14172, "<response>": 2322}, [], []),
        # markers that share two tokens before splitting
        ({"a": [1, 2, 3], "b": [1, 2, 9]}, 2, {"a": 3, "b": 9}, [], []),
        # two markers that stay identical at the branch point
        ({"a": [1, 5], "b": [1, 5, 7], "c": [1, 9]},
         1, {"a": 5, "b": 5, "c": 9}, [["a", "b"]], []),
        # one marker is a strict prefix of the others
        ({"a": [1], "b": [1, 2]}, 1, {"b": 2}, [], ["a"]),
    ]
    failures = 0
    for tokens, depth, deciding, collisions, short in cases:
        plan = branch_plan(tokens)
        for name, expected, actual in (
            ("prefix_length", depth, plan["prefix_length"]),
            ("deciding_token", deciding, plan["deciding_token"]),
            ("indistinguishable", collisions, plan["indistinguishable"]),
            ("shorter_than_prefix", short, plan["shorter_than_prefix"]),
        ):
            if expected != actual:
                print(f"FAIL {name}: expected {expected}, got {actual}")
                failures += 1
    segments = [
        {"type": "system_text", "text": "sys"},
        {"type": "assistant_text", "text": "<think>look</think><tool_call>{}</tool_call>"},
    ]
    if think_prefix(segments) != "<think>look</think>":
        print("FAIL think_prefix did not stop at </think>")
        failures += 1
    if classify(segments) != "tool":
        print("FAIL classify")
        failures += 1
    generation = [
        {"type": "assistant_text", "text": "<think>sketch</think><image_start>"},
        {"type": "generated_image", "image": {"bytes": b""}},
    ]
    if classify(generation) != "generation":
        print("FAIL classify generation")
        failures += 1
    if think_prefix([{"type": "assistant_text", "text": "no think here"}]) is not None:
        print("FAIL think_prefix should reject a turn with no </think>")
        failures += 1
    print("self-test failures:", failures)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--self-test", action="store_true",
                        help="Check the pure logic; needs no GPU and no model.")
    parser.add_argument("--model-path", type=Path,
                        help="Base model directory: configs, tokenizer, ae.safetensors.")
    parser.add_argument("--checkpoint", type=Path,
                        help="Weights to score. A training checkpoint's "
                             "model.safetensors, or the base ema.safetensors.")
    parser.add_argument("--parquet", type=Path,
                        help="A unified-segments Parquet file or a split directory.")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--marker", action="append", default=None,
                        help=f"Route markers to score. Default {DEFAULT_MARKERS}.")
    parser.add_argument("--no-vae-context", dest="vae_context", action="store_false",
                        help="Skip the VAE tokens for the input image. The unified "
                             "evaluation includes them, so the default keeps them.")
    parser.add_argument("--exact", action="store_true",
                        help="Score each marker's whole token sequence instead of "
                             "the single token that usually separates them. Turned "
                             "on automatically when one token is not enough.")
    parser.add_argument("--max-memory-per-gpu", default="40GiB")
    parser.add_argument("--offload-folder", type=Path,
                        default=Path("/tmp/probe_route_offload"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare-to", type=Path,
                        help="A JSON written by an earlier run, to print side by side.")
    parser.set_defaults(vae_context=True)
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    missing = [name for name in ("model_path", "checkpoint", "parquet")
               if getattr(args, name) is None]
    if missing:
        parser.error("required unless --self-test: " + ", ".join(
            "--" + name.replace("_", "-") for name in missing))
    args.marker = args.marker or list(DEFAULT_MARKERS)

    report = probe(args)
    report["summary"] = print_summary(report, "route propensity")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nwrote {args.out}")
    if args.compare_to:
        print_comparison(report, json.loads(args.compare_to.read_text()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
