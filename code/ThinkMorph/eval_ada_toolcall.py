"""Evaluate first-turn AdaReasoner tool-call generation with a BAGEL checkpoint.

This is intentionally open-loop: it reconstructs the prompt prefix before the
first assistant turn, generates one response, and measures only tool-call
format/schema behavior.  No tool server is contacted.
"""

import argparse
import io
import json
import os
import re
from pathlib import Path

import pyarrow.parquet as pq
import torch
from accelerate import (
    dispatch_model,
    infer_auto_device_map,
    init_empty_weights,
    load_checkpoint_and_dispatch,
)
from accelerate.utils import load_checkpoint_in_model
from PIL import Image

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def resolve_checkpoint(path):
    path = Path(path)
    if path.is_file():
        return path
    for filename in ("model.safetensors", "ema.safetensors"):
        candidate = path / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no model.safetensors or ema.safetensors under {path}")


def attach_rl_lora(model, checkpoint_path):
    """ADAEVAL_LORA_CHECKPOINT (2026-11-06; unset: nothing changes): evaluate a UniRL LoRA checkpoint (checkpoint.pt,
    save_mode adapter) on top of the weights already loaded, the way the RL rollouts ran it: each target Linear returns
    base(x) + lora_B(lora_A(x)) * alpha / rank with bf16 factors. Not folded into the weights: base weights are bf16, and
    a delta smaller than half of a weight's bf16 spacing would round away."""
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False, mmap=True)
    state, alpha = checkpoint["policy_state_dict"], float(checkpoint["lora_config"]["alpha"])
    marker = ".lora_A.default.weight"
    pairs = 0
    for key, lora_a in state.items():
        if not key.endswith(marker):
            continue
        stem = key[: -len(marker)]
        lora_b = state[f"{stem}.lora_B.default.weight"]
        target = model.language_model.get_submodule(stem)
        if tuple(target.weight.shape) != (lora_b.shape[0], lora_a.shape[1]):
            raise ValueError(f"LoRA pair {stem}: {tuple(lora_b.shape)} x {tuple(lora_a.shape)} against {tuple(target.weight.shape)}")
        device = target.weight.device
        if device.type != "cuda":
            raise RuntimeError(f"LoRA target {stem} is on {device}; expected a GPU")
        first = lora_a.to(device=device, dtype=torch.bfloat16)
        second = lora_b.to(device=device, dtype=torch.bfloat16)
        scaling = alpha / lora_a.shape[0]

        def add_lora(module, inputs, output, first=first, second=second, scaling=scaling):
            return output + torch.nn.functional.linear(torch.nn.functional.linear(inputs[0], first), second) * scaling

        target.register_forward_hook(add_lora)
        pairs += 1
    if not pairs:
        raise ValueError(f"no LoRA pairs in {checkpoint_path}")
    print(f"ADAEVAL_LORA_CHECKPOINT: {checkpoint_path}, rollout {checkpoint.get('step')}, {pairs} LoRA pairs, alpha {alpha:g}", flush=True)


def image_transform_sizes(variable, default):
    """(max_image_size, min_image_size, image_stride) from ``variable`` ("max,min,stride"), else ``default``.

    ADAEVAL_VAE_TRANSFORM / ADAEVAL_VIT_TRANSFORM let an evaluation resize images exactly as the checkpoint's
    training config did (its image_transform_args / vit_image_transform_args); unset, the BAGEL defaults apply.
    The VAE size also fixes the canvas of a generated image (the input image's size after this resize).
    """
    value = os.environ.get(variable, "").strip()
    if not value:
        return default
    sizes = tuple(int(part) for part in value.split(","))
    if len(sizes) != 3 or not 0 < sizes[1] <= sizes[0] or sizes[2] <= 0:
        raise ValueError(f"{variable} must be max,min,stride with 0 < min <= max, got {value!r}")
    return sizes


def load_vit_only_inferencer(
    base_model_path,
    checkpoint,
    max_memory_per_gpu,
    offload_folder,
    cpu_stage_single_gpu=False,
):
    # Keep heavyweight BAGEL/flash-attention imports out of CLI parsing so
    # `--help` and result-processing utilities work on login/CPU nodes.
    from data.data_utils import add_special_tokens
    from data.transforms import ImageTransform
    from inferencer import InterleaveInferencer
    from modeling.bagel import (
        Bagel,
        BagelConfig,
        Qwen2Config,
        Qwen2ForCausalLM,
        SiglipVisionConfig,
        SiglipVisionModel,
    )
    from modeling.qwen2 import Qwen2Tokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("BAGEL evaluation requires at least one CUDA GPU")
    visible_gpu_count = torch.cuda.device_count()
    if visible_gpu_count not in (1, 2):
        raise RuntimeError(
            "each evaluation process must see one or two GPUs; set "
            "CUDA_VISIBLE_DEVICES to one GPU or one two-GPU pair"
        )

    base_model_path = Path(base_model_path)
    checkpoint = resolve_checkpoint(checkpoint)
    llm_config = Qwen2Config.from_json_file(str(base_model_path / "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(str(base_model_path / "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    config = BagelConfig(
        visual_gen=False,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=None,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=64,
    )

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    tokenizer = Qwen2Tokenizer.from_pretrained(str(base_model_path))
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
    vit_max, vit_min, vit_stride = image_transform_sizes("ADAEVAL_VIT_TRANSFORM", (392, 224, 14))
    vit_transform = ImageTransform(
        max_image_size=vit_max,
        min_image_size=vit_min,
        image_stride=vit_stride,
    )

    split_layer = llm_config.num_hidden_layers // 2
    output_device = 0 if visible_gpu_count == 1 else 1
    device_map = {
        "language_model.model.embed_tokens": 0,
        "language_model.model.rotary_emb": 0,
        "vit_model": 0,
        "connector": 0,
        "vit_pos_embed": 0,
        "language_model.model.norm": output_device,
        # Keep one unused image-generation-only tensor on CPU for the one-GPU
        # map. This makes Accelerate stream the single 55 GB FP32 checkpoint
        # tensor-by-tensor instead of first materializing the whole archive on
        # the GPU; the active BF16 ViT-only model itself is about 29 GB.
        "language_model.model.norm_moe_gen": (
            "cpu" if visible_gpu_count == 1 else output_device
        ),
        "language_model.lm_head": output_device,
    }
    for layer_index in range(llm_config.num_hidden_layers):
        device_map[f"language_model.model.layers.{layer_index}"] = (
            0 if visible_gpu_count == 1 or layer_index < split_layer else 1
        )
    print(f"fixed BF16 {visible_gpu_count}-GPU device map: {device_map}")
    max_memory = {
        device_index: max_memory_per_gpu
        for device_index in range(visible_gpu_count)
    }
    if visible_gpu_count == 1 and cpu_stage_single_gpu:
        # Loading the FP32 checkpoint directly through a CUDA device map peaks
        # above A40 capacity before all tensors are cast to BF16. Materialize
        # the BF16 model on host memory first, then transfer the finished model.
        print(
            "single-GPU full-model load: staging the complete BF16 "
            "visual-understanding model on CPU, then moving it to cuda:0"
        )
        load_checkpoint_in_model(
            model,
            checkpoint=str(checkpoint),
            device_map={"": "cpu"},
            dtype=torch.bfloat16,
            strict=False,
        )
        model = model.to(torch.device("cuda:0"))
        # The inferencer constructs prompt tensors on CPU. Match the normal
        # Accelerate path by installing input-alignment hooks after transfer.
        model = dispatch_model(model, device_map={"": 0}, force_hooks=True).eval()
    else:
        model = load_checkpoint_and_dispatch(
            model,
            checkpoint=str(checkpoint),
            device_map=device_map,
            max_memory=max_memory,
            offload_folder=offload_folder,
            offload_buffers=False,
            dtype=torch.bfloat16,
            force_hooks=True,
            # The original BAGEL checkpoint also contains image-generation
            # weights, while this experiment intentionally builds ViT-only BAGEL.
            strict=False,
        ).eval()

    return InterleaveInferencer(
        model=model,
        vae_model=None,
        tokenizer=tokenizer,
        vae_transform=None,
        vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )


def load_visual_gen_inferencer(
    base_model_path,
    checkpoint,
    max_memory_per_gpu,
    offload_folder,
    cpu_stage_single_gpu=False,
):
    """Load BAGEL with both its visual-understanding and generation paths.

    ``load_vit_only_inferencer`` is deliberately unsuitable for this job: it
    builds ``visual_gen=False`` and does not load the autoencoder.  AdaEval's
    ThinkMorph adapter uses this full loader when internal image generation is
    enabled, so an emitted ``<image_start>`` can be resolved before evaluation
    continues.
    """
    from data.data_utils import add_special_tokens
    from data.transforms import ImageTransform
    from inferencer import InterleaveInferencer
    from modeling.autoencoder import load_ae
    from modeling.bagel import (
        Bagel,
        BagelConfig,
        Qwen2Config,
        Qwen2ForCausalLM,
        SiglipVisionConfig,
        SiglipVisionModel,
    )
    from modeling.qwen2 import Qwen2Tokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("BAGEL evaluation requires at least one CUDA GPU")
    visible_gpu_count = torch.cuda.device_count()
    if visible_gpu_count not in (1, 2):
        raise RuntimeError(
            "each evaluation process must see one or two GPUs; set "
            "CUDA_VISIBLE_DEVICES to one GPU or one two-GPU pair"
        )

    base_model_path = Path(base_model_path)
    checkpoint = resolve_checkpoint(checkpoint)
    llm_config = Qwen2Config.from_json_file(str(base_model_path / "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(str(base_model_path / "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    vae_model, vae_config = load_ae(
        local_path=str(base_model_path / "ae.safetensors")
    )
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

    tokenizer = Qwen2Tokenizer.from_pretrained(str(base_model_path))
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
    vae_max, vae_min, vae_stride = image_transform_sizes("ADAEVAL_VAE_TRANSFORM", (1024, 512, 16))
    vit_max, vit_min, vit_stride = image_transform_sizes("ADAEVAL_VIT_TRANSFORM", (980, 224, 14))
    print(f"image transforms: VAE max {vae_max} min {vae_min} stride {vae_stride}; "
          f"ViT max {vit_max} min {vit_min} stride {vit_stride}", flush=True)
    vae_transform = ImageTransform(
        max_image_size=vae_max,
        min_image_size=vae_min,
        image_stride=vae_stride,
    )
    vit_transform = ImageTransform(
        max_image_size=vit_max,
        min_image_size=vit_min,
        image_stride=vit_stride,
    )

    if visible_gpu_count == 1 and cpu_stage_single_gpu:
        print(
            "single-GPU full-model load: staging the complete BF16 visual-gen "
            "model on CPU, then moving it to cuda:0"
        )
        load_checkpoint_in_model(
            model,
            checkpoint=str(checkpoint),
            device_map={"": "cpu"},
            dtype=torch.bfloat16,
            strict=False,
        )
        model = model.to(torch.device("cuda:0"))
        model = dispatch_model(model, device_map={"": 0}, force_hooks=True).eval()
        vae_device = torch.device("cuda:0")
    else:
        max_memory = {
            device_index: max_memory_per_gpu
            for device_index in range(visible_gpu_count)
        }
        device_map = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
            dtype=torch.bfloat16,
        )
        same_device_modules = [
            "language_model.model.embed_tokens",
            "time_embedder",
            "latent_pos_embed",
            "vae2llm",
            "llm2vae",
            "connector",
            "vit_pos_embed",
        ]
        if "" not in device_map:
            input_module = same_device_modules[0]
            mapped_ancestors = [
                (module_name, device)
                for module_name, device in device_map.items()
                if input_module == module_name
                or input_module.startswith(module_name + ".")
            ]
            first_device = (
                max(mapped_ancestors, key=lambda item: len(item[0]))[1]
                if mapped_ancestors
                else (0 if visible_gpu_count == 1 else None)
            )
            if first_device is None:
                raise RuntimeError(
                    "could not determine the BAGEL input device from its device map"
                )
            for module_name in same_device_modules:
                if visible_gpu_count == 1 or module_name in device_map:
                    device_map[module_name] = first_device
        else:
            first_device = device_map[""]

        print(f"full visual-gen BF16 device map: {device_map}")
        model = load_checkpoint_and_dispatch(
            model,
            checkpoint=str(checkpoint),
            device_map=device_map,
            max_memory=max_memory,
            offload_folder=offload_folder,
            offload_buffers=True,
            dtype=torch.bfloat16,
            force_hooks=True,
            strict=False,
        ).eval()
        if isinstance(first_device, int):
            vae_device = torch.device(f"cuda:{first_device}")
        else:
            vae_device = torch.device(first_device)
        if vae_device.type != "cuda":
            raise RuntimeError(
                f"BAGEL visual generation must start on CUDA, got {vae_device}"
            )

    vae_model = vae_model.to(vae_device).eval()
    return InterleaveInferencer(
        model=model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        vae_transform=vae_transform,
        vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )


def decode_image(image_value):
    from data.data_utils import pil_img2rgb

    with Image.open(io.BytesIO(image_value["bytes"])) as image:
        return pil_img2rgb(image.copy())


def prompt_prefix_and_target(row):
    prefix = []
    first_target = None
    for segment in row["segments"]:
        segment_type = segment["type"]
        if segment_type == "assistant_text":
            first_target = segment["text"]
            break
        if segment_type in {"system_text", "user_text"}:
            prefix.append(("text", segment["text"]))
        elif segment_type == "input_image":
            prefix.append(("image", decode_image(segment["image"])))
        else:
            raise ValueError(
                f"unexpected {segment_type!r} before first assistant turn for "
                f"{row['pid']}:{row['variant']}"
            )
    if not prefix or first_target is None:
        raise ValueError(f"sample {row['pid']}:{row['variant']} has no first-turn target")
    return prefix, first_target


def parse_tool_call(text):
    result = {
        "has_tool_call_open": "<tool_call>" in text,
        "has_tool_call_close": "</tool_call>" in text,
        "json_valid": False,
        "schema_valid": False,
        "tool_name": None,
        "tool_call": None,
        "error": None,
    }
    match = TOOL_CALL_RE.search(text)
    if match is None:
        result["error"] = "missing closed tool_call block"
        return result
    try:
        tool_call = json.loads(match.group(1))
    except json.JSONDecodeError as error:
        result["error"] = f"invalid JSON: {error}"
        return result
    result["json_valid"] = True
    result["tool_call"] = tool_call
    if not isinstance(tool_call, dict):
        result["error"] = "tool call JSON is not an object"
        return result
    result["tool_name"] = tool_call.get("name")
    result["schema_valid"] = (
        isinstance(tool_call.get("name"), str)
        and bool(tool_call["name"])
        and isinstance(tool_call.get("parameters"), dict)
    )
    if not result["schema_valid"]:
        result["error"] = "expected non-empty name and parameters object"
    return result


def percentage(count, total):
    return 0.0 if total == 0 else round(100.0 * count / total, 2)


def evaluate(args):
    checkpoint = resolve_checkpoint(args.checkpoint or args.base_model_path)

    inferencer = load_vit_only_inferencer(
        base_model_path=args.base_model_path,
        checkpoint=checkpoint,
        max_memory_per_gpu=args.max_memory_per_gpu,
        offload_folder=None,
    )
    table = pq.read_table(args.test_parquet)
    if args.max_samples is not None:
        table = table.slice(0, args.max_samples)
    indexed_rows = list(enumerate(table.to_pylist()))
    rows = indexed_rows[args.shard_index :: args.num_shards]

    records = []
    for local_index, (sample_index, row) in enumerate(rows):
        prefix, target = prompt_prefix_and_target(row)
        context = inferencer.init_gen_context()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for content_type, content in prefix:
                if content_type == "text":
                    context = inferencer.update_context_text(content, context)
                else:
                    context = inferencer.update_context_image(
                        content,
                        context,
                        vae=False,
                        vit=True,
                    )
            output = inferencer.gen_text(
                context,
                max_length=args.max_new_tokens,
                do_sample=False,
                temperature=1.0,
            )

        generated = parse_tool_call(output)
        expected = parse_tool_call(target)
        generated["tool_name_matches_target"] = (
            generated["tool_name"] is not None
            and generated["tool_name"] == expected["tool_name"]
        )
        records.append({
            "sample_index": sample_index,
            "pid": row["pid"],
            "variant": row["variant"],
            "checkpoint": str(checkpoint),
            "output": output,
            "first_turn_target": target,
            "generated": generated,
            "expected_tool_name": expected["tool_name"],
        })
        print(
            f"[{local_index + 1}/{len(rows)}] {row['pid']} "
            f"tool_call={generated['has_tool_call_open']} "
            f"json={generated['json_valid']} schema={generated['schema_valid']}"
        )

    total = len(records)
    counts = {
        "tool_call_open": sum(item["generated"]["has_tool_call_open"] for item in records),
        "tool_call_closed": sum(
            item["generated"]["has_tool_call_open"]
            and item["generated"]["has_tool_call_close"]
            for item in records
        ),
        "json_valid": sum(item["generated"]["json_valid"] for item in records),
        "schema_valid": sum(item["generated"]["schema_valid"] for item in records),
        "tool_name_matches_target": sum(
            item["generated"]["tool_name_matches_target"] for item in records
        ),
    }
    summary = {
        "checkpoint": str(checkpoint),
        "base_model_path": str(args.base_model_path),
        "test_parquet": str(args.test_parquet),
        "num_samples": total,
        "counts": counts,
        "percentages": {key: percentage(value, total) for key, value in counts.items()},
        "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote per-sample outputs to {args.output}")
    print(f"wrote summary to {summary_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="SFT checkpoint file/directory. Omit to evaluate the base checkpoint.",
    )
    parser.add_argument("--test-parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-memory-per-gpu", default="34GiB")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.num_shards < 1:
        parser.error("--num-shards must be at least 1")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must satisfy 0 <= index < num-shards")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    return args


if __name__ == "__main__":
    evaluate(parse_args())
