"""One-sample parity check between native ThinkMorph and AdaEval.

The test loads one real AdaEval-VSP row, uses one shared full BAGEL inferencer
and one identical fused system prompt, then compares deterministic native
``interleave_inference`` output against the AdaEval ``ThinkMorphBagel`` adapter.
"""

import argparse
import hashlib
import io
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADA_ROOT = PROJECT_ROOT / "AdaReasoner"
for import_root in (PROJECT_ROOT / "ThinkMorph", ADA_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from eval_ada_toolcall import load_visual_gen_inferencer, resolve_checkpoint
from prompt_protocol import build_unified_system_prompt


DEFAULT_TOOL_DEFINITIONS = {
    "Point": {
        "type": "function",
        "function": {
            "name": "Point",
            "description": "Identify a point in an image from a description.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["image", "description"],
            },
        },
    },
    "Draw2DPath": {
        "type": "function",
        "function": {
            "name": "Draw2DPath",
            "description": "Draw directional path commands on an image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image": {"type": "string"},
                    "start_point": {"type": "array"},
                    "directions": {"type": "string"},
                },
                "required": ["image", "start_point", "directions"],
            },
        },
    },
}


def load_vsp_sample(dataset_name, split, sample_index):
    dataset_path = Path(dataset_name)
    if dataset_path.is_dir():
        filename = f"{split}-00000-of-00001.parquet"
        candidates = [dataset_path / "data" / filename, dataset_path / filename]
        parquet_path = next((path for path in candidates if path.is_file()), None)
        if parquet_path is None:
            raise FileNotFoundError(
                "could not find local split; checked "
                + ", ".join(str(path) for path in candidates)
            )
        dataset = load_dataset(
            "parquet", data_files={split: str(parquet_path)}, split=split
        )
    else:
        dataset = load_dataset(dataset_name, split=split)
    return dataset[sample_index]


def decode_image(value):
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict) and value.get("bytes"):
        with Image.open(io.BytesIO(value["bytes"])) as image:
            return image.convert("RGB")
    if isinstance(value, dict) and value.get("path"):
        with Image.open(value["path"]) as image:
            return image.convert("RGB")
    raise TypeError(f"unsupported image value: {type(value)!r}")


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def image_digest(image):
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def make_adapter(inferencer, system_prompt, args):
    from tool_server.tf_eval.models.thinkmorph_bagel import ThinkMorphBagel

    adapter = object.__new__(ThinkMorphBagel)
    adapter.enable_image_generation = True
    adapter.inferencer = inferencer
    adapter.model = inferencer.model
    adapter.system_prompt = system_prompt
    adapter.generation_config = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "temperature": 1.0,
    }
    adapter.generation_timeout_seconds = 0
    adapter.max_internal_image_rounds = args.max_internal_image_rounds
    adapter.image_generation_config = {
        "num_timesteps": args.image_num_timesteps,
        "timestep_shift": 3.0,
        "cfg_text_scale": 3.0,
        "cfg_img_scale": 1.5,
        "cfg_interval": (0.4, 1.0),
        "cfg_renorm_min": 0.0,
        "cfg_renorm_type": "global",
    }
    return adapter


def main(args):
    row = load_vsp_sample(args.dataset, args.split, args.sample_index)
    image = decode_image(row["image"])
    question = row["text"]
    rendered_definitions = {
        name: json.dumps(definition, ensure_ascii=False, separators=(",", ":"))
        for name, definition in DEFAULT_TOOL_DEFINITIONS.items()
    }
    system_prompt = build_unified_system_prompt(
        tool_definitions=rendered_definitions,
        enable_tools=True,
        enable_image_generation=True,
    )
    inferencer = load_visual_gen_inferencer(
        base_model_path=args.base_model_path,
        checkpoint=resolve_checkpoint(args.checkpoint),
        max_memory_per_gpu=args.max_memory_per_gpu,
        offload_folder=args.offload_folder,
        cpu_stage_single_gpu=args.cpu_stage_single_gpu,
    )

    reset_seed(args.seed)
    native_outputs = inferencer.interleave_inference(
        [image, question],
        system_prompt=system_prompt,
        max_think_token_n=args.max_new_tokens,
        do_sample=False,
        text_temperature=1.0,
        cfg_text_scale=3.0,
        cfg_img_scale=1.5,
        cfg_interval=(0.4, 1.0),
        timestep_shift=3.0,
        num_timesteps=args.image_num_timesteps,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        max_rounds=args.max_internal_image_rounds,
    )
    native_text = "".join(
        output for output in native_outputs if isinstance(output, str)
    )
    native_images = [
        output for output in native_outputs if isinstance(output, Image.Image)
    ]

    adapter = make_adapter(inferencer, system_prompt, args)
    conversation = adapter.generate_conversation_fn(question, [image])
    item = SimpleNamespace(
        meta_data={"idx": row.get("idx", args.sample_index)},
        conversation=conversation,
        model_response=[],
        image_history={"img_1": image},
        generated_image_keys=[],
    )
    reset_seed(args.seed)
    adapter.generate([item])
    adaeval_text = item.model_response[-1]
    adaeval_images = [
        item.image_history[key] for key in item.generated_image_keys
    ]

    text_equal = native_text == adaeval_text
    image_hashes_native = [image_digest(value) for value in native_images]
    image_hashes_adaeval = [image_digest(value) for value in adaeval_images]
    images_equal = image_hashes_native == image_hashes_adaeval
    result = {
        "idx": row.get("idx", args.sample_index),
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
        "text_equal": text_equal,
        "images_equal": images_equal,
        "native_text": native_text,
        "adaeval_text": adaeval_text,
        "native_image_sha256": image_hashes_native,
        "adaeval_image_sha256": image_hashes_adaeval,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not text_equal or not images_equal:
        raise SystemExit("ThinkMorph/AdaEval parity check failed")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        default="hitsmy/AdaEval-VSP",
    )
    parser.add_argument("--split", default="navigation_test")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--max-internal-image-rounds", type=int, default=3)
    parser.add_argument("--image-num-timesteps", type=int, default=50)
    parser.add_argument("--max-memory-per-gpu", default="40GiB")
    parser.add_argument("--offload-folder")
    parser.add_argument("--cpu-stage-single-gpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
