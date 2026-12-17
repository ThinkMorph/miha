# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import functools
import json
import os
import shlex
import subprocess
import wandb
import yaml
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import timedelta
from time import time

import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.utils.data import DataLoader
from transformers import HfArgumentParser, set_seed
from transformers.optimization import (
    Adafactor,
    get_constant_schedule_with_warmup,
    get_cosine_with_min_lr_schedule_with_warmup,
)

import itertools

from data.dataset_base import DataConfig, PackedDataset, collate_wrapper
from data.four_mode_dataset import FourModePackedDataset, ShufflePackDataset, merged_rank_packs
from data.exact_single_route_dataset import ExactSingleRoutePackedDataset, normalize_exact_ce
from data.four_mode import (
    IMAGE_TARGET_MODES, MODES, MIX_STATE_KEY, REQUIRED_MODES, ProportionalModePlan,
    batch_mode_index, parse_mode_rows,
)
from data.data_utils import add_special_tokens
from modeling.autoencoder import load_ae
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from train.train_utils import (
    create_logger,
    get_latest_ckpt,
    load_checkpoint_retention_state,
    retain_last_and_best_checkpoints,
)
from train.fsdp_utils import (
    FSDPCheckpoint, FSDPConfig, grad_checkpoint_check_fn, fsdp_wrapper, 
    fsdp_ema_setup, fsdp_ema_update,
)
from train.checkpoint_utils import resolve_checkpoint_float_dtype
from train.trajectory_packing import (
    answer_positions, answer_route_scales, decision_positions, marked_answer_positions, merge_trajectory_batches,
    needed_groups, refine_groups, round_groups, round_scales,
    route_scales, split_into_groups, token_weights,
)
from train.async_checkpoint import AsyncModelWriter


@dataclass
class ModelArguments:
    model_path: str = field(
        default="hf/BAGEL-7B-MoT",
        metadata={"help": "Path of the pretrained BAGEL model."}
    )
    llm_path: str = field(
        default="hf/Qwen2.5-0.5B-Instruct/",
        metadata={"help": "Path or HuggingFace repo ID of the pretrained Qwen2-style language model."}
    )
    llm_qk_norm: bool = field(
        default=True,
        metadata={"help": "Enable QK LayerNorm (qk_norm) inside the attention blocks."}
    )
    tie_word_embeddings: bool = field(
        default=False,
        metadata={"help": "Share input and output word embeddings (tied embeddings)."}
    )
    layer_module: str = field(
        default="Qwen2MoTDecoderLayer",
        metadata={"help": "Python class name of the decoder layer to instantiate."}
    )
    vae_path: str = field(
        default="flux/vae/ae.safetensors",
        metadata={"help": "Path to the pretrained VAE checkpoint for latent-space image generation."}
    )
    vit_path: str = field(
        default="hf/siglip-so400m-14-980-flash-attn2-navit/",
        metadata={"help": "Path or repo ID of the SigLIP Vision Transformer used for image understanding."}
    )
    max_latent_size: int = field(
        default=32,
        metadata={"help": "Maximum latent grid size (patches per side) for the VAE latent tensor."}
    )
    latent_patch_size: int = field(
        default=2,
        metadata={"help": "Spatial size (in VAE pixels) covered by each latent patch."}
    )
    vit_patch_size: int = field(
        default=14,
        metadata={"help": "Patch size (pixels) for the Vision Transformer encoder."}
    )
    vit_max_num_patch_per_side: int = field(
        default=70,
        metadata={"help": "Maximum number of ViT patches along one image side after cropping / resize."}
    )
    connector_act: str = field(
        default="gelu_pytorch_tanh",
        metadata={"help": "Activation function used in the latent-to-text connector MLP."}
    )
    interpolate_pos: bool = field(
        default=False,
        metadata={"help": "Interpolate positional embeddings when image resolution differs from pre-training."}
    )
    vit_select_layer: int = field(
        default=-2,
        metadata={"help": "Which hidden layer of the ViT to take as the visual feature (negative = from the end)."}
    )
    vit_rope: bool = field(
        default=False,
        metadata={"help": "Replace ViT positional encodings with RoPE."}
    )

    text_cond_dropout_prob: float = field(
        default=0.1,
        metadata={"help": "Probability of dropping text embeddings during training."}
    )
    vae_cond_dropout_prob: float = field(
        default=0.3,
        metadata={"help": "Probability of dropping VAE latent inputs during training."}
    )
    vit_cond_dropout_prob: float = field(
        default=0.3,
        metadata={"help": "Probability of dropping ViT visual features during training."}
    )


@dataclass
class DataArguments:
    dataset_config_file: str = field(
        default="data/configs/example.yaml",
        metadata={"help": "YAML file specifying dataset groups, weights, and preprocessing rules."}
    )
    validation_dataset_config_file: str = field(
        default=None,
        metadata={"help": "Optional YAML file for validation data used to select the best checkpoint."}
    )
    validation_steps: int = field(
        default=0,
        metadata={"help": "Number of packed validation batches per checkpoint; zero disables validation."}
    )
    distributed_validation: bool = field(
        default=False,
        metadata={"help": "Shard validation row groups across ranks instead of evaluating a full duplicate on every rank."}
    )
    prefetch_factor: int = field(
        default=2,
        metadata={"help": "How many batches each DataLoader worker pre-loads in advance."}
    )
    num_workers: int = field(
        default=4,
        metadata={"help": "Number of background workers for the PyTorch DataLoader."}
    )
    max_num_tokens_per_sample: int = field(
        default=16384,
        metadata={"help": "Maximum tokens allowed in one raw sample; longer samples are skipped."}
    )
    max_num_tokens: int = field(
        default=36864,
        metadata={"help": "Hard limit on tokens in a packed batch; flush if adding a sample would exceed it."}
    )
    prefer_buffer_before: int = field(
        default=16384,
        metadata={"help": "While batch length is below this, pop from the overflow buffer before new sampling."}
    )
    max_buffer_size: int = field(
        default=50,
        metadata={"help": "Maximum number of oversized samples kept in the overflow buffer."}
    )
    max_num_samples_per_batch: int = field(
        default=None,
        metadata={"help": "Optional cap on raw trajectories in each packed device batch."}
    )
    data_seed: int = field(
        default=42,
        metadata={"help": "Seed used when shuffling / sampling data shards to ensure reproducibility."}
    )


@dataclass
class TrainingArguments:
    # --- modality switches ---
    visual_gen: bool = field(
        default=True,
        metadata={"help": "Train image generation branch."}
    )
    visual_und: bool = field(
        default=True,
        metadata={"help": "Train image understanding branch."}
    )

    # --- bookkeeping & logging ---
    results_dir: str = field(
        default="results",
        metadata={"help": "Root directory for logs."}
    )
    checkpoint_dir: str = field(
        default="results/checkpoints",
        metadata={"help": "Root directory for model checkpoints."}
    )
    wandb_project: str = field(
        default="bagel",
        metadata={"help": "Weights & Biases project name."}
    )
    wandb_name: str = field(
        default="run",
        metadata={"help": "Name shown in the Weights & Biases UI for this run."}
    )
    wandb_runid: str = field(
        default="0",
        metadata={"help": "Unique identifier to resume a previous W&B run, if desired."}
    )
    wandb_resume: str = field(
        default="allow",
        metadata={"help": "W&B resume mode: 'allow', 'must', or 'never'."}
    )
    wandb_offline: bool = field(
        default=False,
        metadata={"help": "Run W&B in offline mode (logs locally, sync later)."}
    )

    # --- reproducibility & resume ---
    global_seed: int = field(
        default=4396,
        metadata={"help": "Base random seed; actual seed is offset by rank for DDP."}
    )
    auto_resume: bool = field(
        default=False,
        metadata={"help": "Automatically pick up the latest checkpoint found in checkpoint_dir."}
    )
    resume_from: str = field(
        default=None,
        metadata={"help": "Explicit checkpoint path to resume from (overrides auto_resume)." }
    )
    resume_model_only: bool = field(
        default=False,
        metadata={"help": "Load only model weights, ignoring optimizer/scheduler states."}
    )
    finetune_from_ema: bool = field(
        default=False,
        metadata={"help": "When resume_model_only=True, load the EMA (exponential moving average) weights instead of raw weights."}
    )
    finetune_from_hf: bool = field(
        default=False,
        metadata={"help": "Whether finetune from HugginFace model."}
    )

    # --- reporting frequency ---
    log_every: int = field(
        default=10,
        metadata={"help": "Print / log every N training steps."}
    )
    save_every: int = field(
        default=2000,
        metadata={"help": "Save a checkpoint every N training steps."}
    )
    save_at_end: bool = field(
        default=True,
        metadata={"help": "Save/validate at total_steps even when it is not a save_every boundary."}
    )
    save_steps: str = field(
        default="",
        metadata={
            "help": (
                "Comma-separated optimizer steps whose checkpoints are written and kept (e.g. chosen epochs). "
                "Empty: write one at every save_every boundary and keep only last and best. When set, validation "
                "still runs at every save_every boundary, a checkpoint is written only at these steps and at the "
                "end of the run (so an interrupted allocation can resume), these steps are never deleted, and an "
                "end-of-run checkpoint outside them is removed once a later one is written; best is chosen among "
                "written checkpoints."
            )
        },
    )
    keep_epoch_weights: bool = field(
        default=False,
        metadata={
            "help": "Keep model.safetensors for every saved step instead of deleting "
                    "superseded checkpoints outright. Only the resume-only files "
                    "(optimizer shards, ema, scheduler, data_status) are reclaimed, so "
                    "a per-epoch evaluation can still read that epoch's weights hours "
                    "later, after a queued eval job finally starts."
        }
    )
    checkpoint_eval_command: str = field(
        default="",
        metadata={
            "help": "Command run on rank 0 after each checkpoint is validated and "
                    "retained, with the checkpoint directory, the step and 1/0 for "
                    "'this is currently the best checkpoint' appended as arguments. "
                    "Intended for submitting an evaluation job. Its failure is logged "
                    "and never interrupts training."
        }
    )
    total_steps: int = field(
        default=500_000,
        metadata={"help": "Total number of optimizer steps to train for."}
    )
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={"help": "Number of per-device microbatches accumulated per optimizer step."}
    )
    trajectories_per_device_step: int = field(
        default=1,
        metadata={
            "help": (
                "Number of independent single-trajectory forward/backward passes "
                "accumulated per device step. Trajectories are never packed or "
                "kept in one autograd graph."
            )
        },
    )
    pack_trajectories: bool = field(
        default=False,
        metadata={
            "help": (
                "Run all trajectories of a rank's optimizer step (every accumulation round and slot) in as few "
                "packed forwards as fit pack_max_tokens, each token weighted by its own round's denominator, so "
                "the objective equals the independent-slot loop (train/trajectory_packing.py)."
            )
        },
    )
    ce_normalization: str = field(
        default="token",
        metadata={
            "help": (
                "Packed four-mode objective. 'token': every CE (MSE) token of a round by the round's token count. "
                "'route': L = sum_m c_m/C * L_m, each mode's CE and MSE averaged over that mode's tokens of the round "
                "(c_m its trajectories, C all). 'route_decision': as 'route' for the content tokens, while the route "
                "decision tokens (first answer token; the two tokens from the '>' of the first '</think>') keep the "
                "'token' weight. 'token_answer_route': 'token' except the answer tokens of answer_only "
                "trajectories, averaged and weighted by the round's answer_only share (train/trajectory_packing.py). "
                "'token_answer_span': the same objective, but the weighted tokens are the ones the data marks "
                "(answer_from of the answer_only assistant_text: the answer after '<answer' through the end-of-turn "
                "label), so the stop is weighted with the answer and no token is parsed during training."
            )
        },
    )
    pack_max_tokens: int = field(
        default=32768,
        metadata={"help": "Token budget of one packed forward; a step that does not fit is split, on every rank alike."}
    )
    pack_by_round: bool = field(
        default=False,
        metadata={
            "help": (
                "With pack_trajectories: one packed forward per accumulation round (a rank's trajectories_per_device_"
                "step trajectories of that round), split only when over pack_max_tokens, instead of as few forwards "
                "as fit (joint run 2026-10-26). The objective is unchanged."
            )
        },
    )
    async_model_saves: bool = field(
        default=False,
        metadata={
            "help": (
                "Save steps other than the end of the run write model.safetensors only (no optimizer, scheduler or "
                "data state), gathered to rank 0's memory and written by a background thread while training goes on; "
                "they never become checkpoints/last. The end of the run saves the full state as before (joint run "
                "2026-10-26: \"除了最后一个 epoch，其他 epoch 只写入参数\")."
            )
        },
    )
    pack_check: bool = field(
        default=False,
        metadata={
            "help": (
                "GPU check, no training: on the first optimizer step's batches compare the independent-slot loop "
                "with the packed path (losses and gradients, noise fixed to zero), time both, measure the memory "
                "of one pack_max_tokens forward, write pack_check.json to results_dir and exit."
            )
        },
    )

    # --- optimization & scheduler ---
    warmup_steps: int = field(
        default=2000,
        metadata={"help": "Linear warm-up steps before applying the main LR schedule."}
    )
    lr_scheduler: str = field(
        default="constant",
        metadata={"help": "Type of LR schedule: 'constant' or 'cosine'."}
    )
    lr: float = field(
        default=1e-4,
        metadata={"help": "Peak learning rate after warm-up."}
    )
    optimizer: str = field(
        default="adamw",
        metadata={"help": "Optimizer implementation: adamw, adamw8bit, or adafactor."}
    )
    max_unclipped_grad_norm: float = field(
        default=10000.0,
        metadata={"help": "Abort before optimizer.step when the global pre-clipping gradient norm exceeds this value; <=0 disables the guard."}
    )
    max_train_loss: float = field(
        default=1000.0,
        metadata={"help": "Abort before backward when the globally largest normalized local objective exceeds this value; <=0 disables the guard."}
    )
    min_lr: float = field(
        default=1e-7,
        metadata={"help": "Minimum learning rate for cosine schedule (ignored for constant)."}
    )
    beta1: float = field(
        default=0.9,
        metadata={"help": "AdamW β₁ coefficient."}
    )
    beta2: float = field(
        default=0.95,
        metadata={"help": "AdamW β₂ coefficient."}
    )
    eps: float = field(
        default=1e-15,
        metadata={"help": "AdamW ε for numerical stability."}
    )
    ema: float = field(
        default=0.9999,
        metadata={"help": "Decay rate for the exponential moving average of model weights."}
    )
    enable_ema: bool = field(
        default=False,
        metadata={"help": "Maintain and checkpoint an EMA replica during training."}
    )
    checkpoint_model_dtype: str = field(
        default="bfloat16",
        metadata={
            "help": (
                "Floating-point dtype used by model.safetensors (and EMA when enabled): "
                "bfloat16 or float32. Optimizer state keeps its native dtype."
            )
        },
    )
    max_grad_norm: int = field(
        default=1.0,
        metadata={"help": "Gradient clipping threshold (L2 norm)."}
    )
    timestep_shift: float = field(
        default=1.0,
        metadata={"help": "Shift applied to diffusion timestep indices (for latent prediction)."}
    )
    mse_weight: float = field(
        default=1.0,
        metadata={"help": "Scaling factor for the image-reconstruction MSE loss term."}
    )
    ce_weight: float = field(
        default=1.0,
        metadata={"help": "Scaling factor for the language cross-entropy loss term."}
    )
    ce_loss_reweighting: bool = field(
        default=False,
        metadata={"help": "Reweight CE loss by token importance (provided via ce_loss_weights)."}
    )
    single_route_exact_epoch: bool = field(default=False)
    single_route_train_rows: int = field(default=0)
    single_route_validation_rows: int = field(default=0)
    four_mode_mixing: bool = field(
        default=False,
        metadata={"help": "Mix the four_mode_switch pools; per-step quotas follow their accepted rows."}
    )
    four_mode_train_rows: str = field(
        default="",
        metadata={"help": "Accepted train trajectories per epoch as answer,text,tool,generation,switch."}
    )
    four_mode_validation_rows: str = field(
        default="",
        metadata={"help": "Accepted validation trajectories as answer,text,tool,generation,switch."}
    )
    four_mode_short_ramp: float = field(
        default=0.0,
        metadata={"help": "Scale answer/text quotas from 1-r to 1+r within each epoch; 0 keeps them uniform."}
    )
    four_mode_sampler: str = field(
        default="stratified",
        metadata={"help": "stratified: per-step route quotas proportional to the pools (ProportionalModePlan). "
                          "shuffle_pack (2026-10-31): every rank walks a random permutation of all its rows and "
                          "fills one pack of at most shuffle_pack_tokens per accumulation round; no route quotas."}
    )
    shuffle_pack_only_mode: str = field(
        default="",
        metadata={"help": "shuffle_pack: pack only this pool (a single-route model at 32k, user 2026-11-06). "
                          "The route plan logged above stays that of all the pools; it is not used for sampling."}
    )
    shuffle_pack_tokens: int = field(
        default=32768,
        metadata={"help": "shuffle_pack: token budget of one rank's pack (one forward) per accumulation round."}
    )
    expected_num_tokens: int = field(
        default=32768,
        metadata={"help": "Soft target token count; yield the batch once it reaches or exceeds this size."}
    )

    # --- distributed training / FSDP ---
    num_replicate: int = field(
        default=1,
        metadata={"help": "Number of model replicas per GPU rank for tensor parallelism."}
    )
    num_shard: int = field(
        default=8,
        metadata={"help": "Number of parameter shards when using FSDP HYBRID_SHARD."}
    )
    sharding_strategy: str = field(
        default="HYBRID_SHARD",
        metadata={"help": "FSDP sharding strategy: FULL_SHARD, SHARD_GRAD_OP, HYBRID_SHARD, etc."}
    )
    backward_prefetch: str = field(
        default="BACKWARD_PRE",
        metadata={"help": "FSDP backward prefetch strategy (BACKWARD_PRE or NO_PREFETCH)."}
    )
    cpu_offload: bool = field(
        default=False,
        metadata={"help": "Enable FSDP parameter offload to CPU."}
    )

    # --- module freezing ---
    freeze_llm: bool = field(
        default=False,
        metadata={"help": "Keep language-model weights fixed (no gradient updates)."}
    )
    freeze_vit: bool = field(
        default=False,
        metadata={"help": "Keep ViT weights fixed during training."}
    )
    freeze_vae: bool = field(
        default=True,
        metadata={"help": "Keep VAE weights fixed; only predict latents, don’t fine-tune encoder/decoder."}
    )
    freeze_und: bool = field(
        default=False,
        metadata={"help": "Freeze the visual understanding connector layers."}
    )
    copy_init_moe: bool = field(
        default=True,
        metadata={"help": "Duplicate initial MoE experts so each has identical initialisation."}
    )
    use_flex: bool = field(
        default=False,
        metadata={"help": "Enable FLEX (flash-ext friendly) packing algorithm for sequence data."}
    )


def run_checkpoint_eval_command(command, checkpoint_dir, step, is_best, logger):
    """Hand a freshly validated checkpoint to an external evaluation submitter.

    This runs on rank 0 only. Training has already completed the expensive part
    of this step, so nothing here is allowed to raise: a missing launcher,
    a full queue or a typo in the command must cost an evaluation, not the run.
    """
    if not command:
        return
    checkpoint_path = os.path.join(checkpoint_dir, f"{int(step):07d}")
    argv = shlex.split(command) + [checkpoint_path, str(int(step)), "1" if is_best else "0"]
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - never interrupt training
        logger.info(f"Checkpoint eval command failed to launch: {type(exc).__name__}: {exc}")
        return
    output = (completed.stdout or "").strip()
    errors = (completed.stderr or "").strip()
    if completed.returncode == 0:
        logger.info(f"Checkpoint eval command submitted for step {step:07d}: {output}")
    else:
        logger.info(
            f"Checkpoint eval command exited {completed.returncode} for step {step:07d}: "
            f"{errors or output}"
        )


def main():
    assert torch.cuda.is_available()
    dist.init_process_group("nccl", timeout=timedelta(hours=1))
    device = dist.get_rank() % torch.cuda.device_count()
    torch.cuda.set_device(device)
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if training_args.four_mode_mixing:
        if training_args.ce_loss_reweighting:
            raise ValueError("Balanced sampling uses the shared token CE; segment-length reweighting must be disabled")
        if not training_args.visual_gen or not training_args.visual_und:
            raise ValueError("Four-mode training requires both visual branches")
        if not data_args.distributed_validation:
            raise ValueError("Four-mode validation must use distributed_validation=True")
        four_mode_train_rows = parse_mode_rows(training_args.four_mode_train_rows)
        four_mode_validation_rows = parse_mode_rows(training_args.four_mode_validation_rows)
        # The loaders build the same plan; the trainer checks every round against it.
        train_mode_plan = ProportionalModePlan(
            four_mode_train_rows, dist.get_world_size(),
            training_args.trajectories_per_device_step,
            training_args.gradient_accumulation_steps,
            data_args.data_seed, training_args.four_mode_short_ramp,
        )
    if training_args.four_mode_sampler not in ("stratified", "shuffle_pack"):
        raise ValueError(f"Unknown --four_mode_sampler {training_args.four_mode_sampler!r}")
    shuffle_pack = training_args.four_mode_sampler == "shuffle_pack"
    if shuffle_pack:
        if not (training_args.four_mode_mixing and training_args.pack_trajectories):
            raise ValueError("shuffle_pack needs --four_mode_mixing True and --pack_trajectories True")
        if training_args.pack_check or training_args.ce_normalization != "token":
            raise ValueError("shuffle_pack trains the token objective and has no pack check")
        if data_args.validation_steps > 0:
            raise ValueError("shuffle_pack has no validation sampler; pass --validation_steps 0")
        if training_args.shuffle_pack_tokens <= 0:
            raise ValueError("--shuffle_pack_tokens must be positive")
        if training_args.shuffle_pack_tokens > training_args.pack_max_tokens and not training_args.pack_by_round:
            raise ValueError("--shuffle_pack_tokens above --pack_max_tokens needs --pack_by_round True")

    # Setup logging:
    if dist.get_rank() == 0:
        os.makedirs(training_args.results_dir, exist_ok=True)
        os.makedirs(training_args.checkpoint_dir, exist_ok=True)
        logger = create_logger(training_args.results_dir, dist.get_rank())
        wandb.init(
            project=training_args.wandb_project, 
            id=f"{training_args.wandb_name}-run{training_args.wandb_runid}", 
            name=training_args.wandb_name, 
            resume=training_args.wandb_resume,
            mode="offline" if training_args.wandb_offline else "online"
        )
        wandb.config.update(training_args)
        wandb.config.update(model_args)
        wandb.config.update(data_args)
    else:
        logger = create_logger(None, dist.get_rank())
    dist.barrier()
    # Create the auxiliary CPU group only after the known-good Frozen Lake
    # initialization path has established the default NCCL communicator.
    # Python object collectives on NCCL otherwise serialize through CUDA.
    checkpoint_object_group = dist.new_group(
        backend="gloo",
        timeout=timedelta(hours=1),
    )
    logger.info(f'Training arguments {training_args}')
    logger.info(f'Model arguments {model_args}')
    logger.info(f'Data arguments {data_args}')

    # prepare auto resume logic:
    if training_args.auto_resume:
        resume_from = get_latest_ckpt(training_args.checkpoint_dir)
        if resume_from is None:
            resume_from = training_args.resume_from
            resume_model_only = training_args.resume_model_only
            if resume_model_only:
                finetune_from_ema = training_args.finetune_from_ema
            else:
                finetune_from_ema = False
        else:
            resume_model_only = False
            finetune_from_ema = False
    else:
        resume_from = training_args.resume_from
        resume_model_only = training_args.resume_model_only
        if resume_model_only:
            finetune_from_ema = training_args.finetune_from_ema
        else:
            finetune_from_ema = False

    # Set seed:
    seed = training_args.global_seed * dist.get_world_size() + dist.get_rank()
    set_seed(seed)

    # Setup model:
    if training_args.finetune_from_hf:
        llm_config = Qwen2Config.from_json_file(os.path.join(model_args.model_path, "llm_config.json"))
    else:
        llm_config = Qwen2Config.from_pretrained(model_args.llm_path)
    llm_config.layer_module = model_args.layer_module
    llm_config.qk_norm = model_args.llm_qk_norm
    llm_config.tie_word_embeddings = model_args.tie_word_embeddings
    llm_config.freeze_und = training_args.freeze_und
    if training_args.finetune_from_hf:
        language_model = Qwen2ForCausalLM(llm_config)
    else:
        language_model = Qwen2ForCausalLM.from_pretrained(model_args.llm_path, config=llm_config)
    if training_args.copy_init_moe:
        language_model.init_moe()

    if training_args.visual_und:  
        if training_args.finetune_from_hf:
            vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_args.model_path, "vit_config.json"))
        else:
            vit_config = SiglipVisionConfig.from_pretrained(model_args.vit_path)
        vit_config.num_hidden_layers = vit_config.num_hidden_layers + 1 + model_args.vit_select_layer
        vit_config.rope = model_args.vit_rope
        if training_args.finetune_from_hf:
            vit_model = SiglipVisionModel(vit_config)
        else:
            vit_model = SiglipVisionModel.from_pretrained(model_args.vit_path, config=vit_config)

    if training_args.visual_gen:
        vae_model, vae_config = load_ae(
            local_path=os.path.join(model_args.model_path, "ae.safetensors") 
            if training_args.finetune_from_hf else model_args.vae_path
        )

    config = BagelConfig(
        visual_gen=training_args.visual_gen,
        visual_und=training_args.visual_und,
        llm_config=llm_config, 
        vit_config=vit_config if training_args.visual_und else None,
        vae_config=vae_config if training_args.visual_gen else None,
        latent_patch_size=model_args.latent_patch_size,
        max_latent_size=model_args.max_latent_size,
        vit_max_num_patch_per_side=model_args.vit_max_num_patch_per_side,
        connector_act=model_args.connector_act,
        interpolate_pos=model_args.interpolate_pos,
        timestep_shift=training_args.timestep_shift,
    )
    model = Bagel(
        language_model, 
        vit_model if training_args.visual_und else None, 
        config
    )

    if training_args.visual_und:
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    # Setup tokenizer for model:
    tokenizer = Qwen2Tokenizer.from_pretrained(model_args.model_path if training_args.finetune_from_hf else model_args.llm_path)
    tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)
    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
        model.config.llm_config.vocab_size = len(tokenizer)
        model.language_model.config.vocab_size = len(tokenizer)

    # maybe freeze something:
    if training_args.freeze_vae and training_args.visual_gen:
        for param in vae_model.parameters():
            param.requires_grad = False
    if training_args.freeze_llm:
        model.language_model.eval()
        for param in model.language_model.parameters():
            param.requires_grad = False
    if training_args.freeze_vit and training_args.visual_und:
        model.vit_model.eval()
        for param in model.vit_model.parameters():
            param.requires_grad = False
    if not training_args.visual_gen:
        # MoT generation experts receive no tokens in understanding-only SFT.
        # Freeze them explicitly so they cannot create unused gradients or
        # Adam states during the first optimizer step.
        for name, param in model.language_model.named_parameters():
            if "moe_gen" in name:
                param.requires_grad = False

    # Setup FSDP and load pretrained model:
    fsdp_config = FSDPConfig(
        sharding_strategy=training_args.sharding_strategy,
        backward_prefetch=training_args.backward_prefetch,
        cpu_offload=training_args.cpu_offload,
        num_replicate=training_args.num_replicate,
        num_shard=training_args.num_shard,
    )
    checkpoint_model_dtype = resolve_checkpoint_float_dtype(
        training_args.checkpoint_model_dtype
    )
    ema_model = deepcopy(model) if training_args.enable_ema else None
    model, ema_model = FSDPCheckpoint.try_load_ckpt(
        resume_from, logger, model, ema_model, resume_from_ema=finetune_from_ema
    )
    if ema_model is not None:
        ema_model = fsdp_ema_setup(ema_model, fsdp_config)
    fsdp_model = fsdp_wrapper(model, fsdp_config)
    apply_activation_checkpointing(
        fsdp_model, 
        checkpoint_wrapper_fn=functools.partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
        ), 
        check_fn=grad_checkpoint_check_fn
    )

    if dist.get_rank() == 0:
        trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
        frozen_params = sum(param.numel() for param in model.parameters() if not param.requires_grad)
        logger.info(
            f"Model parameters: {trainable_params:,} trainable, "
            f"{frozen_params:,} frozen"
        )

    # Setup optimizer and scheduler
    trainable_parameters = (
        param for param in fsdp_model.parameters() if param.requires_grad
    )
    if training_args.optimizer == "adamw8bit":
        import bitsandbytes as bnb

        if training_args.eps < 1e-6:
            raise ValueError(
                "adamw8bit with eps < 1e-6 is numerically unsafe for sparse, "
                "alternating MoT gradients; use adafactor or a larger epsilon"
            )

        optimizer = bnb.optim.AdamW8bit(
            trainable_parameters,
            lr=training_args.lr,
            betas=(training_args.beta1, training_args.beta2),
            eps=training_args.eps,
            weight_decay=0,
            min_8bit_size=4096,
            block_wise=True,
        )
    elif training_args.optimizer == "adafactor":
        optimizer = Adafactor(
            trainable_parameters,
            lr=training_args.lr,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=None,
            weight_decay=0,
        )
    elif training_args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=training_args.lr,
            betas=(training_args.beta1, training_args.beta2),
            eps=training_args.eps,
            weight_decay=0,
            # The foreach implementation materializes temporary tensor lists
            # and raises the first-step peak on 44 GiB A40 GPUs.
            foreach=False,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {training_args.optimizer!r}")
    if training_args.lr_scheduler == 'cosine':
        scheduler = get_cosine_with_min_lr_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=training_args.warmup_steps,
            num_training_steps=training_args.total_steps,
            min_lr=training_args.min_lr,
        )
    elif training_args.lr_scheduler == 'constant':
        scheduler = get_constant_schedule_with_warmup(
            optimizer=optimizer, num_warmup_steps=training_args.warmup_steps
        )
    else:
        raise ValueError

    # maybe resume optimizer, scheduler, and train_steps
    if resume_model_only:
        train_step = 0
        data_status = None
    else:
        optimizer, scheduler, train_step, data_status = FSDPCheckpoint.try_load_train_state(
            resume_from, optimizer, scheduler, fsdp_config, 
        )

    # 11-08: SHUFFLE_PACK_FRESH_DATA_ON_RESUME=1 resumes model/optimizer/scheduler/step of a shuffle_pack run, with a fresh
    # data permutation (--data_seed) since shuffle_pack cannot restore its data position.
    dataset_completed_steps = train_step
    if (training_args.four_mode_sampler == "shuffle_pack" and train_step
            and os.environ.get("SHUFFLE_PACK_FRESH_DATA_ON_RESUME") == "1"):
        logger.info(f"shuffle_pack resume at step {train_step}: data position not restored; fresh permutation, "
                    f"data seed {data_args.data_seed}")
        data_status = None
        dataset_completed_steps = 0
    # Setup packed dataloader
    with open(data_args.dataset_config_file, "r") as stream:
        dataset_meta = yaml.safe_load(stream)
    dataset_config = DataConfig(grouped_datasets=dataset_meta)
    if training_args.visual_und:
        dataset_config.vit_patch_size = model_args.vit_patch_size
        dataset_config.max_num_patch_per_side = model_args.vit_max_num_patch_per_side
    if training_args.visual_gen:
        vae_image_downsample = model_args.latent_patch_size * vae_config.downsample
        dataset_config.vae_image_downsample = vae_image_downsample
        dataset_config.max_latent_size = model_args.max_latent_size
        dataset_config.text_cond_dropout_prob = model_args.text_cond_dropout_prob
        dataset_config.vae_cond_dropout_prob = model_args.vae_cond_dropout_prob
        dataset_config.vit_cond_dropout_prob = model_args.vit_cond_dropout_prob
    if training_args.single_route_exact_epoch and training_args.four_mode_mixing:
        raise ValueError('Single-route exact epochs and four-mode mixing are mutually exclusive')
    dataset_class = (ExactSingleRoutePackedDataset if training_args.single_route_exact_epoch
                     else ShufflePackDataset if shuffle_pack
                     else FourModePackedDataset if training_args.four_mode_mixing else PackedDataset)
    mixture_kwargs = {}
    validation_mixture_kwargs = {}
    if training_args.four_mode_mixing:
        mixture_kwargs = dict(
            trajectories=training_args.trajectories_per_device_step,
            accumulation=training_args.gradient_accumulation_steps,
            objective=dict(ce_normalization="token",
                           ce_weight=training_args.ce_weight, mse_weight=training_args.mse_weight),
            mode_rows=four_mode_train_rows,
            short_ramp=training_args.four_mode_short_ramp,
        )
        # Each validation step holds every mode and one pass covers each pool once.
        validation_mixture_kwargs = dict(mixture_kwargs, accumulation=1,
                                         mode_rows=four_mode_validation_rows, short_ramp=0)
        first_epoch = []
        for step in range(train_mode_plan.epoch_steps):
            rounds = [train_mode_plan.round_counts(step, index)
                      for index in range(training_args.gradient_accumulation_steps)]
            first_epoch.append([sum(column) for column in zip(*rounds)])
        ranges = {mode: (min(counts[index] for counts in first_epoch),
                         max(counts[index] for counts in first_epoch))
                  for index, mode in enumerate(MODES)}
        logger.info(
            f"Four-mode plan: accepted rows {dict(zip(MODES, four_mode_train_rows))}, "
            f"{train_mode_plan.epoch_steps} steps per epoch, short_ramp "
            f"{training_args.four_mode_short_ramp}, per-step trajectories {ranges}"
        )
        if shuffle_pack:
            mixture_kwargs["pack_tokens"] = training_args.shuffle_pack_tokens
            mixture_kwargs["only_mode"] = training_args.shuffle_pack_only_mode
            logger.info(
                f"shuffle_pack: the plan above is NOT used for sampling; each rank packs a random permutation of "
                f"its rows into packs of at most {training_args.shuffle_pack_tokens} tokens, one pack per "
                f"accumulation round ({training_args.gradient_accumulation_steps} per optimizer step)"
            )
    if training_args.single_route_exact_epoch:
        mixture_kwargs = dict(trajectories=training_args.trajectories_per_device_step,
            accumulation=training_args.gradient_accumulation_steps,
            num_rows=training_args.single_route_train_rows,
            objective=dict(ce_normalization='token', ce_weight=training_args.ce_weight,
                           mse_weight=training_args.mse_weight))
        validation_mixture_kwargs = dict(mixture_kwargs, accumulation=1,
            num_rows=training_args.single_route_validation_rows)
    data_ranks = int(os.environ.get("SHUFFLE_PACK_DATA_RANKS", "1"))
    if data_ranks < 1 or (data_ranks > 1 and not (shuffle_pack and dist.get_world_size() == 1)):
        raise ValueError("SHUFFLE_PACK_DATA_RANKS above 1 needs the shuffle_pack sampler on one process")
    if data_ranks > 1 and training_args.trajectories_per_device_step % data_ranks:
        raise ValueError("--trajectories_per_device_step must be a multiple of SHUFFLE_PACK_DATA_RANKS")
    train_loaders = []
    for data_rank in range(data_ranks):
        rank_kwargs = dict(mixture_kwargs, completed_steps=dataset_completed_steps) if mixture_kwargs else {}
        if data_ranks > 1:
            rank_kwargs["trajectories"] = training_args.trajectories_per_device_step // data_ranks
        train_dataset = dataset_class(
            dataset_config,
            tokenizer=tokenizer,
            special_tokens=new_token_ids,
            local_rank=data_rank if data_ranks > 1 else dist.get_rank(),
            world_size=data_ranks if data_ranks > 1 else dist.get_world_size(),
            num_workers=data_args.num_workers,
            expected_num_tokens=training_args.expected_num_tokens,
            max_num_tokens_per_sample=data_args.max_num_tokens_per_sample,
            max_num_tokens=data_args.max_num_tokens,
            max_buffer_size=data_args.max_buffer_size,
            max_num_samples_per_batch=data_args.max_num_samples_per_batch,
            prefer_buffer_before=data_args.prefer_buffer_before,
            interpolate_pos=model_args.interpolate_pos,
            use_flex=training_args.use_flex,
            data_status=data_status,
            **rank_kwargs,
        )
        train_dataset.set_epoch(data_args.data_seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=1, # batch size is 1 packed dataset
            num_workers=data_args.num_workers,
            pin_memory=True,
            collate_fn=collate_wrapper(),
            drop_last=True,
            prefetch_factor=data_args.prefetch_factor if data_args.num_workers else None,
        )
        train_loaders.append(train_loader)

    validation_loader = None
    validation_iterator = None
    if data_args.validation_dataset_config_file and data_args.validation_steps > 0:
        with open(data_args.validation_dataset_config_file, "r") as stream:
            validation_dataset_meta = yaml.safe_load(stream)
        validation_dataset_config = DataConfig(grouped_datasets=validation_dataset_meta)
        if training_args.visual_und:
            validation_dataset_config.vit_patch_size = model_args.vit_patch_size
            validation_dataset_config.max_num_patch_per_side = model_args.vit_max_num_patch_per_side
        if training_args.visual_gen:
            validation_dataset_config.vae_image_downsample = vae_image_downsample
            validation_dataset_config.max_latent_size = model_args.max_latent_size
        validation_dataset_config.text_cond_dropout_prob = 0.0
        validation_dataset_config.vae_cond_dropout_prob = 0.0
        validation_dataset_config.vit_cond_dropout_prob = 0.0
        validation_dataset = dataset_class(
            validation_dataset_config,
            tokenizer=tokenizer,
            special_tokens=new_token_ids,
            # Small legacy splits can still be evaluated in full on every
            # rank. Larger splits should be sharded to avoid duplicate work.
            local_rank=dist.get_rank() if data_args.distributed_validation else 0,
            world_size=dist.get_world_size() if data_args.distributed_validation else 1,
            num_workers=0,
            expected_num_tokens=training_args.expected_num_tokens,
            max_num_tokens_per_sample=data_args.max_num_tokens_per_sample,
            max_num_tokens=data_args.max_num_tokens,
            max_buffer_size=data_args.max_buffer_size,
            max_num_samples_per_batch=data_args.max_num_samples_per_batch,
            prefer_buffer_before=data_args.prefer_buffer_before,
            interpolate_pos=model_args.interpolate_pos,
            use_flex=training_args.use_flex,
            data_status=None,
            **validation_mixture_kwargs,
        )
        validation_dataset.set_epoch(data_args.data_seed)
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=1,
            num_workers=0,
            pin_memory=True,
            collate_fn=collate_wrapper(),
            drop_last=True,
        )
        validation_iterator = iter(validation_loader)

    # Prepare models for training:
    if training_args.visual_gen:
        vae_model.to(device).eval()
    fsdp_model.train()
    if ema_model is not None:
        ema_model.eval()

    # train loop
    start_time = time()
    checkpoint_state = load_checkpoint_retention_state(training_args.checkpoint_dir)
    best_validation_loss = checkpoint_state["best_validation_loss"]
    best_step = checkpoint_state["best_step"]
    if training_args.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1")
    if training_args.trajectories_per_device_step < 1:
        raise ValueError("trajectories_per_device_step must be at least 1")
    if (
        training_args.trajectories_per_device_step > 1
        and data_args.max_num_samples_per_batch != 1
    ):
        raise ValueError(
            "Independent multi-trajectory steps require "
            "--max_num_samples_per_batch 1; trajectories must not be packed."
        )
    save_steps = {int(step) for step in training_args.save_steps.split(",") if step.strip()}
    if any(step < 1 for step in save_steps):
        raise ValueError(f"--save_steps must be positive optimizer steps, got {training_args.save_steps!r}")
    if training_args.pack_by_round and not training_args.pack_trajectories:
        raise ValueError("--pack_by_round needs --pack_trajectories")
    model_writer = AsyncModelWriter(logger)
    packed = training_args.pack_trajectories or training_args.pack_check
    if packed:
        # The packed path merges the loader's single-trajectory batches itself and implements the token-normalised
        # objective (and, for four-mode runs, the route-normalised ones of --ce_normalization).
        if data_args.max_num_samples_per_batch != 1 or training_args.use_flex:
            raise ValueError("Trajectory packing needs --max_num_samples_per_batch 1 and --use_flex False")
        if training_args.single_route_exact_epoch or training_args.ce_loss_reweighting:
            raise ValueError("Trajectory packing supports neither single_route_exact_epoch nor ce_loss_reweighting")
        if not training_args.visual_und:
            raise ValueError("Trajectory packing expects CE targets (visual_und)")
    if training_args.ce_normalization not in ("token", "route", "route_decision", "token_answer_route",
                                              "token_answer_span"):
        raise ValueError(f"Unknown --ce_normalization {training_args.ce_normalization!r}")
    route_normalized = training_args.ce_normalization != "token"
    if route_normalized and not (training_args.pack_trajectories and training_args.four_mode_mixing):
        raise ValueError("--ce_normalization other than token needs --pack_trajectories and --four_mode_mixing")
    if route_normalized and training_args.pack_check:
        raise ValueError("--pack_check checks the 'token' objective only")
    optimizer_step = train_step
    optimizer.zero_grad()
    logger.info(
        f"Training for {training_args.total_steps} optimizer steps, starting at "
        f"{train_step}, with gradient accumulation "
        f"{training_args.gradient_accumulation_steps} and "
        f"{training_args.trajectories_per_device_step} independent "
        "trajectory forward/backward pass(es) per device step..."
    )
    train_iterator = (iter(train_loader) if data_ranks == 1
                      else merged_rank_packs([iter(loader) for loader in train_loaders]))
    micro_step = 0
    optimizer_window_loss_dict = {
        "ce": torch.zeros((), device=device),
        "mse": torch.zeros((), device=device),
    }
    optimizer_window_ce_tokens = torch.zeros(
        (), dtype=torch.long, device=device
    )
    optimizer_window_mse_tokens = torch.zeros(
        (), dtype=torch.long, device=device
    )
    optimizer_window_local_samples = 0
    optimizer_window_data_indexes = []
    if training_args.four_mode_mixing:
        mode_cumulative = train_mode_plan.totals(train_step)
    def independent_round(trajectory_batches, total_ce_tokens, total_mse_tokens, total_ce_loss_weights, optimizer_mode_stats):
        """One logical microbatch of the independent-slot loop: every trajectory in its own forward/backward."""
        trajectory_loss_dicts = []
        trajectory_data_indexes = []
        for trajectory_slot, batch in enumerate(trajectory_batches):
            data = batch.cuda(device).to_dict()
            current_data_indexes = data.pop('batch_data_indexes', None) or []
            trajectory_data_indexes.extend(current_data_indexes)
            if training_args.four_mode_mixing:
                mode_index = batch_mode_index(current_data_indexes)
            ce_loss_weights = data.pop('ce_loss_weights', None)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                if training_args.visual_gen:
                    with torch.no_grad():
                        data['padded_latent'] = vae_model.encode(
                            data.pop('padded_images')
                        )
                current_loss_dict = fsdp_model(**data)

            current_loss = 0
            ce = current_loss_dict["ce"]
            if ce is not None:
                if training_args.four_mode_mixing:
                    optimizer_mode_stats[mode_index, 3] += ce.detach().double().sum()
                # Sampling modes affect diagnostics only; CE uses the same
                # cross-rank, cross-slot denominator as single-mode training.
                if getattr(training_args, 'single_route_exact_epoch', False):
                    ce = normalize_exact_ce(ce,
                        total_ce_loss_weights if training_args.ce_loss_reweighting else total_ce_tokens,
                        dist.get_world_size(), ce_loss_weights if training_args.ce_loss_reweighting else None)
                elif training_args.ce_loss_reweighting:
                    ce = ce * ce_loss_weights
                    ce = ce.sum() * dist.get_world_size() / total_ce_loss_weights
                else:
                    ce = ce.sum() * dist.get_world_size() / total_ce_tokens
                current_loss_dict["ce"] = ce.detach()
                current_loss = current_loss + ce * training_args.ce_weight
            else:
                assert not training_args.visual_und
                current_loss_dict["ce"] = torch.tensor(0, device=device)

            if training_args.visual_gen:
                mse = current_loss_dict["mse"]
                if training_args.four_mode_mixing:
                    optimizer_mode_stats[mode_index, 4] += mse.detach().double().mean(dim=-1).sum()
                if total_mse_tokens.item() > 0:
                    mse = (
                        mse.mean(dim=-1).sum()
                        * dist.get_world_size()
                        / total_mse_tokens
                    )
                else:
                    # A tool-only logical microbatch is valid. Keep a
                    # graph-connected zero so every FSDP rank follows the same
                    # independent forward/backward path for every slot.
                    mse = mse.sum() * 0.0
                current_loss_dict["mse"] = mse.detach()
                current_loss = current_loss + mse * training_args.mse_weight
            else:
                assert not training_args.visual_gen
                current_loss_dict["mse"] = torch.tensor(0, device=device)

            trajectory_loss_dicts.append(current_loss_dict)

            max_distributed_loss = current_loss.detach().float().clone()
            dist.all_reduce(max_distributed_loss, op=dist.ReduceOp.MAX)
            if not torch.isfinite(max_distributed_loss):
                raise FloatingPointError(
                    "Non-finite training objective at optimizer step "
                    f"{optimizer_step}, trajectory slot {trajectory_slot}: "
                    f"{max_distributed_loss.item()}"
                )
            if (
                training_args.max_train_loss > 0
                and max_distributed_loss.item() > training_args.max_train_loss
            ):
                raise FloatingPointError(
                    "Training objective exploded at optimizer step "
                    f"{optimizer_step}, trajectory slot {trajectory_slot}: "
                    f"{max_distributed_loss.item():.6g} > "
                    f"{training_args.max_train_loss:.6g}"
                )

            # The shared CE/MSE denominators above already average over both
            # trajectory slots, so only the outer gradient accumulation factor
            # remains. Backward now and release this graph before the next slot.
            (current_loss / training_args.gradient_accumulation_steps).backward()
            trajectory_batches[trajectory_slot] = None
            del data, batch, current_loss, ce
            if training_args.visual_gen:
                del mse

        # Each detached value is one contribution normalized by the shared
        # logical-microbatch denominator, so logging must sum the slots.
        loss_dict = {
            key: torch.stack([item[key] for item in trajectory_loss_dicts]).sum()
            for key in trajectory_loss_dicts[0]
        }
        return loss_dict, trajectory_data_indexes

    def check_logical_microbatch(loss_dict):
        logical_microbatch_loss = (
            loss_dict["ce"] * training_args.ce_weight
            + loss_dict["mse"] * training_args.mse_weight
        ).float()
        max_distributed_loss = logical_microbatch_loss.clone()
        dist.all_reduce(max_distributed_loss, op=dist.ReduceOp.MAX)
        if not torch.isfinite(max_distributed_loss):
            raise FloatingPointError(
                "Non-finite logical microbatch objective at optimizer step "
                f"{optimizer_step}: {max_distributed_loss.item()}"
            )
        if (
            training_args.max_train_loss > 0
            and max_distributed_loss.item() > training_args.max_train_loss
        ):
            # The independent backwards have already accumulated gradients, but
            # no optimizer state has changed; abort before clip/step.
            raise FloatingPointError(
                "Logical microbatch objective exploded at optimizer step "
                f"{optimizer_step}: {max_distributed_loss.item():.6g} > "
                f"{training_args.max_train_loss:.6g}"
            )

    def packed_step(rounds, mode_stats, force_groups=None, shadow_copies=False):
        """Every round of this rank's optimizer step in as few packed forwards as fit pack_max_tokens; each token
        carries its own round's weight (train/trajectory_packing.py). Returns each round's logged CE/MSE (the sum the
        independent loop would log) and the batch data indexes in loader order."""
        accumulation = training_args.gradient_accumulation_steps
        world_size = dist.get_world_size()
        decision_scales = None
        if training_args.ce_normalization in ("token_answer_route", "token_answer_span"):
            # One CE scale per round; the answer tokens of answer_only trajectories take the answer scale.
            answer = MODES.index("answer_only")
            scales = [answer_route_scales(entry["mode_counts"][:, 0].sum(), entry["mode_counts"][answer, 0],
                                          entry["decision_counts"][answer], entry["ce_tokens"], world_size, accumulation)
                      for entry in rounds]
            ce_scales, decision_scales = [s[0] for s in scales], [s[1] for s in scales]
            mse_scales = round_scales([entry["mse_tokens"] for entry in rounds], world_size, accumulation)
        elif route_normalized:
            protect = training_args.ce_normalization == "route_decision"
            scales = [route_scales(entry["mode_counts"][:, 0], entry["mode_counts"][:, 1], entry["mode_counts"][:, 2],
                                   entry["decision_counts"], world_size, accumulation, protect) for entry in rounds]
            ce_scales, mse_scales = [s[0] for s in scales], [s[1] for s in scales]
            if protect:
                decision_scales = [s[2] for s in scales]
        else:
            ce_scales = round_scales([entry["ce_tokens"] for entry in rounds], world_size, accumulation)
            mse_scales = round_scales([entry["mse_tokens"] for entry in rounds], world_size, accumulation)
        items = [[round_index, batch] for round_index, entry in enumerate(rounds) for batch in entry["batches"]]
        item_decisions = [positions for entry in rounds for positions in entry["decisions"]]
        if shadow_copies:
            # --pack_check: every trajectory followed by a zero-weight copy of itself, so each forward has a packed
            # shape but the arithmetic of the independent loop (round -1 has scale 0).
            items = [pair for item in items for pair in (item, [-1, item[1]])]
            item_decisions = [positions for positions in item_decisions for _ in range(2)]
            ce_scales = ce_scales + [torch.zeros((), device=device)]
            mse_scales = mse_scales + [torch.zeros((), device=device)]
            force_groups = len(items) // 2
        lengths = [batch.sequence_length for _, batch in items]
        # Every rank runs the same number of forwards (FSDP collectives); a rank that needs fewer splits further.
        by_round = training_args.pack_by_round and force_groups is None
        if by_round:
            # --pack_by_round: one forward per accumulation round, split only past pack_max_tokens.
            local_groups = round_groups([round_index for round_index, _ in items], lengths,
                                        training_args.pack_max_tokens)
            num_groups = torch.tensor(len(local_groups), device=device)
        else:
            num_groups = torch.tensor(needed_groups(lengths, training_args.pack_max_tokens), device=device)
        dist.all_reduce(num_groups, op=dist.ReduceOp.MAX)
        if force_groups is not None:   # --pack_check: e.g. one trajectory per forward, the independent loop's shapes
            num_groups.fill_(force_groups)
        round_losses = [{"ce": torch.zeros((), device=device), "mse": torch.zeros((), device=device)}
                        for _ in rounds]
        step_data_indexes = []
        groups = (refine_groups(local_groups, lengths, int(num_groups.item())) if by_round
                  else split_into_groups(lengths, int(num_groups.item())))
        for group in groups:
            parts, spans = [], []
            for item_index in group:
                round_index, batch = items[item_index]
                if not shadow_copies:
                    items[item_index][1] = None
                data = batch.cuda(device).to_dict()
                indexes = data.pop('batch_data_indexes', None) or []
                if round_index >= 0:
                    step_data_indexes.extend(indexes)
                data.pop('ce_loss_weights', None)
                if training_args.visual_gen:
                    # Each trajectory's images are encoded with that trajectory's own padding, as before.
                    with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16), torch.no_grad():
                        data['padded_latent'] = vae_model.encode(data.pop('padded_images'))
                spans.append(dict(round=round_index, decisions=item_decisions[item_index],
                                  mode=batch_mode_index(indexes) if mode_stats is not None else None,
                                  ce=len(data['ce_loss_indexes']) if 'ce_loss_indexes' in data else 0,
                                  mse=len(data['mse_loss_indexes']) if 'mse_loss_indexes' in data else 0))
                parts.append(data)
                del batch
            merged = merge_trajectory_batches(parts)
            del parts
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                outputs = fsdp_model(**merged)
            ce, mse = outputs["ce"], outputs["mse"]
            if ce is None:
                raise ValueError("Trajectory packing expects CE targets in every forward")
            ce_w, mse_w = token_weights(spans, ce_scales, mse_scales, device, decision_scales)
            if ce.shape[0] != ce_w.shape[0]:
                raise ValueError(f"packed CE tokens {ce.shape[0]} differ from the merged batches' {ce_w.shape[0]}")
            objective = (ce * ce_w).sum() * training_args.ce_weight
            if training_args.visual_gen:
                if mse.shape[0] != mse_w.shape[0]:
                    raise ValueError(f"packed MSE tokens {mse.shape[0]} differ from the merged batches' {mse_w.shape[0]}")
                # A pack without MSE targets still adds a graph-connected zero, as the independent loop does.
                objective = objective + (mse.mean(dim=-1) * mse_w).sum() * training_args.mse_weight
            ce_at = mse_at = 0
            for span in spans:
                if span["round"] < 0:
                    ce_at += span["ce"]
                    mse_at += span["mse"]
                    continue
                part = slice(ce_at, ce_at + span["ce"])
                # Logged per round as the independent loop logs it: before the 1/accumulation of the backward.
                round_losses[span["round"]]["ce"] += (ce[part].detach() * ce_w[part]).sum() * accumulation
                if mode_stats is not None:
                    mode_stats[span["mode"], 3] += ce[part].detach().double().sum()
                ce_at += span["ce"]
                if training_args.visual_gen:
                    part = slice(mse_at, mse_at + span["mse"])
                    round_losses[span["round"]]["mse"] += (
                        mse[part].detach().mean(dim=-1) * mse_w[part]).sum() * accumulation
                    if mode_stats is not None:
                        mode_stats[span["mode"], 4] += mse[part].detach().double().mean(dim=-1).sum()
                    mse_at += span["mse"]
            max_distributed_loss = objective.detach().float().clone()
            dist.all_reduce(max_distributed_loss, op=dist.ReduceOp.MAX)
            if not torch.isfinite(max_distributed_loss):
                raise FloatingPointError(
                    f"Non-finite packed training objective at optimizer step {optimizer_step}: "
                    f"{max_distributed_loss.item()}"
                )
            objective.backward()
            del merged, outputs, ce, mse, objective
        return round_losses, step_data_indexes

    def run_pack_check(rounds):
        """--pack_check: the first step's batches through the independent loop and the packed path (forward noise made
        a function of the latent values so both see the same noise), then one pack_max_tokens forward/backward for
        memory; no optimizer step."""
        randn_like = torch.randn_like

        def value_seeded_normal(tensor, **kwargs):
            # Standard normal noise that is an elementwise function of the tensor's values (Box-Muller of two hashes):
            # every token gets the same noise whether it is packed or not, unlike randn_like's stream.
            x = tensor.detach().float()
            u1 = torch.frac(torch.sin(x * 12.9898 + 78.233).abs() * 43758.5453).clamp(1e-6, 1 - 1e-6)
            u2 = torch.frac(torch.sin(x * 39.3468 + 11.135).abs() * 24634.6345)
            noise = torch.sqrt(-2 * torch.log(u1)) * torch.cos(2 * torch.pi * u2)
            return noise.to(dtype=kwargs.get("dtype") or tensor.dtype, device=kwargs.get("device") or tensor.device)

        torch.randn_like = value_seeded_normal
        params = [param for param in fsdp_model.parameters() if param.requires_grad]
        copies = lambda: [dict(entry, batches=list(entry["batches"])) for entry in rounds]
        report = {"rank_trajectory_tokens": [batch.sequence_length for entry in rounds for batch in entry["batches"]],
                  "pack_max_tokens": training_args.pack_max_tokens}

        def timed(fn):
            torch.cuda.synchronize(device)
            dist.barrier()
            start = time()
            result = fn()
            torch.cuda.synchronize(device)
            dist.barrier()
            return result, time() - start

        # The independent loop adds four-mode diagnostics to its stats tensor; give it a scratch one.
        scratch_stats = (torch.zeros((len(MODES), 5), dtype=torch.float64, device=device)
                         if training_args.four_mode_mixing else None)
        independent = lambda: [independent_round(entry["batches"], entry["ce_tokens"], entry["mse_tokens"], None,
                                                 scratch_stats)[0] for entry in copies()]
        packed = lambda: packed_step(copies(), None)[0]
        names = [name for name, param in fsdp_model.named_parameters() if param.requires_grad]

        def snapshot():
            return [None if p.grad is None else p.grad.detach().to(torch.bfloat16).clone() for p in params]

        def compare(reference):
            """Cosine and norm ratio of the live gradient against a snapshot, and the parameters that differ most."""
            per = torch.zeros((len(params), 4), dtype=torch.float64, device=device)   # dot, |ref|^2, |cur|^2, |diff|^2
            for index, (p, ref) in enumerate(zip(params, reference)):
                if p.grad is None or ref is None or p.grad.numel() == 0:
                    continue
                a, b = ref.double().flatten(), p.grad.detach().double().flatten()
                per[index] = torch.stack([(a * b).sum(), (a * a).sum(), (b * b).sum(), ((a - b) ** 2).sum()])
            dist.all_reduce(per, op=dist.ReduceOp.SUM)
            dot, ref_sq, cur_sq, diff_sq = per.sum(dim=0).tolist()
            order = torch.argsort(per[:, 3], descending=True)[:8].tolist()
            top = [dict(name=names[i], ref_norm=per[i, 1].sqrt().item(), cur_norm=per[i, 2].sqrt().item(),
                        cosine=(per[i, 0] / (per[i, 1] * per[i, 2]).sqrt().clamp(min=1e-30)).item(),
                        share_of_diff=(per[i, 3] / max(diff_sq, 1e-30)).item(),
                        share_of_ref=(per[i, 1] / max(ref_sq, 1e-30)).item()) for i in order]
            return dict(cosine=dot / max((ref_sq * cur_sq) ** 0.5, 1e-30), norm_ratio=(cur_sq / ref_sq) ** 0.5,
                        relative_difference=(diff_sq / ref_sq) ** 0.5, ref_norm=ref_sq ** 0.5, top_differences=top)

        def losses_of(result):
            return [{key: float(value) for key, value in entry.items()} for entry in result]

        # 1. the independent loop twice: the noise floor of the comparison itself
        optimizer.zero_grad(set_to_none=True)
        reference_losses, first_seconds = timed(independent)
        reference = snapshot()
        optimizer.zero_grad(set_to_none=True)
        repeat_losses, _ = timed(independent)
        report["independent_vs_independent"] = compare(reference)
        # 2. the packed code with one trajectory per forward (the independent loop's shapes): merge and weights only
        optimizer.zero_grad(set_to_none=True)
        single_losses, _ = timed(lambda: packed_step(copies(), None, force_groups=len(rounds[0]["batches"]) * len(rounds))[0])
        report["packed_one_per_forward_vs_independent"] = compare(reference)
        # 2b. the independent arithmetic in packed shapes (zero-weight shadow copies): the shape-only noise floor
        optimizer.zero_grad(set_to_none=True)
        shadow_losses, _ = timed(lambda: packed_step(copies(), None, shadow_copies=True)[0])
        report["shadow_pairs_vs_independent"] = compare(reference)
        # 3. the packed path as trained
        optimizer.zero_grad(set_to_none=True)
        candidate_losses, _ = timed(packed)
        report["packed_vs_independent"] = compare(reference)
        del reference
        def max_loss_difference(candidate):
            value = torch.tensor(max(
                float(abs(c[key] - r[key]) / max(abs(r[key]), 1e-12)) for r, c in zip(reference_losses, candidate)
                for key in ("ce", "mse") if abs(float(r[key])) > 0), device=device, dtype=torch.float64)
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
            return value

        loss_diff = max_loss_difference(candidate_losses)
        report["max_relative_round_loss_difference_shadow"] = float(max_loss_difference(shadow_losses))
        timings = {"independent": [first_seconds], "packed": []}
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            timings["independent"].append(timed(independent)[1])
            optimizer.zero_grad(set_to_none=True)
            timings["packed"].append(timed(packed)[1])
        comparison = report["packed_vs_independent"]
        report.update(
            round_losses_rank0={"independent": losses_of(reference_losses), "independent_repeat": losses_of(repeat_losses),
                                "packed_one_per_forward": losses_of(single_losses),
                                "shadow_pairs": losses_of(shadow_losses),
                                "packed": losses_of(candidate_losses)},
            max_relative_round_loss_difference=float(loss_diff),
            gradient_cosine=comparison["cosine"], gradient_norm_ratio=comparison["norm_ratio"],
            seconds_independent=timings["independent"], seconds_packed=timings["packed"],
            speedup_last_repeat=timings["independent"][-1] / timings["packed"][-1],
        )
        # 4. per-token outputs without gradients: each trajectory alone (twice) vs all of this rank's in one pack
        def prepared(batch):
            data = batch.cuda(device).to_dict()
            data.pop('batch_data_indexes', None)
            data.pop('ce_loss_weights', None)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                data['padded_latent'] = vae_model.encode(data.pop('padded_images'))
            return data

        def forward_parts(parts):
            merged = merge_trajectory_batches(parts)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                out = fsdp_model(**merged)
            return out["ce"].float(), (None if out["mse"] is None else out["mse"].float().mean(dim=-1))

        rank_batches = [batch for entry in rounds for batch in entry["batches"]]
        alone = [forward_parts([prepared(batch)]) for batch in rank_batches]
        alone_again = [forward_parts([prepared(batch)]) for batch in rank_batches]
        together_ce, together_mse = forward_parts([prepared(batch) for batch in rank_batches])
        tokens = []
        ce_at = mse_at = 0
        for index, ((ce_a, mse_a), (ce_b, _)) in enumerate(zip(alone, alone_again)):
            ce_t = together_ce[ce_at:ce_at + ce_a.shape[0]]
            entry = dict(trajectory=index, ce_tokens=ce_a.shape[0], ce_mean_alone=ce_a.mean().item(),
                         ce_mean_together=ce_t.mean().item(), ce_max_abs_diff=(ce_t - ce_a).abs().max().item(),
                         ce_max_abs_diff_alone_twice=(ce_b - ce_a).abs().max().item())
            ce_at += ce_a.shape[0]
            if mse_a is not None and mse_a.numel():
                mse_t = together_mse[mse_at:mse_at + mse_a.shape[0]]
                entry.update(mse_tokens=mse_a.shape[0], mse_mean_alone=mse_a.mean().item(),
                             mse_mean_together=mse_t.mean().item(), mse_max_abs_diff=(mse_t - mse_a).abs().max().item())
                mse_at += mse_a.shape[0]
            tokens.append(entry)
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, tokens)
        report["forward_tokens_by_rank"] = gathered
        del alone, alone_again, together_ce, together_mse

        # Memory: copies of this rank's longest trajectory up to pack_max_tokens in one forward/backward.
        optimizer.zero_grad(set_to_none=True)
        longest = max((batch for entry in rounds for batch in entry["batches"]), key=lambda batch: batch.sequence_length)
        count = max(1, training_args.pack_max_tokens // longest.sequence_length)
        torch.cuda.reset_peak_memory_stats(device)
        parts = []
        for _ in range(count):
            data = longest.cuda(device).to_dict()
            data.pop('batch_data_indexes', None)
            data.pop('ce_loss_weights', None)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16), torch.no_grad():
                data['padded_latent'] = vae_model.encode(data.pop('padded_images'))
            parts.append(data)
        merged = merge_trajectory_batches(parts)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            outputs = fsdp_model(**merged)
        objective = outputs["ce"].mean()
        if outputs["mse"] is not None and outputs["mse"].numel():
            objective = objective + outputs["mse"].mean()
        objective.backward()
        torch.cuda.synchronize(device)
        memory = torch.tensor([merged["sequence_length"], torch.cuda.max_memory_allocated(device) / 2**30,
                               torch.cuda.max_memory_reserved(device) / 2**30], dtype=torch.float64, device=device)
        gathered = [torch.zeros_like(memory) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, memory)
        report["memory_stress"] = [dict(tokens=int(g[0]), max_allocated_gib=round(float(g[1]), 2),
                                        max_reserved_gib=round(float(g[2]), 2)) for g in gathered]
        optimizer.zero_grad(set_to_none=True)
        torch.randn_like = randn_like
        if dist.get_rank() == 0:
            with open(os.path.join(training_args.results_dir, "pack_check.json"), "w") as stream:
                json.dump(report, stream, indent=2)
            logger.info(f"pack_check: {json.dumps(report)}")
        dist.barrier()
        dist.destroy_process_group()
        raise SystemExit(0)

    pending_rounds = []
    data_wait_seconds = 0.0
    profile_step = int(os.environ.get("SFT_PROFILE_STEP", "0"))
    profiler = None
    while optimizer_step < training_args.total_steps:
        if profile_step and profiler is None and optimizer_step == profile_step:
            profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                          torch.profiler.ProfilerActivity.CUDA])
            profiler.start()
        elif profiler is not None and optimizer_step > profile_step:
            torch.cuda.synchronize()
            profiler.stop()
            averages = profiler.key_averages()
            for sort_key in ("self_device_time_total", "self_cuda_time_total"):
                try:
                    logger.info(f"Profile of optimizer step {profile_step}\n"
                                + averages.table(sort_by=sort_key, row_limit=40, max_name_column_width=60))
                    break
                except (AttributeError, KeyError, ValueError):
                    continue
            profiler, profile_step = None, 0
        if training_args.four_mode_mixing and micro_step % training_args.gradient_accumulation_steps == 0:
            # Columns: accepted samples, CE tokens, image tokens, CE sum, MSE sum.
            optimizer_mode_stats = torch.zeros((len(MODES), 5), dtype=torch.float64, device=device)
        trajectory_batches = []
        trajectory_loss_dicts = []
        trajectory_data_indexes = []
        local_samples = 0

        for trajectory_slot in (itertools.count() if shuffle_pack else range(training_args.trajectories_per_device_step)):
            wait_started = time()
            batch = next(train_iterator)
            data_wait_seconds += time() - wait_started
            if (
                training_args.trajectories_per_device_step > 1
                and len(batch.sample_lens) != 1
            ):
                raise ValueError(
                    "Independent trajectory slot received a packed batch with "
                    f"{len(batch.sample_lens)} samples."
                )
            trajectory_batches.append(batch)
            inactive = (training_args.single_route_exact_epoch and
                        batch.batch_data_indexes[0].get('inactive', False))
            local_samples += 0 if inactive else len(batch.sample_lens)
            if shuffle_pack:
                if len(batch.sample_lens) != 1:
                    raise ValueError("shuffle_pack loader must yield one trajectory at a time")
                if batch.batch_data_indexes[0]["shuffle_pack"]["pack_end"]:
                    break

        # Reproduce one logical microbatch with multiple independent samples
        # per rank. Only scalar normalization statistics are combined; inputs
        # and autograd graphs remain fully separate.
        local_ce_tokens = sum(
            len(batch.ce_loss_indexes)
            for batch in trajectory_batches
            if hasattr(batch, 'ce_loss_indexes')
        )
        local_mse_tokens = sum(
            len(batch.mse_loss_indexes)
            for batch in trajectory_batches
            if hasattr(batch, 'mse_loss_indexes')
        )
        total_ce_tokens = torch.tensor(local_ce_tokens, device=device)
        total_mse_tokens = torch.tensor(local_mse_tokens, device=device)
        dist.all_reduce(total_ce_tokens, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_mse_tokens, op=dist.ReduceOp.SUM)
        if training_args.four_mode_mixing:
            mode_counts = torch.zeros((len(MODES), 3), dtype=torch.long, device=device)
            for batch in trajectory_batches:
                mode = batch_mode_index(batch.batch_data_indexes)
                mode_counts[mode, 0] += 1
                mode_counts[mode, 1] += len(batch.ce_loss_indexes)
                mode_counts[mode, 2] += len(batch.mse_loss_indexes) if hasattr(batch, 'mse_loss_indexes') else 0
            optimizer_mode_stats[:, :3] += mode_counts
            dist.all_reduce(mode_counts, op=dist.ReduceOp.SUM)
            if shuffle_pack:
                # No quotas: every drawn route must carry CE targets, only image routes carry image targets.
                drawn = mode_counts[:, 0] > 0
                no_image = [index for index, mode in enumerate(MODES) if mode not in IMAGE_TARGET_MODES]
                generation = MODES.index("generation_only")
                if (not torch.all(mode_counts[drawn, 1] > 0) or torch.any(mode_counts[no_image, 2] != 0)
                        or (mode_counts[generation, 0] > 0 and mode_counts[generation, 2] <= 0)):
                    raise ValueError(f"shuffle_pack CE/image target violation at step {optimizer_step}: "
                                     f"{mode_counts.tolist()}")
            else:
                planned = torch.tensor(
                    train_mode_plan.round_counts(
                        optimizer_step, micro_step % training_args.gradient_accumulation_steps),
                    dtype=torch.long, device=device,
                )
                # The sparse switch pool is often planned at 0 for a round; only
                # modes drawn this round must carry CE targets.
                if not torch.equal(mode_counts[:, 0], planned) or not torch.all(mode_counts[planned > 0, 1] > 0):
                    raise ValueError(
                        f"Four-mode quota/CE target violation at step {optimizer_step}: "
                        f"planned {planned.tolist()}, got {mode_counts.tolist()}"
                    )
                # Generation targets images in every round; answer/text/tool never
                # do. Switch rows are checked per sample by the loader: an image
                # target unless the row's only drawn image is generated_image_context.
                generation = MODES.index("generation_only")
                no_image = [index for index, mode in enumerate(MODES) if mode not in IMAGE_TARGET_MODES]
                if mode_counts[generation, 2] <= 0 or torch.any(mode_counts[no_image, 2] != 0):
                    raise ValueError(f"Four-mode image target violation: {mode_counts.tolist()}")
        round_decisions = [[] for _ in trajectory_batches]
        decision_counts = None
        if route_normalized:
            # By position among each trajectory's CE labels: the route decision tokens, or, for token_answer_route,
            # the answer tokens of answer_only trajectories (none for the other modes); for token_answer_span, the
            # positions the data marked (dataset_base.py ce_answer_positions).
            decision_counts = torch.zeros(len(MODES), dtype=torch.long, device=device)
            for slot, batch in enumerate(trajectory_batches):
                mode = batch_mode_index(batch.batch_data_indexes)
                if len(batch.packed_label_ids) != len(batch.ce_loss_indexes):
                    raise ValueError("a trajectory's CE labels differ from its CE positions")
                if training_args.ce_normalization == "token_answer_span":
                    round_decisions[slot] = marked_answer_positions(
                        batch.ce_answer_positions, MODES[mode] == "answer_only", len(batch.packed_label_ids))
                    decision_counts[mode] += len(round_decisions[slot])
                    continue
                tokens = tokenizer.convert_ids_to_tokens(batch.packed_label_ids.tolist())
                if training_args.ce_normalization == "token_answer_route":
                    round_decisions[slot] = answer_positions(tokens) if MODES[mode] == "answer_only" else []
                else:
                    round_decisions[slot] = decision_positions(tokens, MODES[mode] == "answer_only")
                decision_counts[mode] += len(round_decisions[slot])
            dist.all_reduce(decision_counts, op=dist.ReduceOp.SUM)
        if training_args.ce_loss_reweighting:
            local_ce_loss_weights = sum(
                batch.ce_loss_weights.sum().item()
                for batch in trajectory_batches
                if hasattr(batch, 'ce_loss_weights')
            )
            total_ce_loss_weights = torch.tensor(
                local_ce_loss_weights, dtype=torch.float32, device=device
            )
            dist.all_reduce(total_ce_loss_weights, op=dist.ReduceOp.SUM)

        if packed:
            # Defer this logical microbatch; the last round of the optimizer step runs them all packed.
            pending_rounds.append(dict(batches=trajectory_batches, ce_tokens=total_ce_tokens,
                                       mse_tokens=total_mse_tokens, local_samples=local_samples,
                                       decisions=round_decisions, decision_counts=decision_counts,
                                       mode_counts=mode_counts if route_normalized else None))
            micro_step += 1
            if micro_step % training_args.gradient_accumulation_steps != 0:
                continue
            if training_args.pack_check:
                run_pack_check(pending_rounds)
            round_losses, step_data_indexes = packed_step(
                pending_rounds, optimizer_mode_stats if training_args.four_mode_mixing else None)
            for entry, loss_dict in zip(pending_rounds, round_losses):
                check_logical_microbatch(loss_dict)
                for key, value in loss_dict.items():
                    optimizer_window_loss_dict[key] += value
                optimizer_window_ce_tokens += entry["ce_tokens"]
                optimizer_window_mse_tokens += entry["mse_tokens"]
                optimizer_window_local_samples += entry["local_samples"]
            optimizer_window_data_indexes.extend(step_data_indexes)
            pending_rounds = []
        else:
            loss_dict, data_indexes = independent_round(
                trajectory_batches, total_ce_tokens, total_mse_tokens,
                total_ce_loss_weights if training_args.ce_loss_reweighting else None,
                optimizer_mode_stats if training_args.four_mode_mixing else None)
            check_logical_microbatch(loss_dict)
            for key, value in loss_dict.items():
                optimizer_window_loss_dict[key] += value
            optimizer_window_ce_tokens += total_ce_tokens
            optimizer_window_mse_tokens += total_mse_tokens
            optimizer_window_local_samples += local_samples
            optimizer_window_data_indexes.extend(data_indexes)
            micro_step += 1
            if micro_step % training_args.gradient_accumulation_steps != 0:
                continue

        loss_dict = {
            key: value / training_args.gradient_accumulation_steps
            for key, value in optimizer_window_loss_dict.items()
        }
        total_ce_tokens = optimizer_window_ce_tokens
        total_mse_tokens = optimizer_window_mse_tokens
        local_samples = optimizer_window_local_samples
        data_indexes = optimizer_window_data_indexes
        optimizer_window_loss_dict = {
            "ce": torch.zeros((), device=device),
            "mse": torch.zeros((), device=device),
        }
        optimizer_window_ce_tokens = torch.zeros(
            (), dtype=torch.long, device=device
        )
        optimizer_window_mse_tokens = torch.zeros(
            (), dtype=torch.long, device=device
        )
        optimizer_window_local_samples = 0
        optimizer_window_data_indexes = []

        total_norm = fsdp_model.clip_grad_norm_(training_args.max_grad_norm)
        if not torch.isfinite(total_norm):
            raise FloatingPointError(
                f"Non-finite gradient norm at optimizer step {optimizer_step}: "
                f"{total_norm.item()}"
            )
        if (
            training_args.max_unclipped_grad_norm > 0
            and total_norm.item() > training_args.max_unclipped_grad_norm
        ):
            raise FloatingPointError(
                f"Gradient norm exploded at optimizer step {optimizer_step}: "
                f"{total_norm.item():.6g} > "
                f"{training_args.max_unclipped_grad_norm:.6g}"
            )
        optimizer.step()
        scheduler.step()
        if ema_model is not None:
            fsdp_ema_update(ema_model, fsdp_model, decay=training_args.ema)
        optimizer.zero_grad()
        curr_step = optimizer_step
        optimizer_step += 1

        if training_args.four_mode_mixing:
            dist.all_reduce(optimizer_mode_stats, op=dist.ReduceOp.SUM)
            mode_metrics = {}
            for index, mode in enumerate(MODES):
                samples, ce_tokens, mse_tokens, ce_sum, mse_sum = optimizer_mode_stats[index].tolist()
                mode_cumulative[index] += int(samples)
                # A sparse mode can be absent from a step; its CE is then None.
                mode_metrics[mode] = dict(samples=int(samples), ce_tokens=int(ce_tokens),
                                          mse_tokens=int(mse_tokens),
                                          ce=ce_sum / ce_tokens if ce_tokens else None,
                                          mse=mse_sum / mse_tokens if mse_tokens else 0.0,
                                          cumulative_samples=mode_cumulative[index])
            if dist.get_rank() == 0:
                with open(os.path.join(training_args.results_dir, "four_mode_train.jsonl"), "a") as stream:
                    stream.write(json.dumps(dict(step=optimizer_step,
                        epoch=(sum(mode_cumulative) / (
                                   four_mode_train_rows[MODES.index(training_args.shuffle_pack_only_mode)]
                                   if training_args.shuffle_pack_only_mode else sum(four_mode_train_rows))
                               if shuffle_pack
                               else curr_step // train_mode_plan.epoch_steps),
                        ce_normalization=training_args.ce_normalization,
                        ce_weight=training_args.ce_weight, mse_weight=training_args.mse_weight,
                        modes=mode_metrics)) + "\n")

        # Log loss values:
        if curr_step % training_args.log_every == 0:
            samples_per_optimizer_step = torch.tensor(local_samples, device=device)
            dist.all_reduce(samples_per_optimizer_step, op=dist.ReduceOp.SUM)
            total_samples = (
                samples_per_optimizer_step
                / training_args.gradient_accumulation_steps
            )

            # Measure training speed:
            torch.cuda.synchronize()
            end_time = time()
            steps_per_sec = training_args.log_every / (end_time - start_time)
            message = f"(step={curr_step:07d}) "
            wandb_log = {}
            for key, value in loss_dict.items():
                # Reduce loss history over all processes:
                avg_loss = torch.tensor(value.item(), device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                message += f"Train Loss {key}: {avg_loss:.4f}, "
                wandb_log[key] = avg_loss
            message += f"Train Steps/Sec: {steps_per_sec:.2f}, "
            message += f"Data Wait/Step: {data_wait_seconds / training_args.log_every:.2f}s, "
            data_wait_seconds = 0.0
            logger.info(message)

            if training_args.four_mode_mixing:
                logger.info(f"Four-mode accepted trajectory statistics: {mode_metrics}")
                for mode, metrics in mode_metrics.items():
                    wandb_log.update({f"mode/{mode}/{key}": value for key, value in metrics.items()
                                      if value is not None})

            wandb_log['lr'] = optimizer.param_groups[0]['lr']
            wandb_log['total_mse_tokens'] = (
                total_mse_tokens.item()
                / training_args.gradient_accumulation_steps
            )
            wandb_log['total_ce_tokens'] = (
                total_ce_tokens.item()
                / training_args.gradient_accumulation_steps
            )
            wandb_log['mse_tokens_per_optimizer_step'] = total_mse_tokens.item()
            wandb_log['ce_tokens_per_optimizer_step'] = total_ce_tokens.item()
            wandb_log['total_norm'] = total_norm.item()
            wandb_log['total_samples'] = total_samples.item()
            wandb_log['samples_per_optimizer_step'] = (
                samples_per_optimizer_step.item()
            )

            mem_allocated = torch.tensor(torch.cuda.max_memory_allocated() / 1024**2, device=device)
            dist.all_reduce(mem_allocated, op=dist.ReduceOp.MAX)
            wandb_log['mem_allocated'] = mem_allocated
            mem_cache = torch.tensor(torch.cuda.max_memory_reserved() / 1024**2, device=device)
            dist.all_reduce(mem_cache, op=dist.ReduceOp.MAX)
            wandb_log['mem_cache'] = mem_cache

            if dist.get_rank() == 0:
                wandb.log(wandb_log, step=curr_step)
            start_time = time()

        if data_status is None:
            data_status = {}
        for item in data_indexes:
            if item['dataset_name'] not in data_status.keys():
                data_status[item['dataset_name']] = {}
            data_status[item['dataset_name']][item['worker_id']] = item['data_indexes']
            if 'mixture_state' in item:
                data_status[MIX_STATE_KEY] = item['mixture_state']

        completed_steps = curr_step + 1
        at_end = training_args.save_at_end and completed_steps == training_args.total_steps
        stop_now = False
        if os.environ.get("SAVE_AND_STOP_AT"):  # 11-08: save a resumable checkpoint and stop at this wall-clock time
            stop_flag = torch.tensor(1.0 if time() >= float(os.environ["SAVE_AND_STOP_AT"]) else 0.0, device=device)
            dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
            stop_now = bool(stop_flag.item() > 0) and completed_steps < training_args.total_steps
        should_validate = completed_steps % training_args.save_every == 0 or at_end
        # --save_steps: validate at every boundary as before, write checkpoints only where asked (and at the end).
        should_save = should_validate if not save_steps else (completed_steps in save_steps or at_end)
        should_save = should_save or stop_now
        if should_save and training_args.async_model_saves and not at_end:
            # --async_model_saves: weights only, written in the background; never checkpoints/last.
            model_writer.save(training_args.checkpoint_dir, completed_steps, fsdp_model, checkpoint_model_dtype)
            should_save = False
        if should_save:
            model_writer.wait()
            if dist.get_rank() == 0:
                gather_list = [None] * dist.get_world_size()
            else:
                gather_list = None
            dist.gather_object(
                data_status,
                gather_list,
                dst=0,
                group=checkpoint_object_group,
            )

            # 11-08: the step-1000 save of Depth tool_only hung 3 h on one rank's optimizer shard (Lustre write stall). The optimizer
            # of the final step is deleted by the runners anyway, so SKIP_FINAL_OPTIMIZER_SAVE=1 skips writing it at total_steps.
            if os.environ.get("SKIP_FINAL_OPTIMIZER_SAVE") == "1" and completed_steps >= training_args.total_steps:
                os.environ["SKIP_OPTIMIZER_SAVE"] = "1"
            # Commit the train/optimizer boundary before running validation.
            # A validation-only CUDA fault must not discard hours of completed
            # optimizer work or force auto-resume back to the base model.
            FSDPCheckpoint.fsdp_save_ckpt(
                ckpt_dir=training_args.checkpoint_dir,
                train_steps=completed_steps,
                model=fsdp_model,
                ema_model=ema_model,
                optimizer=optimizer,
                scheduler=scheduler,
                logger=logger,
                fsdp_config=fsdp_config,
                data_status=gather_list,
                checkpoint_group=checkpoint_object_group,
                model_save_dtype=checkpoint_model_dtype,
            )

            if dist.get_rank() == 0:
                provisional_best_step = (
                    best_step if best_step is not None else completed_steps
                )
                retain_last_and_best_checkpoints(
                    checkpoint_dir=training_args.checkpoint_dir,
                    last_step=completed_steps,
                    best_step=provisional_best_step,
                    best_validation_loss=best_validation_loss,
                    keep_weights_for_all_steps=training_args.keep_epoch_weights,
                    protected_steps=save_steps,
                )
                logger.info(
                    f"Committed last checkpoint marker {completed_steps:07d} "
                    "before validation."
                )
            dist.barrier(group=checkpoint_object_group)

        if stop_now:
            logger.info(f"(step={completed_steps:07d}) SAVE_AND_STOP_AT reached: resumable checkpoint saved, stopping")
            break

        if should_validate:
            if validation_iterator is None:
                logger.info(
                    f"(step={completed_steps:07d}) Validation disabled; "
                    "checkpoint saved without changing best validation loss."
                )
                continue

            # BAGEL's language model routes eval mode through its autoregressive
            # inference API, which does not accept packed training sequences.
            # Keep the training forward path while disabling gradients; all
            # validation conditioning dropout probabilities are already zero.
            torch.cuda.synchronize(device)
            fsdp_model.train()
            # PackedDataset is an endless stream: it wraps around instead of
            # raising StopIteration. Continuing the previous round's iterator
            # would start each validation at a different offset, so successive
            # checkpoints would be scored on different samples and the
            # best-validation choice would partly reflect which rows that round
            # happened to draw. Restarting it pins every round to the same
            # deterministic prefix of the same seeded order.
            validation_iterator = iter(validation_loader)
            validation_ce_sum = torch.zeros((), dtype=torch.float64, device=device)
            validation_ce_tokens = torch.zeros((), dtype=torch.float64, device=device)
            validation_mse_sum = torch.zeros((), dtype=torch.float64, device=device)
            validation_mse_tokens = torch.zeros((), dtype=torch.float64, device=device)
            if training_args.four_mode_mixing:
                validation_mode_stats = torch.zeros((len(MODES), 5), dtype=torch.float64, device=device)
            with torch.no_grad():
                for validation_step in range(data_args.validation_steps):
                    for trajectory_slot in range(
                        training_args.trajectories_per_device_step
                    ):
                        validation_data = next(validation_iterator).cuda(device).to_dict()
                        if (
                            training_args.trajectories_per_device_step > 1
                            and len(validation_data['sample_lens']) != 1
                        ):
                            raise ValueError(
                                "Independent validation slot received a packed batch "
                                f"with {len(validation_data['sample_lens'])} samples."
                            )
                        validation_batch_indexes = validation_data.pop(
                            'batch_data_indexes', None
                        )
                        validation_data.pop('ce_loss_weights', None)
                        if training_args.four_mode_mixing:
                            validation_mode = batch_mode_index(validation_batch_indexes)
                            validation_mode_stats[validation_mode, 0] += 1
                        validation_context = (
                            f"rank={dist.get_rank()}, "
                            f"validation_step={validation_step}, "
                            f"trajectory_slot={trajectory_slot}, "
                            f"batch_data_indexes={validation_batch_indexes!r}, "
                            f"sample_lens={validation_data['sample_lens']!r}"
                        )
                        try:
                            with torch.amp.autocast(
                                "cuda", enabled=True, dtype=torch.bfloat16
                            ):
                                if training_args.visual_gen:
                                    validation_data['padded_latent'] = vae_model.encode(
                                        validation_data.pop('padded_images')
                                    )
                                    torch.cuda.synchronize(device)
                                validation_loss_dict = fsdp_model(**validation_data)
                            torch.cuda.synchronize(device)
                        except RuntimeError:
                            print(
                                "Validation CUDA failure during encode/forward: "
                                + validation_context,
                                flush=True,
                            )
                            raise
                        validation_ce = validation_loss_dict["ce"]
                        if validation_ce is not None:
                            validation_ce_sum += validation_ce.detach().double().sum()
                            validation_ce_tokens += len(
                                validation_data['ce_loss_indexes']
                            )
                        validation_mse = validation_loss_dict["mse"]
                        if training_args.four_mode_mixing:
                            validation_mode_stats[validation_mode, 1] += len(validation_data['ce_loss_indexes'])
                            validation_mode_stats[validation_mode, 2] += len(validation_data.get('mse_loss_indexes', []))
                            validation_mode_stats[validation_mode, 3] += validation_ce.detach().double().sum()
                            if validation_mse is not None:
                                validation_mode_stats[validation_mode, 4] += validation_mse.detach().double().mean(dim=-1).sum()
                        if validation_mse is not None:
                            validation_mse_sum += (
                                validation_mse.detach().double().mean(dim=-1).sum()
                            )
                            validation_mse_tokens += len(
                                validation_data['mse_loss_indexes']
                            )
                        try:
                            torch.cuda.synchronize(device)
                        except RuntimeError:
                            print(
                                "Validation CUDA failure during loss reduction: "
                                + validation_context,
                                flush=True,
                            )
                            raise
                        del (
                            validation_data,
                            validation_loss_dict,
                            validation_ce,
                            validation_mse,
                        )
            dist.all_reduce(validation_ce_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(validation_ce_tokens, op=dist.ReduceOp.SUM)
            dist.all_reduce(validation_mse_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(validation_mse_tokens, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize(device)
            validation_ce_loss = (
                validation_ce_sum / validation_ce_tokens
            ).item() if validation_ce_tokens.item() > 0 else 0.0
            validation_mse_loss = (
                validation_mse_sum / validation_mse_tokens
            ).item() if validation_mse_tokens.item() > 0 else 0.0
            validation_extra = {}
            if training_args.four_mode_mixing:
                dist.all_reduce(validation_mode_stats, op=dist.ReduceOp.SUM)
                # A short validation (e.g. a smoke run) can miss the sparse
                # switch pool; the four route pools are drawn every step.
                present = validation_mode_stats[:, 1] > 0
                if not torch.all(present[list(REQUIRED_MODES)]):
                    raise ValueError("Four-mode validation is missing a mode's CE targets")
                per_mode_ce = validation_mode_stats[:, 3] / validation_mode_stats[:, 1].clamp(min=1)
                validation_extra['validation_ce_token_mean'] = validation_ce_loss
                validation_extra['validation_ce_mode_mean'] = per_mode_ce[present].mean().item()
                for index, mode in enumerate(MODES):
                    if present[index]:
                        validation_extra[f'validation_ce/{mode}'] = per_mode_ce[index].item()
                    validation_extra[f'validation_samples/{mode}'] = int(validation_mode_stats[index, 0].item())
            validation_loss = (
                training_args.ce_weight * validation_ce_loss
                + training_args.mse_weight * validation_mse_loss
            )
            logger.info(
                f"(step={completed_steps:07d}) Validation Loss total: {validation_loss:.6f}, "
                f"ce: {validation_ce_loss:.6f}, mse: {validation_mse_loss:.6f}"
            )
            if dist.get_rank() == 0:
                wandb.log(
                    {
                        "validation_loss": validation_loss,
                        "validation_ce": validation_ce_loss,
                        "validation_mse": validation_mse_loss,
                        **validation_extra,
                    },
                    step=completed_steps,
                )
                if training_args.four_mode_mixing:
                    logger.info(f"Four-mode validation: {validation_extra}")
                    with open(os.path.join(training_args.results_dir, "four_mode_validation.jsonl"), "a") as stream:
                        stream.write(json.dumps(dict(step=completed_steps, loss=validation_loss,
                            mse=validation_mse_loss, ce_normalization="token",
                            ce_weight=training_args.ce_weight, mse_weight=training_args.mse_weight,
                            **validation_extra)) + "\n")

            if dist.get_rank() == 0 and not should_save:
                logger.info(f"(step={completed_steps:07d}) validated without writing a checkpoint (save_steps)")
            if dist.get_rank() == 0 and should_save:
                if best_step is None or validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    best_step = completed_steps
                retain_last_and_best_checkpoints(
                    checkpoint_dir=training_args.checkpoint_dir,
                    last_step=completed_steps,
                    best_step=best_step,
                    best_validation_loss=best_validation_loss,
                    keep_weights_for_all_steps=training_args.keep_epoch_weights,
                    protected_steps=save_steps,
                )
                logger.info(
                    f"Retained last checkpoint {completed_steps:07d} and best checkpoint "
                    f"{best_step:07d} (validation loss {best_validation_loss:.6f})."
                )
                run_checkpoint_eval_command(
                    command=training_args.checkpoint_eval_command,
                    checkpoint_dir=training_args.checkpoint_dir,
                    step=completed_steps,
                    is_best=best_step == completed_steps,
                    logger=logger,
                )
            dist.barrier(group=checkpoint_object_group)

    model_writer.wait()
    logger.info("Done!")
    if dist.get_rank() == 0:
        wandb.finish()
    dist.destroy_process_group(checkpoint_object_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
