# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import logging
import json
import os
import shutil


def create_logger(logging_dir, rank, filename="log"):
    """
    Create a logger that writes to a log file and stdout.
    """
    if rank == 0 and logging_dir is not None:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[
                logging.StreamHandler(), 
                logging.FileHandler(f"{logging_dir}/{filename}.txt")
            ]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def get_latest_ckpt(checkpoint_dir):
    """Return the latest checkpoint that completed the full save protocol.

    A numeric directory is created before its files are fully written, so the
    numerically largest directory may be a partial checkpoint after a worker is
    preempted. ``retain_last_and_best_checkpoints`` updates ``last`` only after
    every rank has finished saving; use that atomic marker for auto-resume.
    """
    checkpoint_dir = os.path.realpath(checkpoint_dir)
    last_checkpoint = os.path.join(checkpoint_dir, "last")
    if not os.path.islink(last_checkpoint):
        return None

    resolved_checkpoint = os.path.realpath(last_checkpoint)
    if (
        os.path.dirname(resolved_checkpoint) != checkpoint_dir
        or not os.path.basename(resolved_checkpoint).isdigit()
        or not os.path.isdir(resolved_checkpoint)
    ):
        return None
    return resolved_checkpoint


def load_checkpoint_retention_state(checkpoint_dir):
    state_path = os.path.join(checkpoint_dir, "checkpoint_state.json")
    if not os.path.exists(state_path):
        return {"best_step": None, "best_validation_loss": float("inf"), "last_step": None}
    with open(state_path, "r", encoding="utf-8") as state_file:
        state = json.load(state_file)
    return {
        "best_step": state.get("best_step"),
        "best_validation_loss": state.get(
            "best_validation_loss",
            state.get("best_train_loss", float("inf")),
        ),
        "last_step": state.get("last_step"),
    }


# Files a checkpoint needs only in order to resume training. The weights that
# an evaluation reads live in model.safetensors, which is not in this set.
RESUME_ONLY_CHECKPOINT_FILES = (
    "ema.safetensors",
    "scheduler.pt",
    "data_status.pt",
)
RESUME_ONLY_CHECKPOINT_PREFIXES = ("optimizer.",)


def _strip_to_weights(path):
    """Delete a checkpoint's resume-only files, keeping model.safetensors.

    Returns the number of bytes reclaimed. A directory that has already been
    stripped is left alone, and a missing model.safetensors means the directory
    was never a usable checkpoint, so it is removed outright.
    """
    weights = os.path.join(path, "model.safetensors")
    if not os.path.isfile(weights):
        size = sum(
            os.path.getsize(os.path.join(path, entry))
            for entry in os.listdir(path)
            if os.path.isfile(os.path.join(path, entry))
        )
        shutil.rmtree(path)
        return size

    reclaimed = 0
    for entry in os.listdir(path):
        entry_path = os.path.join(path, entry)
        if not os.path.isfile(entry_path):
            continue
        if entry in RESUME_ONLY_CHECKPOINT_FILES or entry.startswith(
            RESUME_ONLY_CHECKPOINT_PREFIXES
        ):
            reclaimed += os.path.getsize(entry_path)
            os.remove(entry_path)
    return reclaimed


def retain_last_and_best_checkpoints(
    checkpoint_dir,
    last_step,
    best_step,
    best_validation_loss,
    keep_weights_for_all_steps=False,
    protected_steps=(),
):
    """Keep only the latest and lowest-validation-loss checkpoint directories, and every step in
    ``protected_steps`` (checkpoints written at steps the user chose to keep, with their full state).

    With ``keep_weights_for_all_steps`` a superseded step keeps its
    model.safetensors and loses only its resume-only files, so a per-epoch
    evaluation can still read that epoch's weights after a later epoch has
    saved. Auto-resume is unaffected: it resumes from ``last``, which always
    keeps its full state.
    """
    retained_steps = {int(last_step), int(best_step)} | {int(step) for step in protected_steps}
    state = {
        "last_step": int(last_step),
        "best_step": int(best_step),
        "best_validation_loss": float(best_validation_loss),
    }
    state_path = os.path.join(checkpoint_dir, "checkpoint_state.json")
    temporary_state_path = f"{state_path}.tmp"
    with open(temporary_state_path, "w", encoding="utf-8") as state_file:
        json.dump(state, state_file, indent=2)
    os.replace(temporary_state_path, state_path)

    # ``last`` is the commit marker used by auto-resume. Preserve the previous
    # target until all metadata for the new checkpoint is durable in the local
    # mount, then switch ``last`` atomically as the final metadata operation.
    for alias, step in (("best", best_step), ("last", last_step)):
        alias_path = os.path.join(checkpoint_dir, alias)
        temporary_alias_path = os.path.join(checkpoint_dir, f".{alias}.tmp")
        if os.path.lexists(temporary_alias_path):
            os.unlink(temporary_alias_path)
        os.symlink(f"{int(step):07d}", temporary_alias_path)
        os.replace(temporary_alias_path, alias_path)

    # Cleanup must happen after ``last`` advances. If the process is interrupted
    # before that point, the old marker still has its old checkpoint directory.
    for entry in os.listdir(checkpoint_dir):
        path = os.path.join(checkpoint_dir, entry)
        if entry.isdigit() and os.path.isdir(path) and int(entry) not in retained_steps:
            if keep_weights_for_all_steps:
                _strip_to_weights(path)
            else:
                shutil.rmtree(path)
