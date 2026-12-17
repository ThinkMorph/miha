"""Model-only checkpoints written in the background (--async_model_saves; joint run 2026-10-26).

save() runs FSDP's FULL_STATE_DICT gather (a collective on every rank, offloaded to rank 0's CPU memory), casts the
floating tensors to the checkpoint dtype, and hands the dict to one background thread on rank 0, which writes
<checkpoint_dir>/.<step>.incomplete/model.safetensors plus model_only.json and renames the folder to <step>
(the same layout as a full checkpoint's weights, so evaluation reads it unchanged). Training resumes as soon as
the gather is done. At most one write is in flight: a save waits for the previous write first, as does wait()
before the full end-of-run checkpoint. These folders never become checkpoints/last (nothing to resume from).
"""
import gc
import json
import os
import shutil
import threading
import time

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

from train.fsdp_utils import cast_floating_state_dict_


class AsyncModelWriter:
    def __init__(self, logger):
        self.logger = logger
        self.thread = None
        self.error = None

    def wait(self):
        if self.thread is not None:
            started = time.time()
            self.thread.join()
            self.thread = None
            if time.time() - started > 1:
                self.logger.info(f"waited {time.time() - started:.0f}s for the previous background checkpoint write")
        if self.error is not None:
            error, self.error = self.error, None
            raise RuntimeError(f"background checkpoint write failed: {error}")

    def _write(self, state_dict, checkpoint_dir, step):
        try:
            started = time.time()
            name = f"{step:07d}"
            staging = os.path.join(checkpoint_dir, f".{name}.incomplete")
            final = os.path.join(checkpoint_dir, name)
            if os.path.lexists(staging):
                shutil.rmtree(staging)
            os.makedirs(staging)
            save_file(state_dict, os.path.join(staging, "model.safetensors"))
            with open(os.path.join(staging, "model_only.json"), "w") as f:
                json.dump(dict(step=step, contents="model.safetensors only (--async_model_saves); no optimizer, "
                                                   "scheduler or data state", tensors=len(state_dict),
                               write_seconds=round(time.time() - started, 1)), f, indent=2)
            if os.path.lexists(final):
                raise FileExistsError(final)
            os.replace(staging, final)
            self.logger.info(f"background checkpoint {final} written in {time.time() - started:.0f}s")
        except Exception as error:  # surfaced by the next wait()
            self.error = repr(error)
            self.logger.error(f"background checkpoint write of step {step} failed: {error!r}")
        finally:
            state_dict.clear()
            gc.collect()

    def save(self, checkpoint_dir, step, model, model_save_dtype):
        self.wait()
        started = time.time()
        torch.cuda.synchronize()
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                                  FullStateDictConfig(rank0_only=True, offload_to_cpu=True)):
            state_dict = model.state_dict()
        if dist.get_rank() == 0:
            cast_floating_state_dict_(state_dict, model_save_dtype)
            os.makedirs(checkpoint_dir, exist_ok=True)
            self.thread = threading.Thread(target=self._write, args=(state_dict, checkpoint_dir, step),
                                           name=f"ckpt-{step}", daemon=False)
            self.thread.start()
            self.logger.info(f"(step={step:07d}) weights gathered to rank 0 memory in {time.time() - started:.0f}s; "
                             "writing in the background, training continues")
        else:
            del state_dict
        torch.cuda.empty_cache()
