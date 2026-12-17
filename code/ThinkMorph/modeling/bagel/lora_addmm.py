"""Opt-in (11-09): text decoding's LoRA layers add their update with one addmm_ (InterleaveInferencer.lora_addmm).

peft's lora.Linear returns base(x) + lora_B(lora_A(dropout(x))) * scaling: after the two matmuls, the scaling
multiply and the add each launch a kernel and write a fresh tensor. Inside scope(True) a plain LoRA layer instead
adds lora_A(x) @ lora_B.weight.T * scaling into the base layer's fresh output with one addmm_ (beta 1): two kernels
fewer per LoRA layer, 392 per decoding step of the RL policy (7 und linears in each of 28 layers). A BLAS may round
the sum once where peft rounds the update first, so tokens and log-probs can differ from peft's by rounding; hence
off by default. On the H200 (torch 2.13, CUDA 13.0, the RL yaml's scaling 2) cuBLAS evidently rounds the update
before adding, as peft does: every LoRA output and draw was identical to peft's, and
decoding steps 2-6% faster at fast_decode graphs and 0-4% at lean (1-32 rows, two runs).

Scope: TextDecoder.step() (inferencer.py), the rollout's text decoding loop. Prefills, context updates, image draws
and the training forward and replay keep peft's forward. So does every layer the addmm cannot follow: grad mode,
extra arguments, a peft subclass, adapters disabled or merged, a base layer that is not an nn.Linear, dropout, a LoRA
variant (DoRA, ...), a LoRA bias, a peft without the attributes read here, and weights of mixed dtypes (float32 LoRA
weights under bf16 autocast; the colocated rollout's FSDP2 casts them to bf16 for the forward, so they qualify).
fast_decode's CUDA graphs record the addmm path only under recording(), with active() in their key, so graph and
eager steps still give the same draws.

Off installs nothing. The first scope of a process that ends without an error prints how many LoRA forwards took the
addmm path.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

_ACTIVE = ContextVar("thinkmorph_lora_addmm", default=False)
_RECORDING = ContextVar("thinkmorph_lora_addmm_recording", default=False)
_PEFT = {}  # peft's lora.Linear and its forward, once installed
STATS = {"addmm": 0}  # LoRA layer forwards that took the addmm path
_FIRST = {}  # the first scope's addmm forwards, once printed
_REPLAY = {"on": False, "inside": 0}


def active():
    return _ACTIVE.get()


@contextmanager
def scope(on):
    """LoRA layers inside take the addmm path when `on` (installing it the first time)."""
    if not on:
        yield
        return
    install()
    before = STATS["addmm"]
    token = _ACTIVE.set(True)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
    if not _FIRST:  # a step that raised did not run all its layers: the next one reports
        _FIRST["addmm"] = n = STATS["addmm"] - before
        print(f"[lora_addmm] the first decoding step of this process: {n} LoRA layer forwards took the addmm path"
              + ("" if n else " (none: no LoRA layer, or each ran peft's forward, e.g. in another dtype)"),
              flush=True)


@contextmanager
def recording():
    """A CUDA graph recorded inside may take the addmm path (its key must hold active())."""
    token = _RECORDING.set(True)
    try:
        yield
    finally:
        _RECORDING.reset(token)


@contextmanager
def replay_scope():
    install()
    _REPLAY["on"] = True
    _REPLAY["inside"] += 1
    try:
        yield
    finally:
        _REPLAY["inside"] -= 1


def install():
    if _PEFT:
        return
    from peft.tuners.lora.layer import Linear

    _PEFT["Linear"], _PEFT["forward"] = Linear, Linear.forward
    Linear.forward = _forward


def _forward(self, x, *args, **kwargs):
    peft_forward = _PEFT["forward"]
    replayed = _REPLAY["on"] and self.training and (_REPLAY["inside"] > 0 or torch.is_grad_enabled())
    if replayed:
        fused = _replay_forward(self, x, args, kwargs)
        return peft_forward(self, x, *args, **kwargs) if fused is None else fused
    if (not _ACTIVE.get() or args or kwargs or torch.is_grad_enabled() or type(self) is not _PEFT["Linear"]
            or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing() and not _RECORDING.get())):
        return peft_forward(self, x, *args, **kwargs)
    variants = getattr(self, "lora_variant", None)
    if (variants is None or not hasattr(self, "_cast_input_dtype") or self.disable_adapters or self.merged
            or not isinstance(self.base_layer, nn.Linear)):
        return peft_forward(self, x)
    adapters = [a for a in self.active_adapters if a in self.lora_A.keys()]
    for a in adapters:
        if (a in variants or not isinstance(self.lora_dropout[a], nn.Identity)
                or not isinstance(self.lora_A[a], nn.Linear) or not isinstance(self.lora_B[a], nn.Linear)
                or self.lora_B[a].bias is not None):
            return peft_forward(self, x)
    result = self.base_layer(x)  # F.linear: a fresh tensor, so adding into it changes nothing else
    torch_result_dtype = result.dtype
    for a in adapters:
        lora_A, lora_B, scaling = self.lora_A[a], self.lora_B[a], self.scaling[a]
        x = self._cast_input_dtype(x, lora_A.weight.dtype)
        down = lora_A(x)
        weight = lora_B.weight
        if result.dtype == down.dtype == weight.dtype and result.is_contiguous():
            out = result.view(-1, result.shape[-1])
            out.addmm_(down.reshape(-1, down.shape[-1]), weight.t(), beta=1.0, alpha=float(scaling))
            STATS["addmm"] += 1
        else:  # peft's sum
            result = result + lora_B(down) * scaling
    return result.to(torch_result_dtype)


def _replay_forward(self, x, args, kwargs):
    if args or kwargs or type(self) is not _PEFT["Linear"]:
        return None
    variants = getattr(self, "lora_variant", None)
    if (variants is None or not hasattr(self, "_cast_input_dtype") or self.disable_adapters or self.merged
            or not isinstance(self.base_layer, nn.Linear)):
        return None
    adapters = [a for a in self.active_adapters if a in self.lora_A.keys()]
    for a in adapters:
        if (a in variants or not isinstance(self.lora_dropout[a], nn.Identity)
                or not isinstance(self.lora_A[a], nn.Linear) or not isinstance(self.lora_B[a], nn.Linear)
                or self.lora_A[a].bias is not None or self.lora_B[a].bias is not None):
            return None
    result = self.base_layer(x)
    if result.dim() != 2 or not result.is_contiguous():
        return None
    for a in adapters:
        lora_A, lora_B, scaling = self.lora_A[a], self.lora_B[a], self.scaling[a]
        down = lora_A(self._cast_input_dtype(x, lora_A.weight.dtype))
        if down.dtype != result.dtype:
            down = down.to(result.dtype)
        weight = lora_B.weight if lora_B.weight.dtype == result.dtype else lora_B.weight.to(result.dtype)
        if torch.is_grad_enabled() and (result.requires_grad or down.requires_grad or weight.requires_grad):
            result = torch.addmm(result, down, weight.t(), beta=1.0, alpha=float(scaling))
        else:
            result.addmm_(down, weight.t(), beta=1.0, alpha=float(scaling))
        STATS["replay"] = STATS.get("replay", 0) + 1
    return result


__all__ = ["STATS", "active", "install", "recording", "replay_scope", "scope"]
