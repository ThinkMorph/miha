"""Opt-in fast path for Bagel.generate_image and generate_image_batch (their fast_draw argument).

An eager drawing waits on the device at every denoising step. generate_image_batch waits in every layer of every
CFG branch: the attention sizes its merge and the kernel's maximum lengths from the context and query lengths,
which reach it as device tensors. generate_image passes them and its index tensors from the host, so the language
model plans each of its forwards there (qwen2_navit.PlannedCache) and its layers do not wait; the rest of each
forward still does, and the Euler update copies each velocity back to the host latents. That is about 11 waits
per CFG step for one image (368 with qwen2_navit.CONTEXT_PLAN off) and about 400 for two in a batch.

"nosync" builds, once per drawing (once per set of CFG branches in generate_image_batch), a FlowCache per
context holding the merge indexes and the cumulative and maximum lengths of every step; moves the index
tensors to the device and embeds the text tokens and latent positions once; and keeps the latents and their
Euler update on the device, rounded as the host update rounds them. Each layer merges the same tensors and
calls the same kernel with the same arguments, so the latents are bit-identical to the eager ones. They are
returned on the noise's device, as the eager drawing returns them: Inferencer.decode_image permutes them with
an einsum, which CUDA autocast runs in bfloat16 for a device latent but not for a host one, so a host noise's
latents decode differently once on the device.

"fused" also replaces each layer's RMS norms, residual adds, q and k head norms, RoPE, query-into-context merge
and silu with the Triton kernels of fused_kernels.py, which round every value as the eager operations do
(fused_kernels.self_check verifies that on this device
before the first fused forward), and copies the timestep frequencies to the device once per drawing. It needs
bfloat16 hidden states, hidden-state norm weights and contexts; head norm weights may be bfloat16 or float32.

"graphs" records each CFG branch's fused forward on its first step (each set of branches' in
generate_image_batch) into a CUDA graph, on a side stream and from that branch's own memory pool, and replays it
on the new latents at the other steps. Every recording registers the default CUDA generator, so no other thread
may draw from it while a graph records (the graphs themselves draw nothing). Cudagraph trees and
torch._C._cuda_clearCublasWorkspaces free the cuBLAS workspace the graphs recorded against.

Both skip the FSDP2 hooks of the language model's blocks, which only gather the weights and cast inputs that are
already bfloat16: a forward that finds the weights resharded runs at nosync, through the hooks, and the next is
checked again. With reshard_after_forward: true they never stay gathered, so such a drawing stays at nosync.

A model the fused path cannot serve runs at the next lower level (graphs, then fused, then nosync), with one
warning per reason. A drawing this path cannot serve at all (TaylorSeer, a language model that is not a stock
Mixture-of-Transformers Qwen2, weights, contexts or noise off one CUDA device, contexts that do not hold their
lengths) draws eagerly, with one warning per reason.
"""

import functools
import itertools
import logging
import math
import os
import time

import torch
import torch.nn.modules.module as _module_mod
from torch.nn.utils import parametrize
from tqdm import tqdm

from . import fused_kernels, qwen2_navit
from .fast_decode import (
    CaptureBroken, TRANSIENT_RETRIES, _GLOBAL_HOOKS, _TRAINING, _checkpoint_ok, _forward_ok, _fsdp_casts, _fsdp_state,
    _layer, _loaded, _modes, _stock, lean_capture,
)
from .modeling_utils import TimestepEmbedder
from .qwen2_navit import FlowCache, NaiveCache, PackedAttentionMoT, Qwen2ForCausalLM, Qwen2Model, Qwen2MoTDecoderLayer

logger = logging.getLogger(__name__)

FAST_DRAW_LEVELS = ("nosync", "fused", "graphs")

stats = dict(checks=0, nosync=0, fused=0, graphs=0, records=0, record_seconds=0.0)  # forwards by the path they ran

_WARNED, _DEGRADED = set(), set()
_RMS_FORWARD, _MLP_FORWARD = qwen2_navit.Qwen2RMSNorm.forward, qwen2_navit.Qwen2MLP.forward
_TIME_FORWARD, _TIME_EMBEDDING = TimestepEmbedder.forward, TimestepEmbedder.__dict__["timestep_embedding"]


def check_level(level):
    """The fast_draw level named by level ("nosync", "fused" or "graphs"), or None for the eager drawing."""
    if level is None or level is False:
        return None
    if isinstance(level, str):
        name = level.strip().lower()
        if name in ("", "off", "none", "false"):
            return None
        if name in FAST_DRAW_LEVELS:
            return name
    raise ValueError(f"fast_draw must be one of {FAST_DRAW_LEVELS} or None, got {level!r}")


def _warn(reason):
    """Log once per reason that a drawing runs eagerly; returns None."""
    if reason not in _WARNED:
        _WARNED.add(reason)
        logger.warning("fast_draw draws eagerly: %s.", reason)
    return None


def _degrade(level, fallback, reason):
    """Log once per (fallback, reason) that a drawing asked to run at level runs at fallback."""
    if (fallback, reason) not in _DEGRADED:
        _DEGRADED.add((fallback, reason))
        logger.warning("fast_draw=%s draws at %s: %s.", level, fallback, reason)


def _unsupported(bagel):
    """Why bagel's layers cannot draw from FlowCaches, or None if they can."""
    lm = bagel.language_model
    model = getattr(lm, "model", None)
    if not _stock(lm, Qwen2ForCausalLM) or not _stock(model, Qwen2Model):
        return "the language model is not a stock Qwen2ForCausalLM"
    if not bagel.use_moe or not model.use_moe:
        return "the language model has no generation experts"
    for block in model.layers:
        layer = _layer(block)
        if layer is not block and not _checkpoint_ok(block):
            return f"a decoder layer is wrapped in {type(block).__name__}"
        if not _stock(layer, Qwen2MoTDecoderLayer) or not _stock(layer.self_attn, PackedAttentionMoT):
            return "a decoder layer is not a stock Qwen2MoTDecoderLayer"
        if vars(block).get("enable_taylorseer", False) or vars(layer).get("enable_taylorseer", False):
            return "a decoder layer still has TaylorSeer on from an earlier drawing"
    return None


def _device(bagel, caches, noise_device):
    """The one CUDA device of the drawing's weights, contexts and noise (unless on the host), or None (warned)."""
    reason = _unsupported(bagel)
    if reason is not None:
        return _warn(reason)
    num_layers = len(bagel.language_model.model.layers)
    devices = set() if noise_device.type == "cpu" else {noise_device}
    for cache in caches:
        if type(cache) is not NaiveCache or cache.num_layers != num_layers:
            return _warn("a context is not a NaiveCache of the language model's layers")
        for tensor in (*cache.key_cache.values(), *cache.value_cache.values()):
            if tensor is None:
                return _warn("a context is empty")
            devices.add(tensor.device)
    for module in (bagel.language_model, bagel.vae2llm, bagel.llm2vae, bagel.time_embedder, bagel.latent_pos_embed):
        devices.update(tensor.device for tensor in itertools.chain(module.parameters(), module.buffers()))
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        return _warn("the model, its contexts and the noise are not on one CUDA device")
    return next(iter(devices))


def _holds(cache, rows):
    """True if every layer of cache holds exactly rows keys and values."""
    return all(tensor.shape[0] == rows for tensor in (*cache.key_cache.values(), *cache.value_cache.values()))


def _schedule(device, num_timesteps, timestep_shift, cfg_interval, cfg_text_scale, cfg_img_scale):
    """generate_image's timesteps (on the host), dts (on device) and each step's (text scale, image scale, branches)."""
    timesteps = torch.linspace(1, 0, num_timesteps, device=device)
    timesteps = timestep_shift * timesteps / (1 + (timestep_shift - 1) * timesteps)
    dts = timesteps[:-1] - timesteps[1:]
    timesteps = timesteps[:-1].cpu()
    steps = []
    for t in timesteps:
        if t > cfg_interval[0] and t <= cfg_interval[1]:
            text_scale, img_scale = cfg_text_scale, cfg_img_scale
        else:
            text_scale, img_scale = 1.0, 1.0
        branches = (0,) + ((1,) if text_scale > 1.0 else ()) + ((2,) if img_scale > 1.0 else ())
        steps.append((text_scale, img_scale, branches))
    return timesteps, dts, steps


def _appended(q_lens, kv_lens, query_indexes, key_value_indexes):
    """True if one query sequence follows its one context: context rows [0, kv), query rows [kv, kv + q)."""
    if len(q_lens) != 1:
        return False
    merged = torch.cat([key_value_indexes.cpu(), query_indexes.cpu()])
    return torch.equal(merged, torch.arange(kv_lens[0] + q_lens[0], dtype=merged.dtype))


def _persist(flow, device):
    limit = float(os.environ.get("BAGEL_DRAW_PERSIST_KV_GIB", "0") or 0) * 2 ** 30
    if limit <= 0 or torch.device(device).type != "cuda":
        return None
    extra = 0
    for tensor in (*flow.key_cache.values(), *flow.value_cache.values()):
        if tensor is None:
            return None
        extra += flow.total * tensor[0].numel() * tensor.element_size()
    free = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return {} if extra <= limit and 2 * extra <= free else None


def _flow(past, q_lens, kv_lens, query_indexes, key_value_indexes, device, appended):
    """The FlowCache of past for query sequences of q_lens over contexts of kv_lens (host ints)."""
    k_lens = [q + kv for q, kv in zip(q_lens, kv_lens)]

    def cumulative(lengths):
        return torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32).to(device)

    flow = FlowCache(past, sum(k_lens), query_indexes.to(device), key_value_indexes.to(device),
                     cumulative(q_lens), cumulative(k_lens), max(q_lens), max(k_lens), appended)
    flow.merged = _persist(flow, device)
    return flow


def _velocity(bagel, sequence, flow, text_indexes, vae_indexes, **inputs):
    """_forward_flow's velocity of one CFG branch: llm2vae of the language model's pass over flow, at the latents."""
    output = bagel.language_model.forward_inference(
        packed_query_sequence=sequence, past_key_values=flow, update_past_key_values=False, is_causal=False,
        mode="gen", packed_vae_token_indexes=vae_indexes, packed_text_indexes=text_indexes, **inputs,
    )
    return bagel.llm2vae(output.packed_query_sequence)[vae_indexes]


def _euler(x_t, v_t, dt):
    """x_t - v_t * dt rounded as generate_image's update rounds it: with dt on the host, as its host product
    (v_t * dt at float32, rounded once to v_t's dtype); with dt on the device, as written."""
    if dt.device.type == "cpu":
        return x_t - (v_t.float() * dt).to(v_t.dtype)
    return x_t - v_t * dt


def _time_ok(embedder, device):
    """True if embedder's call is TimestepEmbedder's own, so _time_embedding gives its bits."""
    return (
        type(embedder) is TimestepEmbedder and TimestepEmbedder.forward is _TIME_FORWARD
        and TimestepEmbedder.__dict__.get("timestep_embedding") is _TIME_EMBEDDING
        and "timestep_embedding" not in vars(embedder) and _forward_ok(embedder, device)
        and not (embedder._forward_pre_hooks or embedder._forward_hooks or embedder._forward_hooks_always_called
                 or embedder._backward_hooks or embedder._backward_pre_hooks)
        and getattr(embedder, "_compiled_call_impl", None) is None
        and not any(getattr(_module_mod, name, None) for name in _GLOBAL_HOOKS)
    )


def _time_freqs(embedder, device):
    """The frequencies TimestepEmbedder.timestep_embedding builds on the host per call (max_period 10000), on device."""
    half = embedder.frequency_embedding_size // 2
    return torch.exp(-math.log(10000) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(device)


def _time_embedding(embedder, t, freqs):
    """embedder(t) from frequencies already on the device, so the step does not wait for their copy."""
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if embedder.frequency_embedding_size % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedder.mlp(embedding)


class _NotCovered(RuntimeError):
    """A fused kernel declined its inputs; the forward has written nothing that outlives it."""


def _need(out, what):
    if out is None:
        raise _NotCovered(f"the fused kernels do not cover the {what}")
    return out


def _norm(norm, x, residual=None):
    """norm(x), or with residual (norm(residual + x), residual + x)."""
    return _need(fused_kernels.rms_norm(x, norm.weight, norm.variance_epsilon, residual=residual), "RMS norms")


def _mlp(mlp, h):
    """mlp(h) with its silu and product in one kernel."""
    return mlp.down_proj(_need(fused_kernels.silu_mul(mlp.gate_proj(h), mlp.up_proj(h)), "MLP activation"))


def _fused_plan(bagel):
    """bagel's hidden-state norms, head norm pairs, MLPs and the other modules whose calls the fused forward skips."""
    model = bagel.language_model.model
    hidden, head_pairs, mlps, skipped = [model.norm, model.norm_moe_gen], [], [], [model, model.rotary_emb]
    for block in model.layers:
        layer = _layer(block)
        attn = layer.self_attn
        hidden += [layer.input_layernorm, layer.input_layernorm_moe_gen,
                   layer.post_attention_layernorm, layer.post_attention_layernorm_moe_gen]
        head_pairs += [(attn.q_norm, attn.q_norm_moe_gen), (attn.k_norm, attn.k_norm_moe_gen)]
        mlps += [layer.mlp, layer.mlp_moe_gen]
        skipped += [block, layer, attn] if layer is not block else [layer, attn]
    return hidden, head_pairs, mlps, skipped


def _skip_problem(module, device, states):
    """Why the fused forward may not skip module's call, or None; collects the FSDP2 states of its forward hooks."""
    if module._backward_hooks or module._backward_pre_hooks or module._forward_hooks_always_called:
        return f"{type(module).__name__} has a backward or always-called hook"
    for hook in (*module._forward_pre_hooks.values(), *module._forward_hooks.values()):
        state = _fsdp_state(hook)
        if state is None:
            return f"{type(module).__name__} has a forward hook"
        states.append(state)
    if getattr(module, "_compiled_call_impl", None) is not None:
        return f"{type(module).__name__} is compiled"
    if not _forward_ok(module, device):
        return f"{type(module).__name__} has a patched forward"
    return None


def _fused_unsupported(bagel, device):
    """Why the fused forward cannot replace bagel's language model now, as (reason, transient), or None if it can.

    transient: FSDP2 has not gathered the weights, which the next forward through its hooks does, or the kernels'
    self-check raised an error that may pass (running out of memory).
    """
    if torch.is_grad_enabled():
        return "grad mode is on", False
    if _modes() != (0, 0):
        return "a torch function or dispatch mode is active", False
    if not fused_kernels.available():
        return "Triton is not installed", False
    model = bagel.language_model.model
    if "dynamic" in str(getattr(model.rotary_emb, "rope_type", "")):
        return "the rotary embedding rescales dynamically", False
    attns = [_layer(block).self_attn for block in model.layers]
    if any(attn.head_dim != 128 or attn.num_heads * attn.head_dim != attn.hidden_size for attn in attns):
        return "an attention layer's heads are not 128 wide", False
    if len({(attn.num_heads, attn.num_key_value_heads) for attn in attns}) != 1:
        return "the attention layers differ in head counts", False
    hidden, head_pairs, mlps, skipped = _fused_plan(bagel)
    norms = [*hidden, *(norm for pair in head_pairs for norm in pair)]
    if any(type(norm) is not qwen2_navit.Qwen2RMSNorm or parametrize.is_parametrized(norm) for norm in norms):
        return "a norm is not a plain Qwen2RMSNorm", False
    if qwen2_navit.Qwen2RMSNorm.forward is not _RMS_FORWARD or qwen2_navit.Qwen2MLP.forward is not _MLP_FORWARD:
        return "Qwen2RMSNorm or Qwen2MLP is patched", False
    if any(type(mlp) is not qwen2_navit.Qwen2MLP or not fused_kernels.is_silu(mlp.act_fn) for mlp in mlps):
        return "an MLP is not a stock silu Qwen2MLP", False
    modules = list(dict.fromkeys(itertools.chain(model.modules(), bagel.llm2vae.modules())))
    training = next(filter(_TRAINING, modules), None)
    if training is not None:
        return f"{type(training).__name__} is in training mode", False
    dtensor = _loaded("torch.distributed.tensor", "DTensor")
    for module in modules:
        for tensor in (*module._parameters.values(), *module._buffers.values()):
            if tensor is None:
                continue
            if dtensor is not None and isinstance(tensor, dtensor):
                return "FSDP has not gathered the weights yet", True
            if tensor.numel() and not tensor.untyped_storage().nbytes():
                return "a weight has no storage (FSDP resharded it)", True
            if tensor.device != device:
                return f"a weight is on {tensor.device}, the drawing on {device}", False
    if any(norm.weight.dtype != torch.bfloat16 for norm in hidden):
        return "a hidden-state norm's weight is not bfloat16", False
    head_dtypes = set()
    for text_norm, gen_norm in head_pairs:
        weight_dtype = text_norm.weight.dtype
        if gen_norm.weight.dtype != weight_dtype or weight_dtype not in (torch.bfloat16, torch.float32):
            return "a head norm pair's weights are not both bfloat16 or both float32", False
        if text_norm.variance_epsilon != gen_norm.variance_epsilon:
            return "a head norm pair has two epsilons", False
        head_dtypes.add(weight_dtype)
    if any(getattr(_module_mod, name, None) for name in _GLOBAL_HOOKS):
        return "a global module hook is registered", False
    states = []
    activations = [mlp.act_fn for mlp in mlps if isinstance(mlp.act_fn, torch.nn.Module)]
    for module in (*skipped, *norms, *mlps, *activations):
        reason = _skip_problem(module, device, states)
        if reason is not None:
            return reason, False
    if _fsdp_casts([state._mp_policy for state in dict.fromkeys(states)], {torch.bfloat16}):
        return "FSDP casts the hidden states to another dtype", False
    heads = (attns[0].num_heads, attns[0].num_key_value_heads)
    for dtype in sorted(head_dtypes, key=str):
        try:
            reason = fused_kernels.self_check(device, bagel.hidden_size, *heads, dtype)
        except (TimeoutError, CaptureBroken):
            raise
        except Exception as error:  # out of memory, which self_check does not keep: a later forward checks again
            return f"the self-check failed ({type(error).__name__}: {error})", True
        if reason is not None:
            return reason, False
    return None


def _graphs_unsupported(bagel, device):
    """Why the modules a fused forward still calls cannot be recorded into a graph, or None if they can."""
    roots = [bagel.llm2vae]
    for block in bagel.language_model.model.layers:
        layer = _layer(block)
        attn = layer.self_attn
        roots += [attn.q_proj, attn.q_proj_moe_gen, attn.k_proj, attn.k_proj_moe_gen,
                  attn.v_proj, attn.v_proj_moe_gen, attn.o_proj, attn.o_proj_moe_gen]
        for mlp in (layer.mlp, layer.mlp_moe_gen):
            roots += [mlp.gate_proj, mlp.up_proj, mlp.down_proj]
    for module in dict.fromkeys(called for root in roots for called in root.modules()):
        if (module._forward_pre_hooks or module._forward_hooks or module._forward_hooks_always_called
                or module._backward_hooks or module._backward_pre_hooks):
            return f"{type(module).__name__} has a hook"
        if getattr(module, "_compiled_call_impl", None) is not None:
            return f"{type(module).__name__} is compiled"
        if not _forward_ok(module, device):
            return f"{type(module).__name__} has a patched forward"
        if parametrize.is_parametrized(module):
            return f"{type(module).__name__} is parametrized"
    return None


def _covered(text, image, dest, rows, total):
    """True if text and image index each of rows once and dest names rows distinct rows below total (one wait)."""
    merged = torch.cat([text.long(), image.long(), dest.long()]).cpu()
    indexes, dest = merged[:rows].sort().values, merged[rows:].sort().values
    return (torch.equal(indexes, torch.arange(rows)) and dest.numel() == rows and int(dest[0]) >= 0
            and int(dest[-1]) < total and bool((dest[1:] > dest[:-1]).all()))


def _part(bagel, text_embedding, flow, text, image, position_ids, rows, device):
    """_fused_forward's arguments for one CFG branch or batch layout (all but h_g), or None if not covered."""
    num_text = text.numel()
    caches = (*flow.key_cache.values(), *flow.value_cache.values())
    if (num_text < 1 or image.numel() < 1 or num_text + image.numel() != rows or position_ids.numel() != rows
            or text_embedding.shape[0] != num_text or text_embedding.dtype != torch.bfloat16
            or any(tensor.dtype != torch.bfloat16 for tensor in caches)):
        return None
    past = caches[0].shape[0]
    if any(tensor.shape[0] != past for tensor in caches) or (flow.appended and past + rows != flow.total):
        return None
    dest = torch.arange(past, past + rows, device=device) if flow.appended else flow.query_indexes.long()
    if not _covered(text, image, dest, rows, flow.total):
        return None
    cos, sin = bagel.language_model.model.rotary_emb(text_embedding, position_ids.unsqueeze(0))
    inverse = torch.empty(rows, dtype=torch.long, device=device)
    inverse[text] = torch.arange(num_text, device=device)
    inverse[image] = torch.arange(num_text, rows, device=device)
    return dict(h_t=text_embedding, flow=flow, text=text, image=image, cos=cos.squeeze(0).contiguous(),
                sin=sin.squeeze(0).contiguous(), inverse=inverse, dest=dest)


def _sequence(text_embedding, text_indexes, x_embed, vae_indexes, rows, hidden_size):
    """A callable giving a step's packed query sequence, built the first time a forward needs it."""

    def build():
        sequence = text_embedding.new_zeros((rows, hidden_size))
        sequence[text_indexes] = text_embedding
        sequence[vae_indexes] = x_embed
        return sequence

    return functools.cache(build)


def _nosync(bagel, sequence, flow, text_indexes, vae_indexes, inputs):
    return _velocity(bagel, sequence(), flow, text_indexes, vae_indexes, **inputs)


def _fused_forward(bagel, h_t, h_g, flow, text, image, cos, sin, inverse, dest):
    """_velocity's bits from the language model's parts: h_t and h_g are the text and image rows of the query."""
    model = bagel.language_model.model
    rows = text.numel() + image.numel()
    persist = None if torch.cuda.is_current_stream_capturing() else getattr(flow, "merged", None)
    pending = None  # the MLP outputs of the layer before, added to the residuals with the next layer's input norms
    for block in model.layers:
        layer = _layer(block)
        attn = layer.self_attn
        if pending is None:
            x_t, x_g = _norm(layer.input_layernorm, h_t), _norm(layer.input_layernorm_moe_gen, h_g)
        else:
            x_t, h_t = _norm(layer.input_layernorm, pending[0], h_t)
            x_g, h_g = _norm(layer.input_layernorm_moe_gen, pending[1], h_g)
        q = h_t.new_empty((rows, attn.num_heads, attn.head_dim))
        _need(fused_kernels.flow_head_norm_rope(
            attn.q_proj(x_t), attn.q_proj_moe_gen(x_g), attn.q_norm.weight, attn.q_norm_moe_gen.weight,
            cos, sin, inverse, attn.q_norm.variance_epsilon, q,
        ), "q head norms and RoPE")
        past_k, past_v = flow.key_cache[attn.layer_idx], flow.value_cache[attn.layer_idx]
        shape = (flow.total,) + tuple(past_k.shape[1:])
        kept = None if persist is None else persist.get(attn.layer_idx)
        if kept is not None:
            keys, values = kept
        elif flow.appended:
            keys, values = past_k.new_empty(shape), past_v.new_empty(shape)
            keys[:past_k.shape[0]] = past_k
            values[:past_v.shape[0]] = past_v
        else:
            keys, values = past_k.new_zeros(shape), past_v.new_zeros(shape)
        _need(fused_kernels.flow_head_norm_rope(
            attn.k_proj(x_t), attn.k_proj_moe_gen(x_g), attn.k_norm.weight, attn.k_norm_moe_gen.weight,
            cos, sin, inverse, attn.k_norm.variance_epsilon, keys, dest=dest,
            vt=attn.v_proj(x_t), vg=attn.v_proj_moe_gen(x_g), vout=values,
        ), "k head norms and RoPE")
        if kept is None:
            if not flow.appended:
                keys[flow.key_value_indexes] = past_k
                values[flow.key_value_indexes] = past_v
            if persist is not None:
                persist[attn.layer_idx] = (keys, values)
        out = qwen2_navit.flash_attn_varlen_func(
            q=q, k=keys, v=values, cu_seqlens_q=flow.cu_seqlens_q, cu_seqlens_k=flow.cu_seqlens_k,
            max_seqlen_q=flow.max_seqlen_q, max_seqlen_k=flow.max_seqlen_k, causal=False,
        ).reshape(-1, attn.hidden_size)
        y_t, h_t = _norm(layer.post_attention_layernorm, attn.o_proj(out[text]), h_t)
        y_g, h_g = _norm(layer.post_attention_layernorm_moe_gen, attn.o_proj_moe_gen(out[image]), h_g)
        pending = (_mlp(layer.mlp, y_t), _mlp(layer.mlp_moe_gen, y_g))
    final = h_t.new_zeros((rows, h_t.shape[1]))
    final[text] = _norm(model.norm, pending[0], h_t)[0]
    final[image] = _norm(model.norm_moe_gen, pending[1], h_g)[0]
    return bagel.llm2vae(final)[image]


class _Run:
    """One drawing's level, the per-branch inputs of its fused forwards, and its graphs."""

    def __init__(self, bagel, level, device):
        self.bagel, self.level, self.device = bagel, level, device
        self.ready, self.retries, self.replayed = False, 0, False
        self.parts, self.graphs = {}, {}
        self.g_in = self.stream = None
        embedder = bagel.time_embedder
        self.freqs = _time_freqs(embedder, device) if level != "nosync" and _time_ok(embedder, device) else None

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        try:
            self.close()
        except Exception:
            if kind is None:
                raise  # else the drawing's own error propagates
        return False

    def drop(self):
        """Release the graphs and the tensors they read without waiting: a block freed here is reused only behind
        the replays already queued, a recording first waits for them, and CUDA destroys a running graph once done."""
        self.parts, self.graphs, self.g_in = {}, {}, None

    def close(self):
        """Wait for the queued replays, whose GEMMs use the side stream's cuBLAS workspace, then drop()."""
        try:
            if self.replayed:
                torch.cuda.current_stream(self.device).synchronize()
                self.replayed = False
        finally:
            self.drop()

    def time_embedding(self, timestep):
        if self.freqs is None:
            return self.bagel.time_embedder(timestep)
        return _time_embedding(self.bagel.time_embedder, timestep, self.freqs)

    def velocity(self, key, h_g, nosync, prep):
        """One forward's velocity: from key's graph, the fused forward, or nosync() (prep() gives key's part)."""
        if self.level == "nosync" or not self._settled():
            stats["nosync"] += 1
            return nosync()
        if key not in self.parts:
            self.parts[key] = prep()
        part = self.parts[key]
        if part is None:
            return self._to_nosync(nosync, "the drawing's inputs are not covered")
        try:
            return self._graph(key, h_g, part) if self.level == "graphs" else self._fused(h_g, part)
        except _NotCovered as error:
            reason = str(error)
        return self._to_nosync(nosync, reason)

    def _settled(self):
        """True if this forward runs above nosync; weights FSDP2 has not gathered and a self-check that ran out of
        memory leave it to the next forward."""
        if self.ready:
            return True
        stats["checks"] += 1
        refused = _fused_unsupported(self.bagel, self.device)
        if refused is not None:
            reason, transient = refused
            if transient and self.retries < TRANSIENT_RETRIES:
                self.retries += 1
            else:
                _degrade(self.level, "nosync", reason)
                self.level = "nosync"
            return False
        self.ready = True
        if self.level == "graphs":
            reason = _graphs_unsupported(self.bagel, self.device)
            if reason is not None:
                _degrade(self.level, "fused", reason)
                self.level = "fused"
        return True

    def _to_nosync(self, nosync, reason):
        _degrade(self.level, "nosync", reason)
        self.level = "nosync"
        self.drop()
        stats["nosync"] += 1
        return nosync()

    def _fused(self, h_g, part):
        out = _fused_forward(self.bagel, h_g=h_g, **part)
        stats["fused"] += 1
        return out

    def _graph(self, key, h_g, part):
        """Replay key's graph on h_g, or record it (the outputs stay valid until the graph's next replay)."""
        if key in self.graphs:
            graph, out = self.graphs[key]
            self.g_in.copy_(h_g)
            graph.replay()
            self.replayed = True
            stats["graphs"] += 1
            return out
        started = time.perf_counter()
        try:
            out = self._record(key, h_g, part)
        except (TimeoutError, CaptureBroken, _NotCovered):
            raise
        except torch.cuda.OutOfMemoryError:
            reason = "recording ran out of GPU memory"
        except Exception as error:
            reason = f"recording failed ({type(error).__name__}: {error})"
        else:
            stats["records"] += 1
            stats["record_seconds"] += time.perf_counter() - started
            return out
        self.graphs = {}
        _degrade(self.level, "fused", reason)
        self.level = "fused"
        return self._fused(h_g, part)

    def _record(self, key, h_g, part):
        """Record key's forward into a graph from its own pool, on the side stream; returns the warm-up's velocity."""
        current = torch.cuda.current_stream(self.device)
        if self.stream is None:
            self.stream = torch.cuda.Stream(self.device)
        if self.g_in is None:  # outside the pools; a step's branches share it, and the layout drops it
            self.g_in = torch.empty_like(h_g)
        elif self.g_in.shape != h_g.shape or self.g_in.dtype != h_g.dtype:
            raise RuntimeError("a branch's latents differ in shape or dtype from the other branches'")
        self.g_in.copy_(h_g)
        fn = functools.partial(_fused_forward, self.bagel, h_g=self.g_in, **part)
        caching = torch.is_autocast_cache_enabled()
        torch.set_autocast_cache_enabled(False)
        self.stream.wait_stream(current)
        try:
            with torch.cuda.stream(self.stream):
                warm = fn()  # warm-up, so this stream's cuBLAS workspace and the kernels exist before recording
            warm.record_stream(current)
            graph, out = lean_capture(self.stream, torch.cuda.graph_pool_handle(), fn)
        finally:
            torch.set_autocast_cache_enabled(caching)
            current.wait_stream(self.stream)
        self.graphs[key] = (graph, out)
        return warm


def generate_image(
    bagel, level, *, packed_text_ids, packed_text_indexes, packed_init_noises, packed_vae_position_ids,
    packed_vae_token_indexes, packed_seqlens, packed_position_ids, packed_indexes, past_key_values, key_values_lens,
    packed_key_value_indexes, num_timesteps, timestep_shift, cfg_renorm_min, cfg_renorm_type, cfg_interval,
    cfg_text_scale, cfg_text_packed_query_indexes, cfg_text_packed_position_ids, cfg_text_past_key_values,
    cfg_text_key_values_lens, cfg_text_packed_key_value_indexes,
    cfg_img_scale, cfg_img_packed_query_indexes, cfg_img_packed_position_ids, cfg_img_past_key_values,
    cfg_img_key_values_lens, cfg_img_packed_key_value_indexes, cfg_type="parallel",
):
    """Bagel.generate_image's latents (on the noise's device) at level, or None to draw eagerly."""
    from .bagel import _combine_cfg  # bagel imports this module

    level = check_level(level)
    if level is None:
        return None
    bagel.language_model.model.enable_taylorseer = False
    timesteps, dts, steps = _schedule(packed_init_noises.device, num_timesteps, timestep_shift, cfg_interval,
                                      cfg_text_scale, cfg_img_scale)
    contexts = {
        0: (past_key_values, key_values_lens, packed_indexes, packed_key_value_indexes, packed_position_ids),
        1: (cfg_text_past_key_values, cfg_text_key_values_lens, cfg_text_packed_query_indexes,
            cfg_text_packed_key_value_indexes, cfg_text_packed_position_ids),
        2: (cfg_img_past_key_values, cfg_img_key_values_lens, cfg_img_packed_query_indexes,
            cfg_img_packed_key_value_indexes, cfg_img_packed_position_ids),
    }
    used = sorted({0}.union(*(branches for _, _, branches in steps)))
    if any(value is None for branch in used for value in contexts[branch]):
        return _warn("a CFG context is missing")
    device = _device(bagel, [contexts[branch][0] for branch in used], packed_init_noises.device)
    if device is None:
        return None

    q_lens = packed_seqlens.tolist()
    total = sum(q_lens)
    query_lens = packed_seqlens.to(device)
    flows, inputs = {}, {}
    for branch in used:
        past, kv_lens, query_indexes, key_value_indexes, position_ids = contexts[branch]
        kv_host = kv_lens.tolist()
        if (len(kv_host) != len(q_lens) or not _holds(past, sum(kv_host))
                or key_value_indexes.numel() != sum(kv_host) or query_indexes.numel() != total
                or position_ids.numel() != total):
            return _warn("a context does not hold the lengths it is drawn with")
        flow = _flow(past, q_lens, kv_host, query_indexes, key_value_indexes, device,
                     _appended(q_lens, kv_host, query_indexes, key_value_indexes))
        flows[branch] = flow
        inputs[branch] = dict(
            query_lens=query_lens, packed_query_position_ids=position_ids.to(device),
            packed_query_indexes=flow.query_indexes, key_values_lens=kv_lens.to(device),
            packed_key_value_indexes=flow.key_value_indexes,
        )
    text_indexes, vae_indexes = packed_text_indexes.to(device), packed_vae_token_indexes.to(device)
    text_embedding = bagel.language_model.model.embed_tokens(packed_text_ids.to(device))
    pos_embed = bagel.latent_pos_embed(packed_vae_position_ids.to(device))

    x_t = packed_init_noises.to(device)
    run = _Run(bagel, level, device)
    with run, torch.cuda.device(device):
        for i, t in tqdm(enumerate(timesteps), total=len(timesteps)):
            text_scale, img_scale, branches = steps[i]
            timestep = torch.full((x_t.shape[0],), float(t), dtype=timesteps.dtype, device=device)
            x_embed = bagel.vae2llm(x_t) + run.time_embedding(timestep) + pos_embed
            if x_embed.dtype != text_embedding.dtype:
                x_embed = x_embed.to(text_embedding.dtype)
            sequence = _sequence(text_embedding, text_indexes, x_embed, vae_indexes, total, bagel.hidden_size)
            v = {
                branch: run.velocity(
                    branch, x_embed,
                    functools.partial(_nosync, bagel, sequence, flows[branch], text_indexes, vae_indexes,
                                      inputs[branch]),
                    functools.partial(_part, bagel, text_embedding, flows[branch], text_indexes, vae_indexes,
                                      inputs[branch]["packed_query_position_ids"], total, device),
                )
                for branch in branches
            }
            v_t = _combine_cfg(v[0], v.get(1), v.get(2), text_scale, img_scale, cfg_renorm_type, cfg_renorm_min)
            x_t = _euler(x_t, v_t, dts[i])
    return x_t.to(packed_init_noises.device).split([length - 2 for length in q_lens])


def generate_image_batch(
    bagel, level, images, new_token_ids, *, num_timesteps, timestep_shift, cfg_renorm_min, cfg_renorm_type,
    cfg_interval, cfg_text_scale, cfg_img_scale,
):
    """Bagel.generate_image_batch's latents (on the noises' device) at level, or None to draw eagerly."""
    from .bagel import _combine_cfg  # bagel imports this module

    level = check_level(level)
    if level is None:
        return None
    bagel.language_model.model.enable_taylorseer = False
    noise_devices = {image["noise"].device for image in images}
    if len(noise_devices) != 1:
        return _warn("the noises are not on one device")
    noise_device = noise_devices.pop()
    timesteps, dts, steps = _schedule(noise_device, num_timesteps, timestep_shift, cfg_interval,
                                      cfg_text_scale, cfg_img_scale)
    used = sorted({0}.union(*(branches for _, _, branches in steps)))
    contexts = [image["contexts"][branch] for branch in used for image in images]
    device = _device(bagel, [cache for cache, _, _ in contexts], noise_device)
    if device is None:
        return None
    if not all(_holds(cache, int(kv_len)) for cache, kv_len, _ in contexts):
        return _warn("a context does not hold the lengths it is drawn with")

    for image in images:
        H, W = image["image_size"]
        image["num_tokens"] = (H // bagel.latent_downsample) * (W // bagel.latent_downsample)
    vae_position_ids = torch.cat([
        bagel.get_flattened_position_ids(
            image["image_size"][0], image["image_size"][1],
            bagel.latent_downsample,
            max_num_patches_per_side=bagel.max_latent_size,
        )
        for image in images
    ]).to(device)
    pos_embed = bagel.latent_pos_embed(vae_position_ids)
    x_ts = [image["noise"].to(device) for image in images]

    run = _Run(bagel, level, device)
    layout_branches = layout = flow = inputs = text_embedding = None
    with run, torch.cuda.device(device):
        for i, t in enumerate(timesteps):
            text_scale, img_scale, branches = steps[i]
            if branches != layout_branches:
                run.drop()  # the graphs read the merged contexts freed next
                layout = flow = inputs = text_embedding = None  # free the previous merged contexts first
                layout = bagel._image_batch_layout(images, branches, new_token_ids, device)
                q_lens = [tokens + 2 for tokens in layout["sequence_tokens"]]
                kv_lens = [int(image["contexts"][branch][1]) for branch in branches for image in images]
                # One sequence: the layout puts its context at [0, kv) and its query at [kv, kv + q).
                flow = _flow(layout["past_key_values"], q_lens, kv_lens, layout["packed_query_indexes"],
                             layout["packed_key_value_indexes"], device, appended=len(q_lens) == 1)
                inputs = dict(
                    query_lens=layout["query_lens"], packed_query_position_ids=layout["packed_position_ids"],
                    packed_query_indexes=flow.query_indexes, key_values_lens=layout["key_values_lens"],
                    packed_key_value_indexes=flow.key_value_indexes,
                )
                text_embedding = bagel.language_model.model.embed_tokens(layout["packed_text_ids"])
                layout_branches = branches

            x_t = torch.cat(x_ts, dim=0)
            timestep = torch.full((x_t.shape[0],), float(t), dtype=timesteps.dtype, device=device)
            x_embed = bagel.vae2llm(x_t) + run.time_embedding(timestep) + pos_embed
            if x_embed.dtype != text_embedding.dtype:
                x_embed = x_embed.to(text_embedding.dtype)
            gathered = x_embed[layout["vae_sources"]]
            text_indexes, vae_indexes = layout["packed_text_indexes"], layout["packed_vae_token_indexes"]
            sequence = _sequence(text_embedding, text_indexes, gathered, vae_indexes, layout["total_query"],
                                 bagel.hidden_size)
            v_all = run.velocity(
                branches, gathered,
                functools.partial(_nosync, bagel, sequence, flow, text_indexes, vae_indexes, inputs),
                functools.partial(_part, bagel, text_embedding, flow, text_indexes, vae_indexes,
                                  layout["packed_position_ids"], layout["total_query"], device),
            ).split(layout["sequence_tokens"])
            per_branch = {
                branch: v_all[position * len(images):(position + 1) * len(images)]
                for position, branch in enumerate(branches)
            }
            for index in range(len(images)):
                v_t = _combine_cfg(
                    per_branch[0][index],
                    per_branch[1][index] if 1 in per_branch else None,
                    per_branch[2][index] if 2 in per_branch else None,
                    text_scale, img_scale, cfg_renorm_type, cfg_renorm_min,
                )
                x_ts[index] = _euler(x_ts[index], v_t, dts[i])
    return [x_t.to(noise_device) for x_t in x_ts]
