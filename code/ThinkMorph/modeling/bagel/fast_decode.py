"""Opt-in fast paths for BatchTextDecoder.step (its fast_decode argument).

An eager decoding step is bound by the host, not the device: for n rows it
waits on the device about 6 + n times and makes about 450 module calls, each
through whatever accelerate, FSDP2 and activation-checkpointing hooks wrap
the model. Two levels cut that down.

"lean" runs the same step with one pinned copy of the rows' inputs, attention
metadata built once per step instead of once per layer, forbidden-token
masks that never read the device, and one read of every row's token, runaway
flag and log-prob.

"graphs" is lean plus CUDA graphs over the dense per-layer work. Graph 0
holds the token embedding, the rotary tables and layer 0's q/k/v; graph i+1
holds layer i's o_proj, residuals and MLP followed by layer i+1's q/k/v (the
final norm after the last layer). Attention against the slot cache, lm_head
and sampling stay eager. Graphs are recorded per exact row count, since
padding rows would change the matmul rounding, into one private memory pool
per language model, and are recorded again when a weight moves or a module
changes. They bypass every hook on the modules they skip, so each such hook
must be a no-op at decoding time; anything else decodes at lean, with one
warning per reason. Steps of one language model are serialized by a lock.

Tokens, log-probs and random streams stay bit-identical to the eager step
(with lora_addmm.py's scope on, both take its addmm path).

Hazards. Every recording registers the default CUDA generator, so no other
thread may draw from it while a graph records (the graphs themselves draw
nothing). Cudagraph trees and torch._C._cuda_clearCublasWorkspaces free the
cuBLAS workspace the graphs recorded against. PEFT attributes edited in place
(scaling) are seen only at the next full check; call release() after editing
them.
"""

import functools
import gc
import logging
import operator
import os
import sys
import threading
import time

import torch
from torch import nn
import torch.nn.modules.module as _module_mod
from torch.nn.utils import parametrize
from torch.utils.hooks import RemovableHandle

from . import lora_addmm as _lora_addmm
from . import qwen2_navit
from .qwen2_navit import BatchDecodeCache, PackedAttentionMoT, Qwen2ForCausalLM, Qwen2Model, Qwen2MoTDecoderLayer

logger = logging.getLogger(__name__)

FAST_DECODE_LEVELS = ("lean", "graphs")
CAPTURE_RESERVE_BYTES = 4 << 30  # below this much free device memory, release the cache before recording
TRANSIENT_RETRIES = 3  # steps of one run that may find the weights still sharded before it settles on lean

_LMS_LOCK = threading.Lock()
_GLOBAL_HOOKS = (
    "_global_forward_pre_hooks", "_global_forward_hooks", "_global_forward_hooks_always_called",
    "_global_forward_hooks_with_kwargs", "_global_backward_pre_hooks", "_global_backward_hooks",
)
_FSDP = "torch.distributed.fsdp._fully_shard._fsdp_state"
_AC = "torch.distributed.algorithms._checkpoint.checkpoint_wrapper"
_TRAINING = operator.attrgetter("training")


def _loaded(module, name):
    """module.name if module is already imported, else None (nothing of it can be in use)."""
    return getattr(sys.modules.get(module), name, None)


def check_level(level):
    """The fast_decode level named by level ("lean" or "graphs"), or None for the eager step."""
    if level is None or level is False:
        return None
    if isinstance(level, str):
        name = level.strip().lower()
        if name in ("", "off", "none", "false"):
            return None
        if name in FAST_DECODE_LEVELS:
            return name
    raise ValueError(f"fast_decode must be one of {FAST_DECODE_LEVELS} or None, got {level!r}")


class CaptureBroken(RuntimeError):
    """A CUDA graph capture that could not begin or end: the caching allocator and the default CUDA generator may
    still be capturing, so the process cannot go on decoding (not even at lean) or drawing."""

    fatal = True  # callers that recover from a failed decoding step or drawing re-raise errors with this set


def _new_graph():
    """(graph, True) for a CUDA graph that capture_end leaves uninstantiated; (graph, False) where torch has no
    keep_graph, and capture_end instantiates it."""
    try:
        return torch.cuda.CUDAGraph(keep_graph=True), True
    except TypeError:
        return torch.cuda.CUDAGraph(), False


def lean_capture(stream, pool, fn):
    """Record fn into a new CUDA graph on stream from the private pool; returns the graph and fn's outputs.

    This is torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode="thread_local")
    without its device sync and cache release; those only free memory, so here they run (after
    the device's queued work) only when free memory is below CAPTURE_RESERVE_BYTES. thread_local
    checks this thread's CUDA calls as global does but lets the process's other threads (the
    rollout's tool threads) run while this records. The garbage collector is off while it records,
    so no finalizer makes a CUDA call that is unsafe during a capture. An error of fn propagates
    once the capture has ended; a capture that cannot begin or end raises CaptureBroken. Where
    torch has keep_graph, the graph is instantiated once the capture has ended, so a failed
    instantiation raises an ordinary error (OutOfMemoryError if it ran out of memory).
    """
    graph, keep = _new_graph()
    free, _ = torch.cuda.mem_get_info(stream.device)
    if free < CAPTURE_RESERVE_BYTES:
        torch.cuda.synchronize(stream.device)
        torch.cuda.empty_cache()
    collecting = gc.isenabled()
    gc.disable()
    try:
        with torch.cuda.stream(stream):
            try:
                graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            except Exception as error:
                raise CaptureBroken(f"a CUDA graph capture could not begin: {error}") from error
            try:
                out = fn()
            finally:
                try:
                    graph.capture_end()
                except TimeoutError:  # an evaluation deadline that fell due as the capture ended
                    raise
                except Exception as error:
                    raise CaptureBroken(f"a CUDA graph capture could not end: {error}") from error
    finally:
        if collecting:
            gc.enable()
    if keep:
        try:
            graph.instantiate()
        except RuntimeError as error:  # torch reports cudaGraphInstantiate running out of memory as a CUDA error
            if isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" not in str(error):
                raise
            raise torch.cuda.OutOfMemoryError(f"instantiating a CUDA graph: {error}") from error
    return graph, out


def _autocast_state():
    try:
        return torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
    except (AttributeError, TypeError):  # torch < 2.4
        return torch.is_autocast_enabled(), torch.get_autocast_gpu_dtype()


def _state_getters():
    getters = []
    for name, args in (
        ("_get_fp32_precision_getter", ("cuda", "matmul")),
        ("_get_fp32_precision_getter", ("cuda", "all")),
        ("_get_cublas_allow_tf32", ()),
        ("_get_cublas_allow_bf16_reduced_precision_reduction", ()),
        ("_get_cublas_allow_fp16_reduced_precision_reduction", ()),
        ("_get_cublas_allow_fp16_accumulation", ()),
        ("_get_blas_preferred_backend", ()),
        ("_get_sm_carveout_experimental", ()),
        ("_get_float32_matmul_precision", ()),
        ("_get_deterministic_algorithms", ()),
    ):
        getter = getattr(torch._C, name, None)
        if getter is not None:
            getters.append(functools.partial(getter, *args))
    getters += [torch.get_default_dtype, functools.partial(os.environ.get, "CUBLAS_WORKSPACE_CONFIG")]
    return tuple(getters)


_STATE_GETTERS = _state_getters()


def _global_state():
    """The process-wide settings that choose the kernels a graph records."""
    values = []
    for getter in _STATE_GETTERS:
        try:
            values.append(repr(getter()))
        except Exception as error:  # a getter this build has but cannot answer
            values.append(type(error).__name__)
    return tuple(values)


def _modes():
    return torch._C._len_torch_function_stack(), torch._C._len_torch_dispatch_stack()


def _same_device(a, b):
    """True if a and b (devices, names or CUDA indexes) name the same device."""
    try:
        a, b = (torch.device("cuda", x) if isinstance(x, int) else torch.device(x) for x in (a, b))
    except (TypeError, ValueError, RuntimeError):
        return False
    a, b = (torch.device("cuda", torch.cuda.current_device()) if x.type == "cuda" and x.index is None else x
            for x in (a, b))
    return a == b


def _layer(block):
    """The decoder layer inside an activation-checkpointing wrapper, or block itself."""
    return getattr(block, "_checkpoint_wrapped_module", block)


def _stock(module, cls):
    """True if module runs cls's own forward and forward_inference."""
    return (isinstance(module, cls) and type(module).forward is cls.forward
            and type(module).forward_inference is cls.forward_inference
            and "forward_inference" not in vars(module))


def _accelerate_ok(module, forward, device):
    """True if forward is accelerate's device hook around the class forward that moves nothing."""
    if not (type(forward) is functools.partial and len(forward.args) == 1 and forward.args[0] is module
            and not forward.keywords):
        return False
    func = forward.func
    if (getattr(func, "__module__", None) != "accelerate.hooks"
            or getattr(func, "__qualname__", None) != "add_hook_to_module.<locals>.new_forward"):
        return False
    old = vars(module).get("_old_forward")
    if getattr(old, "__func__", None) is not type(module).forward or getattr(old, "__self__", None) is not module:
        return False
    align, sequential = _loaded("accelerate.hooks", "AlignDevicesHook"), _loaded("accelerate.hooks", "SequentialHook")
    hook = vars(module).get("_hf_hook")
    hooks = list(hook.hooks) if sequential is not None and type(hook) is sequential else [hook]
    return align is not None and all(
        type(h) is align and not h.offload and _same_device(h.execution_device, device) for h in hooks
    )


def _forward_ok(module, device):
    forward = vars(module).get("forward")
    return forward is None or _accelerate_ok(module, forward, device)


def _fsdp_state(hook):
    """The FSDP2 state whose single-module forward hook this is, else None."""
    cls = _loaded(_FSDP, "FSDPState")
    owner = getattr(hook, "__self__", None)
    if cls is None or not isinstance(owner, cls):
        return None
    func = getattr(hook, "__func__", None)
    return owner if func is cls._pre_forward or func is cls._post_forward else None


def _checkpoint_ok(wrapper):
    """True if wrapper is torch's non-reentrant CheckpointWrapper, which only calls the layer under no_grad."""
    cls, impl = _loaded(_AC, "CheckpointWrapper"), _loaded(_AC, "CheckpointImpl")
    if cls is None or not isinstance(wrapper, cls) or type(wrapper).forward is not cls.forward:
        return False
    fn = vars(wrapper).get("checkpoint_fn")
    if vars(wrapper).get("checkpoint_impl") is not impl.NO_REENTRANT or type(fn) is not functools.partial or fn.args:
        return False
    if fn.func is _loaded("torch.utils.checkpoint", "checkpoint"):
        return fn.keywords == {"use_reentrant": False}
    unirl = _loaded("unirl.train.backend.fsdp.wrap", "_checkpoint_with_kwarg_snapshots")
    return unirl is not None and fn.func is unirl and not fn.keywords


def _plan(lm):
    """The modules whose calls the graphs skip, the modules they call, the layer blocks and the layers."""
    model = lm.model
    blocks = list(model.layers)
    layers = [_layer(block) for block in blocks]
    skipped = [model]
    roots = [model.embed_tokens, model.rotary_emb, model.norm]
    for block, layer in zip(blocks, layers):
        attn = layer.self_attn
        skipped += [block, layer, attn] if layer is not block else [layer, attn]
        roots += [layer.input_layernorm, layer.post_attention_layernorm, layer.mlp,
                  attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, attn.q_norm, attn.k_norm]
    called = list(dict.fromkeys(module for root in roots for module in root.modules()))
    return skipped, called, blocks, layers


def unsupported(lm, cache, found=None):
    """Why lm cannot decode from graphs now, as (reason, transient), or None if it can.

    transient: the weights are still sharded, which the next eager step through the FSDP2 hooks
    fixes. found, if given, collects the FSDP2 states whose forward hooks the graphs skip.
    """
    if torch.is_grad_enabled():
        return "grad mode is on", False
    if _modes() != (0, 0):
        return "a torch function or dispatch mode is active", False
    if not isinstance(cache, BatchDecodeCache) or not cache.key_buffers:
        return "the cache is not a loaded BatchDecodeCache", False
    model = getattr(lm, "model", None)
    if not _stock(lm, Qwen2ForCausalLM) or not _stock(model, Qwen2Model):
        return "the language model is not a stock Qwen2ForCausalLM", False
    if not model.use_moe or not len(model.layers):
        return "the language model is not a Mixture-of-Transformers Qwen2", False
    for block in model.layers:
        layer = _layer(block)
        if layer is not block and not _checkpoint_ok(block):
            return f"a decoder layer is wrapped in {type(block).__name__}", False
        if not _stock(layer, Qwen2MoTDecoderLayer) or not _stock(layer.self_attn, PackedAttentionMoT):
            return "a decoder layer is not a stock Qwen2MoTDecoderLayer", False
    skipped, called, blocks, layers = _plan(lm)
    if any(m.__dict__.get("enable_taylorseer", False) for m in (model, *blocks, *layers)):
        return "TaylorSeer is enabled on the language model", False
    if "dynamic" in str(getattr(model.rotary_emb, "rope_type", "")):
        return "the rotary embedding rescales dynamically", False
    embed = model.embed_tokens
    if type(embed) is not nn.Embedding or embed.max_norm is not None:
        return "the token embedding is not a plain nn.Embedding", False
    training = next(filter(_TRAINING, (*skipped, *called)), None)
    if training is not None:
        return f"{type(training).__name__} is in training mode", False
    devices = {buffer.device for buffer in cache.key_buffers.values()}
    device = next(iter(devices))
    if len(devices) != 1 or device.type != "cuda":
        return "the cache is not on one CUDA device", False
    dtensor = _loaded("torch.distributed.tensor", "DTensor")
    for module in called:
        for tensor in (*module._parameters.values(), *module._buffers.values()):
            if tensor is None:
                continue
            if dtensor is not None and isinstance(tensor, dtensor):
                return "FSDP has not gathered the weights yet", True
            if tensor.numel() and not tensor.untyped_storage().nbytes():
                return "a weight has no storage (FSDP resharded it)", True
            if tensor.device != device:
                return f"a weight is on {tensor.device}, the cache on {device}", False
    if any(getattr(_module_mod, name, None) for name in _GLOBAL_HOOKS):
        return "a global module hook is registered", False
    states = []
    for module in skipped:
        if module._backward_hooks or module._backward_pre_hooks or module._forward_hooks_always_called:
            return f"{type(module).__name__} has a backward or always-called hook", False
        for hook in (*module._forward_pre_hooks.values(), *module._forward_hooks.values()):
            state = _fsdp_state(hook)
            if state is None:
                return f"{type(module).__name__} has a forward hook", False
            states.append(state)
        if getattr(module, "_compiled_call_impl", None) is not None:
            return f"{type(module).__name__} is compiled", False
        if not _forward_ok(module, device):
            return f"{type(module).__name__} has a patched forward", False
    for module in called:
        if (module._forward_pre_hooks or module._forward_hooks or module._forward_hooks_always_called
                or module._backward_hooks or module._backward_pre_hooks):
            return f"{type(module).__name__} has a hook", False
        if getattr(module, "_compiled_call_impl", None) is not None:
            return f"{type(module).__name__} is compiled", False
        if not _forward_ok(module, device):
            return f"{type(module).__name__} has a patched forward", False
        if parametrize.is_parametrized(module):
            return f"{type(module).__name__} is parametrized", False
    weight_dtype = embed.weight.dtype
    for state in dict.fromkeys(states):
        policy = state._mp_policy
        if policy.output_dtype not in (None, weight_dtype) or (
            policy.cast_forward_inputs and policy.param_dtype not in (None, weight_dtype)
        ):
            return "FSDP casts the hidden states to another dtype", False
    if found is not None:
        found.extend(dict.fromkeys(states))
    return None


class _Same:
    """Equal only to a _Same of the same object (identity, not ==); keeps the object alive."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, _Same) and other.value is self.value

    def __hash__(self):
        return id(self.value)


def _pointer(tensor):
    try:
        return tensor.data_ptr()
    except RuntimeError:  # tensor subclasses without storage
        return None


def _freeze(value, depth=4):
    """A comparable snapshot of value: plain data by value, tensors by identity and address, the rest by identity."""
    if value is None or isinstance(value, (bool, int, str, bytes, torch.dtype, torch.device)):
        return value
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, torch.Tensor):
        return _Same(value), _pointer(value), tuple(value.shape), value.dtype, value.device
    if depth > 0:
        if isinstance(value, (list, tuple)):
            return type(value), tuple(_freeze(item, depth - 1) for item in value)
        if isinstance(value, (set, frozenset)):
            return type(value), frozenset(_freeze(item, depth - 1) for item in value)
        if isinstance(value, dict):
            return type(value), tuple((_freeze(k, depth - 1), _freeze(v, depth - 1)) for k, v in value.items())
    return _Same(value)


_UNWATCHED = {"_parameters", "_buffers", "_modules", "training"}  # compared on their own


def _structure(skipped, called, layers, policies):
    """What the graphs bake in besides the weights' values."""
    return (
        _Same(qwen2_navit.apply_rotary_pos_emb),
        tuple((type(m), _Same(m)) for m in skipped),
        tuple((a.num_heads, a.head_dim, a.num_key_value_heads, a.hidden_size, a.layer_idx)
              for a in (layer.self_attn for layer in layers)),
        tuple((type(m), _Same(m), _Same(m._parameters), _Same(m._buffers),
               _freeze({k: v for k, v in vars(m).items() if k not in _UNWATCHED})) for m in called),
        tuple(policies),
    )


def _adapter_state(module):
    """The PEFT flags a LoRA layer's forward branches on."""
    get = module.__dict__.get
    return get("_disable_adapters"), repr(get("_active_adapter")), tuple(get("merged_adapters", ()))


def _fsdp_casts(policies, dtypes):
    """True if a skipped FSDP2 hook would cast a tensor of one of dtypes to another dtype."""
    return any(
        (policy.cast_forward_inputs and policy.param_dtype and dtypes - {policy.param_dtype})
        or (policy.output_dtype and dtypes - {policy.output_dtype})
        for policy in policies
    )


class _Graphs:
    """The graphs of one language model and what they were recorded against (lm.__dict__)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.last_stream = self.pool = self.stream = None
        self.decoders = {}  # (autocast, inference mode, global state, lora_addmm, rows) -> GraphDecoder, or None: lean
        self.layout = self.structure = None
        self.stores, self.names, self.tensors, self.ptrs = [], [], [], []
        self.watched, self.adapters, self.taylor, self.policies = [], [], (), []
        self.handles = self.watch = None
        self.warned, self.failed = set(), False
        self.stats = dict(captures=0, capture_seconds=0.0, recaptures=0, graph_steps=0, lean_steps=0, checks=0)

    def __reduce__(self):  # copies and pickles of the model start without graphs
        return _Graphs, ()

    def clear(self):
        """Drop every recorded graph once the device is done with them."""
        if self.decoders and self.last_stream is not None:
            self.last_stream.synchronize()
        self.decoders = {}
        self.pool = None

    def _watch(self):
        return (
            tuple(map(_TRAINING, self.watched)),
            tuple(map(_adapter_state, self.adapters)),
            tuple(m.__dict__.get("enable_taylorseer", False) for m in self.taylor),
        )

    def unchanged(self):
        """True if nothing the last full check passed has visibly changed (the per-step check)."""
        return (
            not torch.is_grad_enabled()
            and _modes() == (0, 0)
            and RemovableHandle.next_id == self.handles
            and all(map(operator.is_, map(dict.get, self.stores, self.names), self.tensors))
            and list(map(torch.Tensor.data_ptr, self.tensors)) == self.ptrs
            and self._watch() == self.watch
        )

    def refresh(self, lm, states):
        """Remember what a passed full check saw; forget the graphs if a weight moved or a module changed."""
        skipped, called, blocks, layers = _plan(lm)
        entries = [(store, name, tensor) for module in called for store in (module._parameters, module._buffers)
                   for name, tensor in store.items() if tensor is not None]
        self.stores = [store for store, _, _ in entries]
        self.names = [name for _, name, _ in entries]
        self.tensors = [tensor for _, _, tensor in entries]
        self.ptrs = [tensor.data_ptr() for tensor in self.tensors]
        policies = [state._mp_policy for state in states]
        layout = tuple((t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.device) for t in self.tensors)
        structure = _structure(skipped, called, layers, policies)
        if layout != self.layout or structure != self.structure:
            if self.decoders:
                self.stats["recaptures"] += 1
            self.clear()
            self.layout, self.structure = layout, structure
        self.watched = skipped + called
        self.adapters = [m for m in called if "merged_adapters" in m.__dict__ and "_disable_adapters" in m.__dict__]
        self.taylor = (lm.model, *blocks, *layers)
        self.policies = policies
        self.watch = self._watch()
        self.handles = RemovableHandle.next_id


def stats(lm):
    """Counters of lm's graphs: captures, capture_seconds, recaptures, graph_steps, lean_steps, checks."""
    graphs = lm.__dict__.get("_fast_decode_graphs")
    return dict(graphs.stats) if graphs is not None else {}


def release(lm):
    """Drop lm's graphs; the caching allocator frees their pool at torch.cuda.empty_cache() (or when it runs short).
    A decoder run that already settled on lean stays lean until its rows finish; other runs check the model in full
    at their next step and record again."""
    with _LMS_LOCK:
        graphs = lm.__dict__.pop("_fast_decode_graphs", None)
    if graphs is not None:
        with graphs.lock:
            graphs.clear()


def _warn(graphs, reason):
    if reason not in graphs.warned:
        graphs.warned.add(reason)
        logger.warning("fast_decode=graphs decodes at lean: %s.", reason)


def graph_forward(lm, run, cache, tokens, positions):
    """The final hidden states of one decoding step replayed from lm's graphs, or None to run it eagerly.

    run is the caller's state for its current run of steps (BatchTextDecoder.graph_run); cache is
    the step's BatchDecodeCache after select(); tokens and positions are the rows' int64 inputs.
    """
    graphs = lm.__dict__.get("_fast_decode_graphs")
    if graphs is None:
        with _LMS_LOCK:
            graphs = lm.__dict__.setdefault("_fast_decode_graphs", _Graphs())
    with graphs.lock:
        decoder = _decoder(graphs, lm, run, cache, int(tokens.shape[0]))
        if decoder is None:
            graphs.stats["lean_steps"] += 1
            return None
        stream = torch.cuda.current_stream(tokens.device)
        if graphs.last_stream is not None and graphs.last_stream != stream:
            stream.wait_stream(graphs.last_stream)
        graphs.last_stream = stream
        hidden = decoder.step(tokens, positions, cache)
        graphs.stats["graph_steps"] += 1
        return hidden


def _decoder(graphs, lm, run, cache, rows):
    """The GraphDecoder for this step, recorded if new, or None to decode at lean."""
    if graphs.failed or run.get("state") == "lean":
        return None
    if run.get("state") != "ok" or not graphs.unchanged():
        graphs.stats["checks"] += 1
        states = []
        problem = unsupported(lm, cache, states)
        if problem is not None:
            reason, transient = problem
            if transient and run.get("retries", 0) < TRANSIENT_RETRIES:
                run["state"], run["retries"] = "retry", run.get("retries", 0) + 1
            else:
                run["state"] = "lean"
                _warn(graphs, reason)
            return None
        graphs.refresh(lm, states)
        run["state"] = "ok"
    key = (_autocast_state(), torch.is_inference_mode_enabled(), _global_state(), _lora_addmm.active(), rows)
    if key not in graphs.decoders:
        device = next(iter(cache.key_buffers.values())).device
        if graphs.pool is None:
            graphs.pool = torch.cuda.graph_pool_handle()
        if graphs.stream is None or graphs.stream.device != device:
            graphs.stream = torch.cuda.Stream(device)
        start = time.perf_counter()
        try:
            decoder = GraphDecoder(lm, rows, graphs.pool, graphs.stream)
        except (TimeoutError, CaptureBroken):  # an evaluation deadline (the graphs are fine), or a broken process
            raise
        except torch.cuda.OutOfMemoryError:
            graphs.clear()
            run["state"] = "lean"  # this run of steps only: the next one records again
            _warn(graphs, "recording ran out of GPU memory")
            return None
        except Exception as error:
            graphs.failed = True  # until release(lm)
            graphs.clear()
            _warn(graphs, f"recording failed ({type(error).__name__}: {error})")
            return None
        graphs.stats["captures"] += 1
        graphs.stats["capture_seconds"] += time.perf_counter() - start
        if _fsdp_casts(graphs.policies, decoder.dtypes):
            _warn(graphs, "FSDP would cast the hidden states to another dtype")
            decoder = None
        graphs.decoders[key] = decoder
    return graphs.decoders[key]


def _qkv(attn, hidden, cos, sin):
    """PackedAttentionMoT.forward_inference ("und") up to the attention call."""
    q = attn.q_proj(hidden).view(-1, attn.num_heads, attn.head_dim)
    k = attn.k_proj(hidden).view(-1, attn.num_key_value_heads, attn.head_dim)
    v = attn.v_proj(hidden).view(-1, attn.num_key_value_heads, attn.head_dim)
    q, k = qwen2_navit.apply_rotary_pos_emb(attn.q_norm(q), attn.k_norm(k), cos, sin, unsqueeze_dim=1)
    return q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)


class GraphDecoder:
    """The graphs of one row count: Qwen2Model.forward_inference ("und") around eager attention.

    Holds lm.model, never lm. Inputs go in through ids, pos and attn_in, allocated outside the
    pool; cos, sin, each layer's q/k/v and final stay allocated in it. The hidden states between
    graphs go back to the pool, which every row count shares, so outputs hold only within one
    step, and steps must not overlap (graph_forward holds graphs.lock and orders the streams).
    """

    def __init__(self, lm, rows, pool, stream):
        self.model = lm.model
        self.layers = [_layer(block) for block in self.model.layers]
        self.pool, self.stream, self.rows = pool, stream, int(rows)
        device = stream.device
        self.ids = torch.zeros(self.rows, dtype=torch.long, device=device)
        self.pos = torch.zeros_like(self.ids)
        self.attn_in = [
            torch.zeros(self.rows, layer.self_attn.num_heads, layer.self_attn.head_dim,
                        dtype=torch.bfloat16, device=device)
            for layer in self.layers
        ]
        self.graphs, self.dtypes = [], set()
        caching = torch.is_autocast_cache_enabled()
        torch.set_autocast_cache_enabled(False)  # autocast's weight casts run inside the graphs
        try:
            x, self.cos, self.sin, *qkv = self._record(self._pre)
            self.qkv = [tuple(qkv)]
            for index in range(len(self.layers)):
                out = self._record(functools.partial(self._post, index, x))
                if index + 1 < len(self.layers):
                    x, *qkv = out
                    self.qkv.append(tuple(qkv))
                else:
                    (self.final,) = out
        finally:
            torch.set_autocast_cache_enabled(caching)

    def _pre(self):
        x = self.model.embed_tokens(self.ids)
        cos, sin = self.model.rotary_emb(x, self.pos.unsqueeze(0))
        cos, sin = cos.squeeze(0), sin.squeeze(0)
        first = self.layers[0]
        self.dtypes.update((x.dtype, cos.dtype, sin.dtype))
        return (x, cos, sin) + _qkv(first.self_attn, first.input_layernorm(x), cos, sin)

    def _post(self, index, x):
        layer = self.layers[index]
        attn = layer.self_attn
        x = x + attn.o_proj(self.attn_in[index].reshape(-1, attn.hidden_size))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        self.dtypes.add(x.dtype)
        if index + 1 < len(self.layers):
            following = self.layers[index + 1]
            return (x,) + _qkv(following.self_attn, following.input_layernorm(x), self.cos, self.sin)
        final = self.model.norm(x)
        self.dtypes.add(final.dtype)
        return (final,)

    def _record(self, fn):
        current = torch.cuda.current_stream(self.stream.device)
        self.stream.wait_stream(current)
        try:
            with _lora_addmm.recording():  # LoRA layers record the path eager steps of this key take
                with torch.cuda.stream(self.stream):
                    fn()  # warm-up, so this stream's cuBLAS workspace exists before recording
                graph, out = lean_capture(self.stream, self.pool, fn)
        finally:
            current.wait_stream(self.stream)
        self.graphs.append(graph)
        return out

    def step(self, tokens, positions, cache):
        """One decoding step: replay the graphs around eager attention; a copy of the final hidden states."""
        self.ids.copy_(tokens)
        self.pos.copy_(positions)
        self.graphs[0].replay()
        for index, layer in enumerate(self.layers):
            q, k, v = self.qkv[index]
            out = cache.attend(layer.self_attn.layer_idx, q, k, v, True, True)
            if out.dtype != self.attn_in[index].dtype:
                raise RuntimeError(f"fast_decode: attention returned {out.dtype}, "
                                   f"recorded for {self.attn_in[index].dtype}")
            self.attn_in[index].copy_(out)
            self.graphs[index + 1].replay()
        return self.final.clone()
