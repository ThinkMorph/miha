"""Per-row pipelined rollout (11-03): every trajectory runs its own rounds, with no barrier between rounds.

The default AdaEval loop (BaseToolInferencer.batch_inference, and the engine's concurrent_tasks) is round-synchronous:
every question of a worker draws round r, then all tool calls run one after another, then round r+1 starts. A round
lasts as long as its longest text, so a question that answered in 100 tokens waits for one that thinks for 2,000, and
the worker's decoding time is the sum over rounds of each round's slowest text.

Here each trajectory is one coroutine (row): round -> status -> tool call -> next-round input -> round ..., as
agent-loop RL frameworks run multi-turn rollouts (verl AgentLoop, slime, SGLang's continuous batching across turns).
One long-lived batched text decoder serves every row: a row whose text ends leaves the batch at once, runs its tool
call and joins again with its next round while the others keep decoding. The worker's decoding time becomes the
longest single trajectory instead of the sum of per-round maxima.

The harness steps are AdaEval's own, applied to one item: BaseToolInferencer's batch_* methods on a shallow copy of
the inferencer whose manager holds only that item (_ItemView). Each row samples from its own random streams (they
follow the question id, round and attempt), so a row draws the same tokens it draws in the round-synchronous loop, up
to the rounding of the batched matmuls.

Scheduling:
- rounds hold their prefilled contexts (KV caches) while they run, so at most `slots` rows are inside a round; the
  others wait between rounds (RoundSlot), holding no GPU memory, or, with the wrapper's context cache (11-05,
  ThinkMorphBagel ContextCache), the contexts their last round started from, up to its cap;
- tool calls to online tools (Molmo Point over HTTP) run on a thread pool while the decoder keeps going; offline
  tools run inline, as before;
- images: a row asking for an image waits while texts decode; once max_batched_images are waiting, or the oldest has
  waited image_max_wait_s, or no text is decoding, the decoder stops taking new texts, lets the decoding ones finish
  (drain), frees its KV slots and runs the images as one gen_image_batch call, as the round-synchronous loop does
  after every round (the 50 denoising steps and CFG settings are unchanged);
- the decoder is dropped whenever it is empty and its KV buffers are cut down when its rows need less than half of
  them (capacity only grows inside a BatchDecodeCache).

Partial rollout support: run() returns when should_stop() says so; rows inside a round then have that round
withdrawn (RoundAborted: the item goes back to the start of the round) and every unfinished row stays paused between
rounds in the driver, to go on in the next run() call under the policy of that time.

11-03 (later), both opt-in, both leave every row's draws unchanged (each row samples from its own stream):
- image_preempt: "drain" (above, the default) lets the decoding texts finish before an image batch, so one long text
  holds the images and every row waiting behind them. "pause" runs the batch at once with the decoder's KV left on the
  GPU; "swap" first moves the decoding rows' KV to host memory (swap_out_row) and frees the decoder, then brings them
  back (swap_in_row) — vLLM's preemption by swapping, for when KV and image generation do not fit together.
- stop_mode: "withdraw" (the default) throws a stopped round away. "keep" swaps the rounds in flight out instead: the
  decoding rows' KV and decoder state go to host memory, the prefilled contexts the waiting requests hold move there in
  place, and the next run() puts them back and goes on mid-text (Kimi k1.5 / APRIL partial rollouts keep the tokens of
  an unfinished response). The tokens a row draws after the stop come from the new policy over the old policy's KV;
  each keeps the log-prob it was drawn with, which is what GRPO's tis_cap weighs.
A scheduling simulation puts the two together at +21% useful groups per hour
over the withdraw/drain partial rollout.

11-04, opt-in: kv_page_size > 0 gives the decoder a paged KV cache (paged_kv.py): KV memory follows the tokens the rows
hold instead of 32 slots x the longest row. When the pool cannot grow, the decoder makes room as vLLM does: a new
text waits, a row swapped out (swap_in) waits, and a step swaps its most recently joined rows out to host memory,
until rows leave the decoder (stats kv_full_waits / kv_preemptions; kv_peak_tokens is the most KV held). 11-09: with
the context cache (context_cache_gib), the contexts it keeps between rounds are dropped first
(kv_full_dropped_contexts): a later round rebuilding its context costs less than rows waiting.

11-14, opt-in: batched_prefill (with the wrapper's lazy_cfg_contexts) prefills the text segments rows add to their
contexts together. A row building its round's contexts yields a PrefillTextRequest per text segment instead of running
update_context_text alone (one short prompt per forward kept a B300 at ~50% of its power: prefills were 40-46% of the
rollout); waiting requests run as packed forwards (inferencer.update_context_text_batch, at most prefill_rows rows and
prefill_max_tokens tokens of context plus prompt each) once prefill_rows wait, the oldest has waited
prefill_max_wait_s, or nothing is decoding. A failed batch falls back to one forward per row. Image segments (tool
observations, drawn images) and the text before a drawn image go the same way (PrefillImageRequest: images batch
with images of their size only; inferencer.update_context_image_batch).
"""

from __future__ import annotations

import collections
import concurrent.futures
import copy
import ctypes
import gc
import logging
import os
import time
from contextlib import nullcontext
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def _host_rss_gib() -> float:
    try:
        with open("/proc/self/statm") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    except (OSError, ValueError, IndexError):
        return 0.0


def _host_used_gib() -> float:
    for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            with open(path) as handle:
                return int(handle.read().split()[0]) / 2 ** 30
        except (OSError, ValueError, IndexError):
            continue
    return _host_rss_gib()


def _trim_host(where: str) -> None:
    before = _host_rss_gib()
    gc.collect()
    try:
        release = getattr(torch._C, "_host_emptyCache", None)
        if release is not None:
            release()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception as error:
        logger.warning("PipelineDriver: host memory trim failed %s: %r", where, error)
    logger.info("PipelineDriver: host memory %s: %.1f -> %.1f GiB", where, before, _host_rss_gib())


class RoundSlot:
    """Yielded by a row before a round: resumed once fewer than `slots` rows are inside a round."""


class RoundEnd:
    """Yielded by a row after its round: frees its slot; resumed at once."""


class ToolCall:
    """Yielded by a row for its tool call: fn() runs on the thread pool (threaded) or inline; resumes with its value."""

    def __init__(self, fn: Callable[[], Any], threaded: bool) -> None:
        self.fn = fn
        self.threaded = bool(threaded)


class RoundAborted(BaseException):
    """Thrown into a row inside a round when the run stops (partial rollout). A BaseException, so that the round's own
    retry (ThinkMorphBagel._generate_round catches Exception) lets it through."""


ROUND_SLOT, ROUND_END = RoundSlot(), RoundEnd()


class _ItemView:
    """BaseToolInferencer whose dynamic batch is one item: its batch_* methods then run that item's harness steps."""

    def __init__(self, inferencer: Any, dataset: Any, meta: Dict[str, Any]) -> None:
        manager = copy.copy(inferencer.manager)
        manager.dynamic_batch = []
        manager.append_item(meta)  # builds the DynamicBatchItem as append_item_to_full does
        view = copy.copy(inferencer)
        view.manager = manager
        view.dataset = dataset
        self.inferencer = view
        self.item = manager.dynamic_batch[0]

    @property
    def finished(self) -> bool:
        return not self.inferencer.manager.dynamic_batch


def _rollback_round(item: Any) -> None:
    """Undo what a withdrawn round wrote before it ended: its trace events (conversation, images and responses are
    only written when a round ends, in ThinkMorphBagel._generate_item)."""
    start = getattr(item, "round_start", None)
    if start is not None:
        del item.event_trace[start["trace"]:]
    item.attempt_deadline = None


def row_coroutine(view: _ItemView, wrapper: Any, decoding: Dict[str, Any], online_tools: Iterable[str] = ()):
    """One trajectory: BaseToolInferencer.batch_inference's loop for a single item (rl_mode, tools on)."""
    inferencer, item, dataset = view.inferencer, view.item, view.inferencer.dataset
    online = set(online_tools)
    while True:
        yield ROUND_SLOT
        try:
            yield from wrapper._generate_item(item, decoding, concurrent=True)
        except RoundAborted:
            _rollback_round(item)
            yield ROUND_END
            continue
        yield ROUND_END
        inferencer.manager.update_item_status()
        for result in inferencer.pop_qualified_items():
            dataset.store_results(dict(idx=result["meta_data"]["idx"], results=result))
        if view.finished:
            cache = getattr(wrapper, "context_cache", None)
            if cache is not None:
                cache.drop(item)
            return
        inferencer.batch_parse_tool_config()
        tool_cfg = item.tool_cfg[item.current_round - 1] if item.status == "processing" else None
        api = (tool_cfg[0].get("API_name", tool_cfg[0].get("api_name")) if tool_cfg else None)
        yield ToolCall(inferencer.batch_get_tool_response, threaded=api in online)
        inferencer.batch_tool_response_to_next_round_input()


def _move_tensors(container: Any, device: Any, memo: Dict[int, Any]) -> None:
    """Move the KV tensors of a prefilled context (a gen_context dict, or a NaiveCache) to `device` in place, so
    every coroutine holding it sees the moved tensors. Tensors shared between contexts stay shared (memo)."""
    if container is None:
        return
    if isinstance(container, dict):
        _move_tensors(container.get("past_key_values"), device, memo)
        return
    for name in ("key_cache", "value_cache"):
        layers = getattr(container, name, None)
        if not isinstance(layers, (dict, list)):
            continue
        keys = layers.keys() if isinstance(layers, dict) else range(len(layers))
        for k in list(keys):
            tensor = layers[k]
            if not torch.is_tensor(tensor) or tensor.device == torch.device(device):
                continue
            moved = memo.get(id(tensor))
            if moved is None:
                moved = memo[id(tensor)] = tensor.to(device, non_blocking=False)
            layers[k] = moved


def _is_context(value: Any) -> bool:
    return (isinstance(value, dict) and "past_key_values" in value) or (
        hasattr(value, "key_cache") and hasattr(value, "value_cache"))


def _held_contexts(request: Any, coroutine: Any) -> List[Any]:
    """Every prefilled context a row stopped inside a round keeps alive: its request's, and the locals of each frame
    of its coroutine chain (gi_yieldfrom: the CFG contexts of _generate_from_context, for one)."""
    found = [getattr(request, name, None) for name in ("context", "cfg_text_context", "cfg_img_context")]
    generator, depth = coroutine, 0
    while generator is not None and depth < 32:
        frame = getattr(generator, "gi_frame", None)
        if frame is not None:
            found += [value for value in frame.f_locals.values() if _is_context(value)]
        generator, depth = getattr(generator, "gi_yieldfrom", None), depth + 1
    out, seen = [], set()
    for context in found:
        if context is not None and _is_context(context) and id(context) not in seen:
            seen.add(id(context))
            out.append(context)
    return out


def _contexts_device(contexts: List[Any]) -> Any:
    for context in contexts:
        cache = context.get("past_key_values") if isinstance(context, dict) else context
        layers = getattr(cache, "key_cache", None)
        values = list(layers.values()) if isinstance(layers, dict) else list(layers or [])
        for tensor in values:
            if torch.is_tensor(tensor):
                return tensor.device
    return None


def swap_out_row(decoder: Any, key: Any) -> Dict[str, Any]:
    """Take a decoding row out of a TextDecoder: its decoder state and its KV slot (copied to host memory). The row
    goes on where it stopped after swap_in_row, into this or another decoder."""
    if hasattr(decoder, "swap_out"):  # test decoders
        return decoder.swap_out(key)
    inner = decoder.decoder
    row = inner.rows.pop(key)
    inner.free.append(row.slot)
    cache = inner.cache
    if hasattr(cache, "export_slot"):  # paged_kv.py
        keys, values, length = cache.export_slot(row.slot)
        return {"row": row, "length": length, "keys": keys, "values": values, "device": cache.like[3]}
    length = cache.lengths[row.slot]
    keys = {layer: buf[row.slot, :length].to("cpu", copy=True) for layer, buf in cache.key_buffers.items()}
    values = {layer: buf[row.slot, :length].to("cpu", copy=True) for layer, buf in cache.value_buffers.items()}
    device = next(iter(cache.key_buffers.values())).device
    return {"row": row, "length": length, "keys": keys, "values": values, "device": device}


def swap_in_row(decoder: Any, key: Any, state: Dict[str, Any]) -> None:
    """Put a swapped-out row back into a TextDecoder (a free slot, its KV copied back, its state as it was)."""
    if hasattr(decoder, "swap_in"):
        decoder.swap_in(key, state)
        return
    import types

    inner = decoder.decoder
    if key in inner.rows:
        raise ValueError(f"swap_in_row: {key!r} is already decoding")
    if not inner.free:
        raise ValueError("swap_in_row: the decoder has no free slot")
    row, length, device = state["row"], state["length"], state["device"]
    cache = inner.cache
    if hasattr(cache, "import_slot"):  # paged_kv.py; KVCacheFull leaves the decoder as it was
        slot = inner.free.pop(0)
        try:
            cache.import_slot(slot, state["keys"], state["values"], length, device)
        except BaseException:
            inner.free.insert(0, slot)
            raise
        row.slot = slot
        inner.rows[key] = row
        inner.device = cache.key_buffers[0].device
        return
    keys = {layer: t.to(device) for layer, t in state["keys"].items()}
    values = {layer: t.to(device) for layer, t in state["values"].items()}
    cache.ensure_capacity(length + (row.max_length - row.steps) + 1, types.SimpleNamespace(key_cache=keys))
    slot = inner.free.pop(0)
    for layer in keys:
        cache.key_buffers[layer][slot, :length] = keys[layer]
        cache.value_buffers[layer][slot, :length] = values[layer]
    cache.lengths[slot] = length
    row.slot = slot
    inner.rows[key] = row
    inner.device = cache.key_buffers[0].device


def _shrink_decoder(decoder: Any) -> None:
    """Cut a BatchDecodeCache's KV buffers down to what its rows still need, when that is at most half of them."""
    inner = getattr(decoder, "decoder", None)
    cache = getattr(inner, "cache", None)
    if cache is None or not getattr(cache, "capacity", 0) or not inner.rows or hasattr(cache, "export_slot"):
        return  # (a paged cache gives pages back as rows leave)
    need = max(cache.lengths[row.slot] + (row.max_length - row.steps) + 1 for row in inner.rows.values())
    target = -(-need // 1024) * 1024
    if 2 * target > cache.capacity:
        return
    cache.capacity = target  # first: a layer an out-of-memory error leaves longer below still works
    try:
        for buffers in (cache.key_buffers, cache.value_buffers):
            for layer in list(buffers):
                buffers[layer] = buffers[layer][:, :target].clone()
    except torch.cuda.OutOfMemoryError:
        pass  # an optimization only: the decoder goes on with the buffers it has


class PipelineDriver:
    """Drives row coroutines (row_coroutine) on one worker: one batched text decoder, image batches, a tool pool.

    Rows (and their items) stay with the driver until they finish, so a partial rollout's unfinished rows go on in
    the next run()."""

    def __init__(
        self,
        wrapper: Any,
        *,
        slots: int,
        max_batched_images: int = 8,
        image_max_wait_s: Optional[float] = 30.0,
        tool_threads: int = 4,
        record: bool = True,
        batched_sampling: bool = False,
        image_preempt: str = "drain",
        stop_mode: str = "withdraw",
        kv_page_size: int = 0,
        batched_prefill: bool = False,
        prefill_rows: int = 32,
        prefill_max_wait_s: float = 0.25,
        prefill_max_tokens: int = 65536,
        image_reserve_gib: float = 64.0,
        round_reserve_gib: float = 0.0,
    ) -> None:
        if image_preempt not in ("drain", "pause", "swap", "auto"):
            raise ValueError(f"PipelineDriver: image_preempt {image_preempt!r} is not drain, pause, swap or auto")
        if stop_mode not in ("withdraw", "keep"):
            raise ValueError(f"PipelineDriver: stop_mode {stop_mode!r} is not withdraw or keep")
        self.image_preempt, self.stop_mode = image_preempt, stop_mode
        self.kv_page_size = int(kv_page_size or 0)  # paged_kv.py (0: BatchDecodeCache as before)
        self.batched_prefill = bool(batched_prefill)  # 11-14: the rows' text prefills run together
        self.prefill_rows = max(1, int(prefill_rows))
        self.prefill_max_wait_s = float(prefill_max_wait_s)
        self.prefill_max_tokens = int(prefill_max_tokens)
        self.prefill_share = os.environ.get("UNIRL_PREFILL_SHARE", "0") == "1"
        self.prefill_memo_bytes = int(float(os.environ.get("UNIRL_PREFILL_MEMO_GIB", "4") or 0) * 2 ** 30)
        self._memo: "collections.OrderedDict[Any, Any]" = collections.OrderedDict()
        self._memo_used = 0
        self.keep_tools = os.environ.get("UNIRL_STOP_KEEP_TOOLS", "0") == "1"
        self.kv_full_cache_floor = min(1.0, max(0.0, float(os.environ.get("UNIRL_KV_FULL_CACHE_FLOOR", "0") or 0)))
        self._carried: Dict[concurrent.futures.Future, Any] = {}
        # image_preempt "auto" (11-14): an image batch pauses the decoding rows (their KV stays on the GPU) when this
        # much GPU memory is free or cached, and swaps them to host memory otherwise, or when the paused batch runs
        # out of memory
        self.image_reserve_gib = float(image_reserve_gib)
        self.round_reserve_gib = float(round_reserve_gib or 0.0)
        self._room_gib = float("inf")
        self.wrapper = wrapper  # its text_decoder and _serve_images serve every task (as concurrent_tasks does)
        self.slots = int(slots)
        self.max_batched_images = int(max_batched_images or 0)
        self.image_max_wait_s = None if image_max_wait_s is None else float(image_max_wait_s)
        self.record = bool(record)
        self.batched_sampling = bool(batched_sampling)  # batched_sampling.py: plain rows sampled together
        self.pool = (concurrent.futures.ThreadPoolExecutor(int(tool_threads), thread_name_prefix="rollout-tool")
                     if tool_threads else None)
        self.live: Dict[Any, Any] = {}  # key -> row coroutine
        self.items: Dict[Any, Any] = {}  # key -> item (attempt deadlines)
        self.round_queue: collections.deque = collections.deque()  # keys waiting at RoundSlot
        # stop_mode "keep": rows stopped inside a round, key -> {"request", "swapped", "deadline_left"}
        self._held: Dict[Any, Dict[str, Any]] = {}
        self.stats = collections.Counter()
        self.times = collections.Counter()  # seconds: decode, image, tool_wait (nothing else to do), run
        self._reset_run_state()

    def _reset_run_state(self) -> None:
        self._waiting: Dict[Any, Any] = {}  # key -> TextRequest / ImageRequest not being served
        self._prefill: Dict[Any, Any] = {}  # key -> PrefillTextRequest (batched_prefill) not run yet
        self._image_since: Dict[Any, float] = {}
        self._in_round: set = set()
        self._tools: Dict[concurrent.futures.Future, Any] = {}
        self._decoding: set = set()
        self._decoder = None
        self._text_requests: Dict[Any, Any] = {}  # key -> the TextRequest it decodes
        self._swap_in: Dict[Any, Tuple[Any, Dict[str, Any]]] = {}  # key -> (TextRequest, swap_out_row state)
        # paged KV full: new texts and swap-ins wait until rows have left the decoder (_kv_frees moved on)
        self.hold_images = False  # PartialRollout.stop_wait_images: this step starts no more image batches
        self._kv_frees = 0
        self._kv_blocked: Optional[int] = None
        self._kv_empty_tries = 0
        self._oom_rounds: collections.Counter = collections.Counter()

    # -- rows ---------------------------------------------------------------------------------------------------------

    def add(self, key: Any, item: Any, coroutine: Any) -> None:
        if key in self.live:
            raise ValueError(f"PipelineDriver: row {key!r} is already live")
        self.live[key] = coroutine
        self.items[key] = item
        self._resume(key)

    @property
    def paused(self) -> List[Any]:
        """Keys of the unfinished rows (between rounds) after a stopped run()."""
        return list(self.live)

    def drop(self, key: Any) -> None:
        """Forget an unfinished row (between rounds)."""
        coroutine = self.live.pop(key)
        self.items.pop(key, None)
        self._held.pop(key, None)
        for future in [f for f, owner in self._carried.items() if owner == key]:
            future.cancel()
            del self._carried[future]
        try:
            self.round_queue.remove(key)
        except ValueError:
            pass
        coroutine.close()

    def _resume(self, key: Any, value: Any = None, error: Optional[BaseException] = None) -> None:
        """Send `value` (or throw `error`) into row `key` and file the request it yields next."""
        started = time.perf_counter()
        try:
            self._resume_row(key, value, error)
        finally:
            self.times["resume"] += time.perf_counter() - started  # prefills, parsing, inline tools

    def _resume_row(self, key: Any, value: Any = None, error: Optional[BaseException] = None) -> None:
        while True:
            coroutine = self.live[key]
            try:
                request = coroutine.send(value) if error is None else coroutine.throw(error)
            except StopIteration:
                del self.live[key]
                self.items.pop(key, None)
                self._in_round.discard(key)
                return
            value, error = None, None
            if request is ROUND_SLOT:
                self.round_queue.append(key)
                return
            if request is ROUND_END:
                self._in_round.discard(key)
                continue
            if isinstance(request, ToolCall):
                if request.threaded and self.pool is not None:
                    self._tools[self.pool.submit(request.fn)] = key
                    self.stats["tool_calls_threaded"] += 1
                    return
                self.stats["tool_calls_inline"] += 1
                started = time.perf_counter()
                value = request.fn()
                self.times["tool_inline"] += time.perf_counter() - started
                continue
            if self._is_prefill(request):
                self._prefill[key] = request
                return
            self._waiting[key] = request
            if not self._is_text(request):
                self._image_since[key] = time.monotonic()
            return

    @staticmethod
    def _is_prefill(request: Any) -> bool:
        from tool_server.tf_eval.models.thinkmorph_bagel import PrefillImageRequest, PrefillTextRequest

        return isinstance(request, (PrefillTextRequest, PrefillImageRequest))

    def _prefill_due(self) -> bool:
        if not self._prefill:
            return False
        if len(self._prefill) >= self.prefill_rows or not self._decoding:
            return True
        oldest = min(request.since for request in self._prefill.values())
        return time.monotonic() - oldest >= self.prefill_max_wait_s

    def _prefill_batches(self, pending: List[Tuple[Any, Any]]) -> List[List[Tuple[Any, Any]]]:
        """The waiting prefills as batches: one kind each (texts; images of one size), empty and prefilled contexts
        apart, at most prefill_rows rows and prefill_max_tokens tokens (context + new) each, oldest first."""
        groups: Dict[Any, List[Tuple[Any, Any]]] = {}
        for key, request in pending:
            groups.setdefault((request.group, request.context["kv_lens"][0] == 0), []).append((key, request))
        batches: List[List[Tuple[Any, Any]]] = []
        for members in groups.values():
            batch, tokens = [], 0
            for key, request in members:
                size = request.context["kv_lens"][0] + request.new_tokens
                if batch and (len(batch) >= self.prefill_rows or tokens + size > self.prefill_max_tokens):
                    batches.append(batch)
                    batch, tokens = [], 0
                batch.append((key, request))
                tokens += size
            if batch:
                batches.append(batch)
        return batches

    def _run_prefill_batch(self, batch: List[Tuple[Any, Any]]) -> List[Tuple[Any, Any, Optional[BaseException]]]:
        """(key, updated context, error) of each request: one packed forward, or one forward per row if it fails."""
        requests = [request for _, request in batch]
        kind = "prefill" if requests[0].group == "text" else "prefill_image"
        if len(batch) > 1:
            try:
                type(requests[0]).run_batch(requests)
                self.stats[f"{kind}_batches"] += 1
                self.stats[f"{kind}_rows"] += len(batch)
                return [(key, request.context, None) for key, request in batch]
            except Exception as error:  # noqa: BLE001
                if getattr(error, "fatal", False):
                    raise
                self.stats[f"{kind}_batch_failures"] += 1
                logger.warning("PipelineDriver: batched prefill of %d rows failed (%s: %s); one row at a time",
                               len(batch), type(error).__name__, str(error)[:200])
                self._clear_prefill_memo()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        results = []
        for key, request in batch:
            try:
                results.append((key, request.run(), None))
                self.stats[f"{kind}_single"] += 1
            except Exception as error:  # noqa: BLE001 -- the row's attempt fails as an inline prefill would
                if getattr(error, "fatal", False):
                    raise
                results.append((key, None, self._row_error(key, error)))
        return results

    @staticmethod
    def _memo_key(request: Any) -> Any:
        chain = getattr(request, "memo_key", None)
        return None if chain is None else (id(request.inferencer), chain)

    @staticmethod
    def _adopt_prefill(context: Dict[str, Any], state: Tuple[Any, Any, List[int], List[int], int]) -> None:
        cache = context["past_key_values"]
        for layer, (key_states, value_states) in enumerate(zip(state[0], state[1])):
            cache.key_cache[layer], cache.value_cache[layer] = key_states, value_states
        context["kv_lens"], context["ropes"] = list(state[2]), list(state[3])

    def _remember_prefill(self, memo: Any, context: Dict[str, Any]) -> Tuple[Any, Any, List[int], List[int], int]:
        cache = context["past_key_values"]
        keys = tuple(cache.key_cache[layer] for layer in range(cache.num_layers))
        values = tuple(cache.value_cache[layer] for layer in range(cache.num_layers))
        nbytes = sum(tensor.numel() * tensor.element_size() for tensor in (*keys, *values))
        state = (keys, values, list(context["kv_lens"]), list(context["ropes"]), nbytes)
        if nbytes <= self.prefill_memo_bytes:
            old = self._memo.pop(memo, None)
            if old is not None:
                self._memo_used -= old[4]
            self._memo[memo] = state
            self._memo_used += nbytes
            while self._memo_used > self.prefill_memo_bytes and self._memo:
                _, dropped = self._memo.popitem(last=False)
                self._memo_used -= dropped[4]
        return state

    def _clear_prefill_memo(self) -> None:
        self._memo.clear()
        self._memo_used = 0

    def _share_prefills(self, pending: List[Tuple[Any, Any]]) -> Tuple[List[Tuple[Any, Any]], Dict[Any, List[Tuple[Any, Any]]]]:
        kept: List[Tuple[Any, Any]] = []
        followers: Dict[Any, List[Tuple[Any, Any]]] = {}
        ready: List[Tuple[Any, Any]] = []
        for key, request in pending:
            memo = self._memo_key(request)
            if memo is None:
                kept.append((key, request))
                continue
            state = self._memo.get(memo)
            if state is not None:
                self._memo.move_to_end(memo)
                self._adopt_prefill(request.context, state)
                self.stats["prefill_memo_rows"] += 1
                self.stats["prefill_shared_tokens"] += int(request.new_tokens)
                ready.append((key, request.context))
            elif memo in followers:
                followers[memo].append((key, request))
            else:
                followers[memo] = []
                kept.append((key, request))
        for key, context in ready:
            if key in self.live:
                self._resume(key, context, None)
        return kept, followers

    def _spread_prefills(self, batch: List[Tuple[Any, Any]], results: List[Tuple[Any, Any, Optional[BaseException]]],
                         followers: Dict[Any, List[Tuple[Any, Any]]]) -> List[Tuple[Any, Any, Optional[BaseException]]]:
        requests = dict(batch)
        out: List[Tuple[Any, Any, Optional[BaseException]]] = []
        for key, context, error in results:
            out.append((key, context, error))
            memo = self._memo_key(requests[key])
            if memo is None:
                continue
            waiting = followers.pop(memo, [])
            if error is not None or context is None:
                for other_key, other in waiting:
                    if other_key in self.live:
                        self._prefill[other_key] = other
                continue
            state = self._remember_prefill(memo, context)
            for other_key, other in waiting:
                self._adopt_prefill(other.context, state)
                self.stats["prefill_shared_rows"] += 1
                self.stats["prefill_shared_tokens"] += int(other.new_tokens)
                out.append((other_key, other.context, None))
        return out

    def _flush_prefills(self) -> None:
        """Run every waiting prefill, and the next ones those rows ask for (their contexts are mid-build)."""
        started = time.perf_counter()
        while self._prefill:
            pending = sorted(self._prefill.items(), key=lambda entry: entry[1].since)
            self._prefill = {}
            followers: Dict[Any, List[Tuple[Any, Any]]] = {}
            if self.prefill_share:
                pending, followers = self._share_prefills(pending)
            for batch in self._prefill_batches(pending):
                prefill_started = time.perf_counter()
                results = self._run_prefill_batch(batch)
                self.times["prefill_forward"] += time.perf_counter() - prefill_started
                if self.prefill_share:
                    results = self._spread_prefills(batch, results, followers)
                for key, context, error in results:
                    if key in self.live:
                        self._resume(key, context, error)
        self.times["prefill"] += time.perf_counter() - started

    @staticmethod
    def _is_text(request: Any) -> bool:
        from tool_server.tf_eval.models.thinkmorph_bagel import TextRequest

        return isinstance(request, TextRequest)

    # -- the loop -----------------------------------------------------------------------------------------------------

    def run(self, *, admit: Optional[Callable[[int], List[Tuple[Any, Any, Any]]]] = None,
            should_stop: Optional[Callable[[], bool]] = None) -> bool:
        """Run the live rows until all finish (True) or should_stop() (False: the unfinished rows are paused between
        rounds). admit(n) may hand in up to n new (key, item, coroutine) rows whenever round slots are free."""
        from tool_server.tf_eval.models.thinkmorph_bagel import GenerationTimeoutError

        if self._waiting or self._in_round or self._tools or self._decoding:
            raise RuntimeError("PipelineDriver.run: rows are inside a round outside run()")
        cache = getattr(self.wrapper, "context_cache", None)  # shared by every task's wrapper
        if cache is not None:  # contexts kept under earlier weights
            cache.clear()
        self._clear_prefill_memo()
        self._decoder = None
        draining = False
        rows_before = len(self.live)
        self._restore_held()
        _trim_host("after restoring the held rows")
        # Rows paused by an earlier run, and rows added since, sit at RoundSlot (round_queue).
        autocast = (torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16)
                    if torch.cuda.is_available() else nullcontext())
        completed = True
        run_started = time.perf_counter()
        with autocast:
            try:
                if self._carried:
                    self.stats["tools_resumed"] += len(self._carried)
                    self._tools.update(self._carried)
                    self._carried = {}
                while True:
                    if admit is not None and not draining:
                        free = self.slots - len(self._in_round) - len(self.round_queue)
                        if free > 0 and self._round_room():
                            for key, item, coroutine in admit(free) or []:
                                self.add(key, item, coroutine)
                    if not self.live and not self._tools:
                        break
                    now = time.monotonic()
                    timeout = getattr(self.wrapper, "generation_timeout_seconds", 0)
                    for key in list(self.live):
                        deadline = getattr(self.items.get(key), "attempt_deadline", None)
                        if deadline is None or now < deadline:
                            continue
                        self._drop_request(key)
                        self._resume(key, error=GenerationTimeoutError(
                            f"BAGEL generation exceeded {timeout} seconds"))

                    for future in [f for f in self._tools if f.done()]:
                        key = self._tools.pop(future)
                        try:
                            result = future.result()
                        except Exception as error:  # as an inline call: the error goes to the row
                            self._resume(key, error=error)
                        else:
                            self._resume(key, result)

                    if should_stop is not None and should_stop():
                        completed = False
                        stopping = time.perf_counter()
                        self._stop()
                        self.times["stop"] += time.perf_counter() - stopping
                        break

                    entered = 0
                    while (self.round_queue and len(self._in_round) < self.slots and not draining
                           and self._round_open(entered)):
                        key = self.round_queue.popleft()
                        self._in_round.add(key)
                        self._resume(key)
                        entered += 1

                    if self._prefill_due():
                        self._flush_prefills()
                        continue

                    texts = [k for k, r in self._waiting.items() if self._is_text(r)]
                    images = sorted((k for k, r in self._waiting.items() if not self._is_text(r)),
                                    key=lambda k: self._image_since[k])
                    if self.hold_images:
                        draining = False
                    if images and not draining and not self.hold_images:
                        oldest = now - self._image_since[images[0]]
                        draining = (not self._decoding and not texts) or (
                            self.max_batched_images and len(images) >= self.max_batched_images) or (
                            self.image_max_wait_s is not None and oldest >= self.image_max_wait_s)
                        if draining and self._decoding and self.image_preempt != "drain":
                            draining = False  # pause / swap: the batch runs now, the texts wait mid-decode
                            paused = self.image_preempt == "pause" or (
                                self.image_preempt == "auto" and self._image_room())
                            if not paused:
                                self._swap_out_decoding()
                            self.stats["image_preemptions"] += 1
                            self.stats["image_paused" if paused else "image_swapped"] += 1
                            self._serve_image_batch(images, oom_swap=paused and self.image_preempt == "auto")
                            continue
                        if draining:
                            self.stats["image_drains"] += 1

                    if draining:
                        if self._decoding:
                            self._step()
                            continue
                        if not self._swap_in:
                            self._decoder = None
                        self._serve_image_batch(images)
                        if not any(not self._is_text(r) for r in self._waiting.values()):
                            draining = False
                        continue

                    if texts or self._decoding or self._swap_in:
                        if self._decoder is None:
                            inferencer = self.wrapper.inferencer
                            self._decoder = (inferencer.text_decoder(self.slots, record=True) if self.record
                                             else inferencer.text_decoder(self.slots))
                            if self.batched_sampling and hasattr(self._decoder, "decoder"):
                                from .batched_sampling import use_batched_sampling

                                use_batched_sampling(self._decoder)
                            if self.kv_page_size and hasattr(self._decoder, "decoder"):
                                from .paged_kv import use_paged_kv

                                use_paged_kv(self._decoder, self.kv_page_size)
                        started = time.perf_counter()
                        full = self._join_decoder(texts)
                        self.times["join"] += time.perf_counter() - started  # swap-ins and KV copies into the decoder
                        if self._decoding:
                            self._step()
                        elif full:
                            self._kv_unblock_empty()
                        continue

                    if self._decoder is not None and not self._swap_in:
                        self._decoder = None  # nothing decoding: give its KV slots back
                        self._kv_blocked = None
                    if self._tools:
                        waited = time.perf_counter()
                        concurrent.futures.wait(list(self._tools), timeout=0.05,
                                                return_when=concurrent.futures.FIRST_COMPLETED)
                        self.times["tool_wait"] += time.perf_counter() - waited
                        continue
                    if self.round_queue and len(self._in_round) < self.slots and self._round_open(0):
                        continue
                    if self.hold_images and images:  # only images left, and they wait for the next step
                        time.sleep(0.05)
                        continue
                    if self.live:
                        raise RuntimeError(f"PipelineDriver: rows {sorted(map(str, self.live))[:8]} wait on nothing")
            except BaseException:
                for future in self._tools:
                    future.cancel()
                for key in list(self.live):
                    self.drop(key)
                raise
            finally:
                self._reset_run_state()
                self.times["run"] += time.perf_counter() - run_started
                self._clear_prefill_memo()
                _trim_host("after the run")
                if cache is not None:  # the weights change before the next run, and training needs the memory
                    cache.clear()
                    self.stats.update(cache.pop_stats())
        self.stats["runs"] += 1
        logger.info("PipelineDriver: run %s with %d rows at the start, %d paused; %s",
                    "completed" if completed else "stopped", rows_before, len(self.live), dict(self.stats))
        return completed

    def _kv_waiting(self) -> bool:
        """Paged KV was full and no row has left the decoder since: new texts and swap-ins wait."""
        return self._kv_blocked is not None and self._kv_blocked == self._kv_frees and bool(self._decoding)

    def _join_decoder(self, texts: List[Any]) -> bool:
        """Swapped-out rows back in, then the waiting texts, while the (paged) KV has room. True when it was full."""
        from .paged_kv import KVCacheFull

        if self._kv_waiting():
            self.stats["kv_full_waits"] += 1
            return True
        self._kv_blocked = None
        for key, (request, state) in list(self._swap_in.items()):
            try:
                swap_in_row(self._decoder, key, state)
            except KVCacheFull:
                self._kv_full()
                return True
            self._kv_empty_tries = 0
            del self._swap_in[key]
            self._text_requests[key] = request
            self._decoding.add(key)
        inner = getattr(self._decoder, "decoder", None)
        for key in texts:
            request = self._waiting.pop(key)
            free = list(inner.free) if inner is not None else None
            try:
                self._decoder.add(key, request.context, rng=request.stream, **request.kwargs)
            except KVCacheFull:
                inner.free[:] = free  # BatchTextDecoder.add took a slot before the cache said no
                self._waiting[key] = request
                self._kv_full()
                return True
            except Exception as error:
                self._resume(key, error=self._row_error(key, error))
                continue
            self._kv_empty_tries = 0
            self._text_requests[key] = request
            self._decoding.add(key)
        return False

    def _kv_full(self) -> None:
        self.stats["kv_full"] += 1
        if self._free_kept_contexts():  # the pool may grow now: the next pass tries again
            return
        self._kv_blocked = self._kv_frees
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _free_kept_contexts(self, hard: bool = False) -> bool:
        """Paged KV full: drop the contexts the context cache keeps between rounds (ContextCache.oom; their rounds
        rebuild them) before rows wait or are swapped out. True if that freed anything."""
        cache = getattr(self.wrapper, "context_cache", None)
        held = bool(self._memo)
        self._clear_prefill_memo()
        if cache is None or not cache.oom(0.0 if hard else self.kv_full_cache_floor):
            if held and torch.cuda.is_available():
                torch.cuda.empty_cache()
            return held
        self.stats["kv_full_dropped_contexts"] += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def _kv_unblock_empty(self) -> None:
        """Paged KV full with nothing decoding: no row will leave to make room. Drop the decoder (its pool) and
        try again once with a fresh one; if that cannot take even one row either, the rows waiting get the error."""
        from .paged_kv import KVCacheFull

        self._decoder = None
        self._kv_blocked = None
        self.stats["kv_full_empty"] += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._kv_empty_tries += 1
        if self._kv_empty_tries < 2:  # once more with a fresh decoder, then the waiting rows get the error
            return
        self._kv_empty_tries = 0
        error = KVCacheFull("paged KV: no room for a single row")
        for key, (request, state) in list(self._swap_in.items()):
            del self._swap_in[key]
            self._resume(key, error=error)
        for key in [k for k, r in self._waiting.items() if self._is_text(r)]:
            self._waiting.pop(key)
            self._resume(key, error=error)

    def _make_room(self) -> bool:
        """Pages for the next token of every decoding row: the context cache's kept contexts dropped first, then the
        most recently joined rows swapped out (to _swap_in) until they fit. False when even one row does not fit."""
        from .paged_kv import KVCacheFull

        inner = getattr(self._decoder, "decoder", None)
        cache = getattr(inner, "cache", None)
        if not hasattr(cache, "prepare"):
            return True
        while True:
            try:
                cache.prepare([row.slot for row in inner.rows.values()])
                return True
            except KVCacheFull:
                if self._free_kept_contexts():
                    continue
                if len(inner.rows) <= 1:
                    return False
                key = list(inner.rows)[-1]
                self._swap_in[key] = (self._text_requests.pop(key), swap_out_row(self._decoder, key))
                self._decoding.discard(key)
                self.stats["kv_preemptions"] += 1
                self._kv_blocked = self._kv_frees
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def _image_room(self) -> bool:
        """Whether image_reserve_gib of GPU memory is free or cached (image_preempt "auto")."""
        if not torch.cuda.is_available():
            return True
        free, _ = torch.cuda.mem_get_info()
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        return free + cached >= self.image_reserve_gib * 2**30

    def _round_room(self) -> bool:
        self._room_gib = float("inf")
        if not self.round_reserve_gib or not torch.cuda.is_available():
            return True
        free, _ = torch.cuda.mem_get_info()
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        self._room_gib = (free + cached) / 2**30
        if self._room_gib >= self.round_reserve_gib or not self._in_round:
            return True
        self.stats["round_room_waits"] += 1
        return False

    def _round_open(self, entered: int) -> bool:
        if not self.round_reserve_gib:
            return True
        if entered == 0 and not self._round_room():
            return False
        if self._room_gib >= 2 * self.round_reserve_gib:
            return True
        return entered < self.prefill_rows and len(self._prefill) < self.prefill_rows

    def _row_error(self, key: Any, error: Optional[BaseException]) -> Optional[BaseException]:
        if error is None or not self.round_reserve_gib:
            return error
        if not (isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error)):
            return error
        error.__traceback__ = None
        self._free_kept_contexts(hard=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._oom_rounds[key] += 1
        if self._oom_rounds[key] > 3:
            return error
        self.stats["rounds_oom_withdrawn"] += 1
        return RoundAborted()

    def _swap_for_images(self) -> bool:
        """An image batch next to paused rows ran out of memory: swap the rows out (True if any were)."""
        if not self._decoding:
            return False
        self._swap_out_decoding()
        self.stats["image_oom_swaps"] += 1
        return True

    def _serve_image_batch(self, images: List[Any], oom_swap: bool = False) -> None:
        """Run the oldest waiting images (up to max_batched_images) as one batch and resume their rows."""
        batch = images[:self.max_batched_images] if self.max_batched_images else images
        if not batch:
            return
        self._note_memory()
        requests = [self._waiting.pop(key) for key in batch]
        for key in batch:
            self._image_since.pop(key, None)
        self.stats["image_batches"] += 1
        self.stats["images"] += len(batch)
        started = time.perf_counter()
        before = 0
        if torch.cuda.is_available():
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        self.wrapper.image_oom_hook = self._swap_for_images if oom_swap else None
        try:
            served = self._serve_images(batch, requests)
        finally:
            self.wrapper.image_oom_hook = None
        if torch.cuda.is_available():  # what an image batch adds at its peak, for image_reserve_gib
            extra = (torch.cuda.max_memory_allocated() - before) >> 20
            self.stats["image_peak_extra_mb"] = max(self.stats["image_peak_extra_mb"], extra)
        self.times["image"] += time.perf_counter() - started
        for key, (image, error) in zip(batch, served):
            self._resume(key, image, self._row_error(key, error))

    def _swap_out_decoding(self) -> None:
        """Move every decoding row to host memory and free the decoder (image_preempt "swap")."""
        started = time.perf_counter()
        for key in sorted(self._decoding, key=str):
            self._swap_in[key] = (self._text_requests.pop(key), swap_out_row(self._decoder, key))
        self.stats["rows_swapped"] += len(self._decoding)
        self._decoding.clear()
        self._decoder = None
        self._kv_blocked = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.times["swap_out"] += time.perf_counter() - started

    def _note_memory(self) -> None:
        """Peak allocated GPU memory seen before an image batch, and what the rows' prefilled contexts hold of it."""
        if not (self.kv_page_size and torch.cuda.is_available()):
            return
        allocated = torch.cuda.memory_allocated() >> 20
        if allocated <= self.stats["mem_alloc_mb"]:
            return
        self.stats["mem_alloc_mb"] = allocated
        # From the requests, not _held_contexts: on Python 3.12 reading frame.f_locals keeps a snapshot on the frame, so a
        # row's old contexts would stay on the GPU after the row has moved on (11-05: 57-78 GB left at the replay).
        requests = [*self._waiting.values(), *self._text_requests.values(), *(r for r, _ in self._swap_in.values()),
                    *self._prefill.values()]
        seen, total, rows = set(), 0, 0
        for request in requests:
            contexts = [context for context in (getattr(request, name, None) for name in
                                                ("context", "cfg_text_context", "cfg_img_context"))
                        if context is not None and _is_context(context)]
            rows += bool(contexts)
            for context in contexts:
                cache = context.get("past_key_values") if isinstance(context, dict) else context
                for name in ("key_cache", "value_cache"):
                    layers = getattr(cache, name, None)
                    tensors = layers.values() if isinstance(layers, dict) else (layers or [])
                    for tensor in tensors:
                        if torch.is_tensor(tensor) and tensor.is_cuda and id(tensor) not in seen:
                            seen.add(id(tensor))
                            total += tensor.numel() * tensor.element_size()
        self.stats["mem_ctx_mb"] = total >> 20
        self.stats["mem_ctx_rows"] = rows

    def _hold_round(self) -> int:
        """stop_mode "keep": every row inside a round leaves it as it is, its KV and contexts in host memory."""
        now = time.monotonic()
        memo: Dict[int, Any] = {}
        held = 0
        limit_gib = float(os.environ.get("UNIRL_HOLD_LIMIT_GIB", "0") or 0)
        limit_rows = int(os.environ.get("UNIRL_HOLD_LIMIT_ROWS", "0") or 0)
        full = False
        for key in sorted(self._in_round, key=str):
            if key not in self.live:
                continue
            full = full or bool((limit_gib and _host_used_gib() > limit_gib) or (limit_rows and held >= limit_rows))
            if full:
                self._drop_request(key)
                self.stats["rounds_withdrawn"] += 1
                self._resume(key, error=RoundAborted())
                continue
            swapped = None
            if key in self._decoding:
                request, swapped = self._text_requests.pop(key), swap_out_row(self._decoder, key)
                self._decoding.discard(key)
            elif key in self._swap_in:
                request, swapped = self._swap_in.pop(key)
            elif key in self._waiting:
                request = self._waiting.pop(key)
                self._image_since.pop(key, None)
            else:
                raise RuntimeError(f"PipelineDriver: row {key!r} is inside a round but waits on nothing")
            contexts = _held_contexts(request, self.live[key])
            device = _contexts_device(contexts)
            for context in contexts:
                _move_tensors(context, "cpu", memo)
            item = self.items.get(key)
            deadline = getattr(item, "attempt_deadline", None)
            self._held[key] = {"request": request, "swapped": swapped, "device": device, "contexts": contexts,
                               "deadline_left": None if deadline is None else max(0.0, deadline - now)}
            held += 1
        self._in_round.clear()
        self._decoder = None
        return held

    def _restore_held(self) -> None:
        """Put the rows held by the last stop back inside their rounds (contexts back on their device)."""
        if not self._held:
            return
        now = time.monotonic()
        memo: Dict[int, Any] = {}
        held, self._held = self._held, {}
        for key, entry in held.items():
            request = entry["request"]
            if entry["device"] is not None:
                for context in entry["contexts"]:
                    _move_tensors(context, entry["device"], memo)
            item = self.items.get(key)
            if item is not None and entry["deadline_left"] is not None:
                item.attempt_deadline = now + entry["deadline_left"]
            self._in_round.add(key)
            if entry["swapped"] is not None:
                self._swap_in[key] = (request, entry["swapped"])
            else:
                self._waiting[key] = request
                if not self._is_text(request):
                    self._image_since[key] = now
        self.stats["rounds_resumed"] += len(held)

    def _serve_images(self, keys: List[Any], requests: List[Any]) -> List[Tuple[Any, Optional[BaseException]]]:
        """(image, error) of each ImageRequest, as one gen_image_batch call (ThinkMorphBagel._serve_images)."""
        del keys
        return self.wrapper._serve_images(requests)

    def _drop_request(self, key: Any) -> None:
        self._text_requests.pop(key, None)
        self._swap_in.pop(key, None)
        if key in self._decoding:
            self._decoding.discard(key)
            self._decoder.remove(key)
        self._waiting.pop(key, None)
        self._image_since.pop(key, None)
        self._prefill.pop(key, None)

    def _step(self) -> None:
        """One decoding step of every text in the decoder."""
        started = time.perf_counter()
        try:
            if not self._make_room():
                from .paged_kv import KVCacheFull

                raise KVCacheFull("paged KV: no room for the next token of a single row")
            finished = self._decoder.step()
            self.times["decode"] += time.perf_counter() - started
        except Exception as error:
            if getattr(error, "fatal", False):  # fast_decode's CaptureBroken: no decoding after it
                raise
            logger.exception("Batched text decoding failed for %d rounds", len(self._decoding))
            failed = sorted(self._decoding, key=str)
            self._decoding.clear()
            for key in failed:
                self._text_requests.pop(key, None)
            self._decoder = None  # its KV slots go back before the failed rounds rebuild their contexts
            self._kv_blocked = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for key in failed:
                self._resume(key, error=self._row_error(key, error))
            return
        self.stats["decode_steps"] += 1
        if finished:
            self._kv_frees += 1
        cache = getattr(getattr(self._decoder, "decoder", None), "cache", None)
        if hasattr(cache, "peak_pages"):
            peak = cache.peak_pages * cache.page_size
            if peak > self.stats["kv_peak_tokens"]:
                self.stats["kv_peak_tokens"] = peak
        for key, text, stop in finished:
            self._decoding.discard(key)
            self._text_requests.pop(key, None)
            if self.record:
                self._resume(key, (text, stop, self._decoder.pop_record(key)))
            else:
                self._resume(key, (text, stop))
        if finished and self._decoding:
            _shrink_decoder(self._decoder)

    def _stop(self) -> None:
        """Withdraw every running round and finish the tool calls in flight: all rows end paused at RoundSlot."""
        if self.keep_tools:
            self._carried = {future: key for future, key in self._tools.items() if key in self.live}
            self.stats["tools_carried"] += len(self._carried)
            self._tools = {}
        for future in list(self._tools):
            key = self._tools.pop(future)
            try:
                result = future.result()
            except Exception as error:
                self._resume(key, error=error)
            else:
                self._resume(key, result)
        if self._prefill:  # rows building their contexts: finish them, so every row waits on a text or an image
            self._flush_prefills()
        if self.stop_mode == "keep":
            _trim_host("before the hold")
            self.stats["rounds_held"] += self._hold_round()
            logger.info("PipelineDriver: host memory after the hold: %.1f GiB used, process %.1f GiB",
                        _host_used_gib(), _host_rss_gib())
            return
        for key in list(self._in_round):
            if key not in self.live:
                continue
            self._drop_request(key)
            self.stats["rounds_withdrawn"] += 1
            self._resume(key, error=RoundAborted())
        if self._in_round or self._tools:
            raise RuntimeError(f"PipelineDriver: rows still running after the stop: {sorted(map(str, self._in_round))}")

    def close(self) -> None:
        for key in list(self.live):
            self.drop(key)
        if self.pool is not None:
            self.pool.shutdown(wait=True)


__all__ = ["PipelineDriver", "RoundAborted", "ToolCall", "row_coroutine", "_ItemView", "swap_in_row", "swap_out_row"]
