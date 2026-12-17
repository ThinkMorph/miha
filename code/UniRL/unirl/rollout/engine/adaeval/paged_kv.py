"""Paged KV for BAGEL's BatchTextDecoder (11-04, opt-in: rollout.kv_page_size).

BatchDecodeCache gives every slot a [capacity] stripe of a [slots, capacity, heads, dim] buffer per layer, capacity
being the longest context plus its max_new_tokens. A worker decodes up to 32 rows, so one long trajectory sizes the
KV of all 32: the 11-04 run hit capacity 21,504 (32 x 21,504 positions x 57 KB = 39 GB) and ran out of memory in its
first rollout, as the 11-02 run did at rollout 29. Inference engines store KV in fixed-size pages owned per sequence
(vLLM PagedAttention, SGLang); this does the same: a pool of [pages, page_size, heads, dim] per layer, a page table
per slot, pages taken as a row grows and given back when it leaves, so memory follows the tokens actually held. The
attention is the same kernel call with a real block table (flash_attn_with_kvcache, or torch's varlen kernel in the
RL environment).

When the pool cannot grow (CUDA out of memory), prepare / load / import_slot raise KVCacheFull with every buffer as it
was, so the caller can make room (pipeline.py swaps rows out, vLLM's preemption) and try again.

Each row's tokens and log-probs are those of the unpaged cache up to the rounding of the attention kernel.
"""

from __future__ import annotations

import weakref
from typing import Any, Dict, Iterable, List, Optional

import torch


class KVCacheFull(RuntimeError):
    """The paged pool could not grow (CUDA out of memory); nothing was changed."""


def _int32(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.dtype == torch.int32 else tensor.to(torch.int32)


def attend_pages(query, key, value, key_pool, value_pool, block_table, page_ids, offsets, used, cu_seqlens_q,
                 cu_seqlens_k, max_length):
    """One paged decoding step on torch's varlen kernel (as varlen_fallback.attend_slots, with pages)."""
    from torch.nn.attention.varlen import varlen_attn

    key_pool[page_ids, offsets] = key
    value_pool[page_ids, offsets] = value
    return varlen_attn(
        query, key_pool, value_pool, cu_seqlens_q, cu_seqlens_k, 1, int(max_length) + 1,
        enable_gqa=query.shape[1] != key.shape[1],
        seqused_k=used,
        block_table=block_table,
    )


def make_class():
    from modeling.bagel import qwen2_navit

    class PagedBatchDecodeCache(qwen2_navit.BatchDecodeCache):
        """BatchDecodeCache with the KV of each slot in pages of a shared pool (see the module docstring)."""

        def __init__(self, num_layers: int, slots: int, page_size: int = 256, grow_pages: int = 32,
                     owner: Any = None):
            super().__init__(num_layers, slots)
            self.page_size = int(page_size)
            self.grow_pages = int(grow_pages)
            # The BatchTextDecoder: its rows name the slots in use. Held weakly, as it holds this cache: a dropped
            # decoder frees its pool at once instead of at the cycle collector's next pass.
            self._owner = None if owner is None else weakref.ref(owner)
            self.num_pages = 0  # pages present in every layer's pool
            self.free_pages: List[int] = []
            self.slot_pages: List[List[int]] = [[] for _ in range(self.slots)]
            self.like = None  # (heads, dim, dtype, device) of the pool
            self.peak_pages = 0
            self.grows = 0

        # -- pages ------------------------------------------------------------------------------------------------

        @property
        def owner(self) -> Any:
            return None if self._owner is None else self._owner()

        def pages_used(self) -> int:
            return self.num_pages - len(self.free_pages)

        def _grow(self, need: int) -> None:
            """At least `need` more pages in every layer; on CUDA out of memory, KVCacheFull and nothing changed
            (a layer grown already keeps its bigger pool, which only means it need not grow next time)."""
            heads, dim, dtype, device = self.like
            target = max(self.num_pages + need, self.num_pages + self.grow_pages, -(-self.num_pages * 5 // 4))
            try:
                for layer in range(self.num_layers):
                    old_k, old_v = self.key_buffers.get(layer), self.value_buffers.get(layer)
                    if old_k is not None and old_k.shape[0] >= target:
                        continue
                    new_k = torch.empty((target, self.page_size, heads, dim), dtype=dtype, device=device)
                    new_v = torch.empty((target, self.page_size, heads, dim), dtype=dtype, device=device)
                    if old_k is not None and self.num_pages:
                        new_k[:self.num_pages] = old_k[:self.num_pages]
                        new_v[:self.num_pages] = old_v[:self.num_pages]
                    self.key_buffers[layer], self.value_buffers[layer] = new_k, new_v
                    del old_k, old_v
            except torch.OutOfMemoryError as error:
                raise KVCacheFull(f"paged KV: no room for {target} pages of {self.page_size} ({error})") from error
            self.free_pages.extend(range(self.num_pages, target))
            self.num_pages = target
            self.capacity = target * self.page_size  # informational (BatchDecodeCache keeps it)
            self.grows += 1

        def _release(self, slot: int) -> None:
            if self.slot_pages[slot]:
                self.free_pages.extend(self.slot_pages[slot])
                self.slot_pages[slot] = []
            self.lengths[slot] = 0

        def _sync_free(self, keep: Iterable[int] = ()) -> None:
            """Give back the pages of slots no row holds (BatchTextDecoder.remove only frees the slot)."""
            owner = self.owner
            if owner is None:
                return
            active = {row.slot for row in owner.rows.values()} | set(keep)
            for slot in range(self.slots):
                if slot not in active and self.slot_pages[slot]:
                    self._release(slot)

        def _alloc(self, slot: int, positions: int) -> None:
            need = -(-int(positions) // self.page_size) - len(self.slot_pages[slot])
            if need <= 0:
                return
            if need > len(self.free_pages):
                self._grow(need - len(self.free_pages))
            for _ in range(need):
                self.slot_pages[slot].append(self.free_pages.pop())
            self.peak_pages = max(self.peak_pages, self.pages_used())

        def _flat_index(self, slot: int, length: int, device) -> torch.Tensor:
            pages = torch.tensor(self.slot_pages[slot], dtype=torch.long, device=device)
            positions = torch.arange(length, device=device)
            return pages[positions // self.page_size] * self.page_size + positions % self.page_size

        def _write(self, slot: int, keys: Dict[int, torch.Tensor], values: Dict[int, torch.Tensor], length: int):
            """KV into a slot's pages; on CUDA out of memory (host-to-device copies), KVCacheFull with the slot
            left empty."""
            heads, dim = self.like[0], self.like[1]
            try:
                index = self._flat_index(slot, length, self.like[3])
                for layer in range(self.num_layers):
                    self.key_buffers[layer].view(-1, heads, dim)[index] = keys[layer].to(self.like[3])
                    self.value_buffers[layer].view(-1, heads, dim)[index] = values[layer].to(self.like[3])
            except torch.OutOfMemoryError as error:
                self._release(slot)
                raise KVCacheFull(f"paged KV: no room to copy {length} positions in ({error})") from error
            self.lengths[slot] = length

        # -- BatchDecodeCache ---------------------------------------------------------------------------------------

        def ensure_capacity(self, positions: int, like):  # pragma: no cover - the paged cache sizes per slot
            raise RuntimeError("PagedBatchDecodeCache sizes per slot (load / import_slot / prepare)")

        def load(self, slot: int, cache, reserve: int):
            """Copy a prefilled cache into `slot` (pages for it plus the next token; more as it grows)."""
            del reserve
            length = cache.key_cache[0].shape[0]
            for layer in range(self.num_layers):
                if cache.key_cache[layer].shape[0] != length:
                    raise ValueError("BatchDecodeCache needs every layer prefilled to the same length")
            template = cache.key_cache[0]
            if self.like is None:
                self.like = (template.shape[1], template.shape[2], template.dtype, template.device)
            self._release(slot)
            self._sync_free(keep=(slot,))
            self._alloc(slot, length + 1)
            if not self.key_buffers:
                self._grow(0)
            self._write(slot, cache.key_cache, cache.value_cache, length)

        def prepare(self, slots: Iterable[int]) -> None:
            """Pages for the next token of every slot (call before a step: KVCacheFull leaves the rows as they
            were, so the step can be retried after making room)."""
            self._sync_free()
            for slot in slots:
                self._alloc(slot, self.lengths[slot] + 1)

        def select(self, slots):
            self.rows = list(slots)
            self.prepare(self.rows)
            self.max_length = max((self.lengths[slot] for slot in self.rows), default=0)
            self.row_tensors = {}
            widest = max((len(self.slot_pages[slot]) for slot in self.rows), default=1)
            table = [self.slot_pages[slot] + [0] * (widest - len(self.slot_pages[slot])) for slot in self.rows]
            lengths = [self.lengths[slot] for slot in self.rows]
            pages = [self.slot_pages[slot][length // self.page_size] for slot, length in zip(self.rows, lengths)]
            offsets = [length % self.page_size for length in lengths]
            for buffer in self.key_buffers.values():
                device = buffer.device
                if device in self.row_tensors:
                    continue
                used = torch.tensor(lengths, dtype=torch.int32, device=device) + 1
                cu_k = torch.zeros(len(lengths) + 1, dtype=torch.int32, device=device)
                cu_k[1:] = torch.cumsum(used, 0)
                self.row_tensors[device] = {
                    "table": torch.tensor(table, dtype=torch.int32, device=device),
                    "lengths": torch.tensor(lengths, dtype=torch.int32, device=device),
                    "pages": torch.tensor(pages, dtype=torch.long, device=device),
                    "offsets": torch.tensor(offsets, dtype=torch.long, device=device),
                    "used": used,
                    "cu_q": torch.arange(len(lengths) + 1, dtype=torch.int32, device=device),
                    "cu_k": cu_k,
                }

        def attend(self, layer, query, key, value, is_causal, update):
            del update
            if query.shape[0] != len(self.rows) or key.shape[0] != len(self.rows):
                raise ValueError("BatchDecodeCache decodes one token per selected slot per step")
            keys, values = self.key_buffers[layer], self.value_buffers[layer]
            t = self.row_tensors[keys.device]
            if qwen2_navit.flash_attn_with_kvcache is not None:
                output = qwen2_navit.flash_attn_with_kvcache(
                    q=query.unsqueeze(1), k_cache=keys, v_cache=values,
                    k=key.unsqueeze(1), v=value.unsqueeze(1),
                    cache_seqlens=t["lengths"], block_table=t["table"], causal=is_causal,
                )
                return output.squeeze(1)
            return attend_pages(query, key, value, keys, values, t["table"], t["pages"], t["offsets"], t["used"],
                                t["cu_q"], t["cu_k"], self.max_length)

        # -- swapping -------------------------------------------------------------------------------------------------

        def export_slot(self, slot: int, device: Any = "cpu"):
            """(keys, values, length) of a slot, copied to `device` (layer -> [length, heads, dim])."""
            length = self.lengths[slot]
            index = self._flat_index(slot, length, self.like[3])
            heads, dim = self.like[0], self.like[1]
            keys = {layer: self.key_buffers[layer].view(-1, heads, dim)[index].to(device)
                    for layer in range(self.num_layers)}
            values = {layer: self.value_buffers[layer].view(-1, heads, dim)[index].to(device)
                      for layer in range(self.num_layers)}
            return keys, values, length

        def import_slot(self, slot: int, keys, values, length: int, device: Any) -> None:
            """Write a swapped-out slot's KV back to `device` (pages for it plus the next token)."""
            template = keys[0]
            if self.like is None:
                self.like = (template.shape[1], template.shape[2], template.dtype, torch.device(device))
            self._release(slot)
            self._sync_free(keep=(slot,))
            self._alloc(slot, length + 1)
            if not self.key_buffers:
                self._grow(0)
            self._write(slot, keys, values, length)

    return PagedBatchDecodeCache


_CLASS: Optional[type] = None


def paged_cache_class() -> type:
    global _CLASS
    if _CLASS is None:
        _CLASS = make_class()
    return _CLASS


def use_paged_kv(text_decoder: Any, page_size: int = 256) -> Any:
    """Give an InterleaveInferencer TextDecoder's (empty) BatchTextDecoder a paged KV cache (in place)."""
    inner = text_decoder.decoder
    if inner.rows:
        raise ValueError("use_paged_kv: the decoder already holds rows")
    old = inner.cache
    inner.cache = paged_cache_class()(old.num_layers, old.slots, page_size=page_size, owner=inner)
    return text_decoder


def is_paged(cache: Any) -> bool:
    return _CLASS is not None and isinstance(cache, _CLASS)


__all__ = ["KVCacheFull", "attend_pages", "is_paged", "paged_cache_class", "use_paged_kv"]
