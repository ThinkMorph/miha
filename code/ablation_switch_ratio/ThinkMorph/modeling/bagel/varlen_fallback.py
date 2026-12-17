"""flash_attn drop-ins on torch.nn.attention.varlen (torch >= 2.13), for environments without flash_attn.

The BAGEL inference paths call flash_attn_varlen_func (context prefill, image generation, one-sequence
decoding) and flash_attn_with_kvcache (BatchDecodeCache). The RL environment (torch 2.13 + CUDA 13) has
no flash_attn wheel, while torch ships a Flash-Attention varlen kernel; these wrappers put the two calls
on it. Training forwards do not use them (they run flex attention or SDPA).
"""

import torch
from torch.nn.attention.varlen import varlen_attn


def _int32(tensor):
    return tensor if tensor.dtype == torch.int32 else tensor.to(torch.int32)


def flash_attn_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
    dropout_p=0.0, softmax_scale=None, causal=False, **kwargs,
):
    """flash_attn.flash_attn_varlen_func: q [Tq, H, D], k/v [Tk, Hkv, D]; causal is bottom-right aligned."""
    if dropout_p:
        raise ValueError("the varlen fallback has no attention dropout")
    if tuple(kwargs.get("window_size", (-1, -1))) != (-1, -1):
        raise ValueError("the varlen fallback supports only full or causal attention")
    return varlen_attn(
        q, k, v, _int32(cu_seqlens_q), _int32(cu_seqlens_k), int(max_seqlen_q), int(max_seqlen_k),
        scale=softmax_scale,
        window_size=(-1, 0) if causal else (-1, -1),
        enable_gqa=q.shape[1] != k.shape[1],
    )


def attend_slots(query, key, value, key_buffers, value_buffers, slot_ids, lengths, max_length):
    """One BatchDecodeCache step without flash_attn_with_kvcache.

    query [B, H, D] and key/value [B, Hkv, D] are each row's new token; key_buffers/value_buffers
    [slots, capacity, Hkv, D] hold every slot's past; slot_ids and lengths (int32 [B]) are each row's slot
    and how many positions it holds, max_length is max(lengths) on the host. As flash_attn_with_kvcache,
    the new key and value go in at each row's length and the row attends over its first length + 1
    positions: every slot is one KV page of size capacity.
    """
    rows = slot_ids.long()
    positions = lengths.long()
    key_buffers[rows, positions] = key
    value_buffers[rows, positions] = value
    batch = query.shape[0]
    used = _int32(lengths + 1)
    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=query.device)
    # The kernel wants cu_seq_k whenever cu_seq_q is set; with a block table it is the packed key count.
    cu_seqlens_k = torch.zeros(batch + 1, dtype=torch.int32, device=query.device)
    cu_seqlens_k[1:] = torch.cumsum(used, 0)
    return varlen_attn(
        query, key_buffers, value_buffers, cu_seqlens_q, cu_seqlens_k, 1, int(max_length) + 1,
        enable_gqa=query.shape[1] != key.shape[1],
        seqused_k=used,
        block_table=_int32(slot_ids).view(batch, 1),
    )
