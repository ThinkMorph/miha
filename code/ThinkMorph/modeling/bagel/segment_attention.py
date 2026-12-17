from typing import List, Optional, Sequence, Tuple

import torch


def attention_segments(split_lens: Sequence[int], attn_modes: Sequence[str]) -> List[Tuple[int, int, bool]]:
    segments: List[Tuple[int, int, bool]] = []
    start = 0
    for length, mode in zip(split_lens, attn_modes):
        if mode not in ("causal", "full"):
            raise ValueError(f"segment attention: split mode {mode!r} is not causal or full")
        end = start + int(length)
        if length:
            if mode == "causal" and segments and segments[-1][2] and segments[-1][1] == start:
                segments[-1] = (segments[-1][0], end, True)
            else:
                segments.append((start, end, mode == "causal"))
        start = end
    return segments


class SegmentAttention:
    def __init__(self, sample_lens: Sequence[int], segments: Sequence[Sequence[Tuple[int, int, bool]]],
                 device: torch.device, expand_kv: bool = True,
                 shared: Optional[Sequence[Optional[Tuple[int, int]]]] = None) -> None:
        if len(sample_lens) != len(segments):
            raise ValueError("segment attention: one segment list per sample")
        self.total = int(sum(sample_lens))
        self.expand_kv = bool(expand_kv)
        self.groups = []
        order = []
        offset = 0
        plans = {True: ([], [], [0], [0]), False: ([], [], [0], [0])}
        starts = [0]
        for length in sample_lens:
            starts.append(starts[-1] + int(length))
        if shared is not None:
            if len(shared) != len(segments):
                raise ValueError("segment attention: one shared-prefix link per sample")
            for link in shared:
                if link is not None and (shared[link[0]] is not None or not 0 < link[1] <= int(sample_lens[link[0]])):
                    raise ValueError("segment attention: a shared prefix must lie in a sample that packs its own")
        for index, (length, sample) in enumerate(zip(sample_lens, segments)):
            link = None if shared is None else shared[index]
            position = 0
            for start, end, causal in sample:
                if start != position or end <= start:
                    raise ValueError("segment attention: a sample's segments must tile it in order")
                position = end
                queries, keys, cu_q, cu_k = plans[bool(causal)]
                queries.append(torch.arange(offset + start, offset + end))
                borrowed = 0
                if link is not None:
                    borrowed = int(link[1])
                    keys.append(torch.arange(starts[link[0]], starts[link[0]] + borrowed))
                keys.append(torch.arange(offset, offset + end))
                cu_q.append(cu_q[-1] + end - start)
                cu_k.append(cu_k[-1] + borrowed + end)
            if position != int(length):
                raise ValueError("segment attention: a sample's segments must cover it")
            offset += int(length)
        for causal in (True, False):
            queries, keys, cu_q, cu_k = plans[causal]
            if not queries:
                continue
            q_index = torch.cat(queries)
            order.append(q_index)
            self.groups.append({
                "causal": causal,
                "q_index": q_index.to(device),
                "k_index": torch.cat(keys).to(device),
                "cu_q": torch.tensor(cu_q, dtype=torch.int32, device=device),
                "cu_k": torch.tensor(cu_k, dtype=torch.int32, device=device),
                "max_q": max(b - a for a, b in zip(cu_q[:-1], cu_q[1:])),
                "max_k": max(b - a for a, b in zip(cu_k[:-1], cu_k[1:])),
            })
        self.restore = torch.argsort(torch.cat(order)).to(device)

    def attend(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, varlen_attention) -> torch.Tensor:
        if query.shape[0] != self.total:
            raise ValueError(f"segment attention: planned for {self.total} tokens, got {query.shape[0]}")
        groups = query.shape[1] // key.shape[1]
        outputs = []
        for group in self.groups:
            keys = key.index_select(0, group["k_index"])
            values = value.index_select(0, group["k_index"])
            if self.expand_kv and groups > 1:
                keys = keys[:, :, None, :].expand(-1, -1, groups, -1).reshape(keys.shape[0], -1, keys.shape[-1])
                values = values[:, :, None, :].expand(-1, -1, groups, -1).reshape(values.shape[0], -1, values.shape[-1])
            outputs.append(varlen_attention(
                query.index_select(0, group["q_index"]).to(torch.bfloat16),
                keys.to(torch.bfloat16),
                values.to(torch.bfloat16),
                cu_seqlens_q=group["cu_q"],
                cu_seqlens_k=group["cu_k"],
                max_seqlen_q=group["max_q"],
                max_seqlen_k=group["max_k"],
                causal=group["causal"],
            ))
        return torch.cat(outputs).index_select(0, self.restore)


class FlexSegmentAttention:
    def __init__(self, sample_lens: Sequence[int], segments: Sequence[Sequence[Tuple[int, int, bool]]],
                 device: torch.device, shared: Optional[Sequence[Optional[Tuple[int, int]]]] = None) -> None:
        if len(sample_lens) != len(segments):
            raise ValueError("flex attention: one segment list per sample")
        if shared is not None and len(shared) != len(segments):
            raise ValueError("flex attention: one shared-prefix link per sample")
        self.total = int(sum(sample_lens))
        first: List[torch.Tensor] = []
        second: List[torch.Tensor] = []
        third: List[torch.Tensor] = []
        lengths: List[int] = []
        owner = -1
        local = 0
        for index, (length, sample) in enumerate(zip(sample_lens, segments)):
            link = None if shared is None else shared[index]
            if link is None:
                owner = index
                local = 0
                lengths.append(0)
            elif link[0] != owner or not 0 < link[1] <= int(sample_lens[owner]):
                raise ValueError("flex attention: a sample that borrows a prefix must follow the sample that packs it")
            position = 0
            limits = []
            for start, end, causal in sample:
                if start != position or end <= start:
                    raise ValueError("flex attention: a sample's segments must tile it in order")
                position = end
                limits.append(torch.arange(start, end) if causal else torch.full((end - start,), end - 1))
            if position != int(length):
                raise ValueError("flex attention: a sample's segments must cover it")
            ends = torch.cat(limits) + (local + 1)
            if link is None:
                first.append(ends)
                second.append(ends)
            else:
                first.append(torch.full_like(ends, int(link[1])))
                second.append(torch.full_like(ends, local))
            third.append(ends)
            local += int(length)
            lengths[-1] += int(length)
        rows = [torch.cat(third)] if shared is None or all(link is None for link in shared) else \
            [torch.cat(first), torch.cat(second), torch.cat(third)]
        self.endpoints = torch.stack(rows)[None].to(torch.int32).contiguous().to(device)
        bounds = [0]
        for length in lengths:
            bounds.append(bounds[-1] + length)
        self.bounds = torch.tensor(bounds, dtype=torch.int32, device=device)
        self.longest = max(lengths)
        self.plans: dict = {}

    def attend(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, varlen_attention=None) -> torch.Tensor:
        from cudnn.flex_attention import create_mask_plan, flex_attn_func

        if query.shape[0] != self.total:
            raise ValueError(f"flex attention: planned for {self.total} tokens, got {query.shape[0]}")
        query = query.to(torch.bfloat16).contiguous()
        key = key.to(torch.bfloat16).contiguous()
        value = value.to(torch.bfloat16).contiguous()
        backward = torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad)
        plan = self.plans.get(backward)
        if plan is None:
            plan = create_mask_plan(self.endpoints, query, key, value, cu_seqlens_q=self.bounds,
                                    cu_seqlens_k=self.bounds, max_seqlen_q=self.longest, max_seqlen_k=self.longest,
                                    build_backward=backward)
            self.plans[backward] = plan
        return flex_attn_func(query, key, value, mask_plan=plan)
