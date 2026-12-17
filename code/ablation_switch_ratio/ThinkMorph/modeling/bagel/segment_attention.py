import torch

CAUSAL, FULL, NOISE = 0, 1, 2


class SegmentAttention:
    def __init__(self, sample_lens, specs, device, dtype=torch.bfloat16):
        if len(sample_lens) != len(specs):
            raise ValueError("segment attention: one spec per sample")
        self.dtype = dtype
        plans = {True: ([], [], [0], [0]), False: ([], [], [0], [0])}
        offset = 0
        for length, spec in zip(sample_lens, specs):
            segments = []
            position = 0
            for split_len, code in spec.tolist():
                if code not in (CAUSAL, FULL, NOISE):
                    raise ValueError(f"segment attention: unknown split mode {code}")
                if split_len < 0:
                    raise ValueError("segment attention: negative split length")
                if not split_len:
                    continue
                end = position + split_len
                if code == CAUSAL and segments and segments[-1][2] == CAUSAL:
                    segments[-1] = (segments[-1][0], end, CAUSAL)
                else:
                    segments.append((position, end, code))
                position = end
            if position != int(length):
                raise ValueError(f"segment attention: splits cover {position} of {int(length)} tokens")
            visible = torch.empty(0, dtype=torch.long)
            for start, end, code in segments:
                own = torch.arange(offset + start, offset + end)
                queries, keys, cu_q, cu_k = plans[code == CAUSAL]
                queries.append(own)
                keys.extend((visible, own))
                cu_q.append(cu_q[-1] + end - start)
                cu_k.append(cu_k[-1] + visible.numel() + end - start)
                if code != NOISE:
                    visible = torch.cat([visible, own])
            offset += int(length)
        self.total = offset
        self.groups = []
        order = []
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

    def attend(self, query, key, value, varlen_attention):
        if varlen_attention is None:
            raise RuntimeError("segment attention needs flash_attn or torch.nn.attention.varlen (torch >= 2.13)")
        if query.shape[0] != self.total:
            raise ValueError(f"segment attention: planned for {self.total} tokens, got {query.shape[0]}")
        outputs = []
        for group in self.groups:
            outputs.append(varlen_attention(
                query.index_select(0, group["q_index"]).to(self.dtype),
                key.index_select(0, group["k_index"]).to(self.dtype),
                value.index_select(0, group["k_index"]).to(self.dtype),
                cu_seqlens_q=group["cu_q"],
                cu_seqlens_k=group["cu_k"],
                max_seqlen_q=group["max_q"],
                max_seqlen_k=group["max_k"],
                causal=group["causal"],
            ))
        return torch.cat(outputs).index_select(0, self.restore)
