import contextlib
import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "ThinkMorph"))
from data.data_utils import is_segment_spec, prepare_attention_mask_per_sample, segment_spec
from modeling.bagel import qwen2_navit as navit
from modeling.bagel.segment_attention import SegmentAttention


def reference_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=False, **_):
    groups = q.shape[1] // k.shape[1]
    outputs = []
    cu_q, cu_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for a, b, c, d in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:]):
        assert b - a <= max_seqlen_q and d - c <= max_seqlen_k
        qs = q[a:b].transpose(0, 1)
        ks = k[c:d].repeat_interleave(groups, dim=1).transpose(0, 1)
        vs = v[c:d].repeat_interleave(groups, dim=1).transpose(0, 1)
        scores = qs @ ks.transpose(1, 2) / math.sqrt(q.shape[-1])
        if causal:
            rows = torch.arange(b - a)[:, None] + (d - c) - (b - a)
            scores = scores.masked_fill(torch.arange(d - c)[None, :] > rows, float("-inf"))
        outputs.append((scores.softmax(-1) @ vs).transpose(0, 1))
    return torch.cat(outputs)


def dense(q, k, v, samples):
    groups = q.shape[1] // k.shape[1]
    outputs, offset = [], 0
    for split_lens, modes in samples:
        length = sum(split_lens)
        mask = prepare_attention_mask_per_sample(split_lens, modes).to(q.dtype)
        qs = q[offset:offset + length].transpose(0, 1)
        ks = k[offset:offset + length].repeat_interleave(groups, dim=1).transpose(0, 1)
        vs = v[offset:offset + length].repeat_interleave(groups, dim=1).transpose(0, 1)
        scores = qs @ ks.transpose(1, 2) / math.sqrt(q.shape[-1]) + mask
        outputs.append((scores.softmax(-1) @ vs).transpose(0, 1))
        offset += length
    return torch.cat(outputs)


def random_samples(rng, count):
    samples = []
    for _ in range(count):
        splits = rng.randint(1, 9)
        modes = [rng.choice(["causal", "causal", "full", "noise"]) for _ in range(splits)]
        samples.append(([rng.randint(1, 23) for _ in range(splits)], modes))
    return samples


def kernel_check():
    rng = random.Random(0)
    worst = 0.0
    fixed = [([5, 9, 7, 4, 9, 6, 3], ["causal", "full", "noise", "causal", "causal", "noise", "full"]),
             ([11], ["causal"]), ([6], ["noise"]), ([4, 4], ["noise", "noise"])]
    for trial in range(40):
        samples = fixed if trial == 0 else random_samples(rng, rng.randint(1, 5))
        lens = [sum(s[0]) for s in samples]
        total, heads, kv_heads, dim = sum(lens), 6, 2, 8
        generator = torch.Generator().manual_seed(trial)
        q = torch.randn(total, heads, dim, generator=generator, dtype=torch.float64, requires_grad=True)
        k = torch.randn(total, kv_heads, dim, generator=generator, dtype=torch.float64, requires_grad=True)
        v = torch.randn(total, kv_heads, dim, generator=generator, dtype=torch.float64, requires_grad=True)
        weights = torch.randn(total, heads, dim, generator=generator, dtype=torch.float64)
        specs = [segment_spec(*sample) for sample in samples]
        assert all(is_segment_spec(spec) for spec in specs)
        assert not is_segment_spec(prepare_attention_mask_per_sample(*samples[0]))
        plan = SegmentAttention(lens, specs, torch.device("cpu"), dtype=torch.float64)
        got = plan.attend(q, k, v, reference_varlen)
        want = dense(q, k, v, samples)
        got_grads = torch.autograd.grad((got * weights).sum(), (q, k, v))
        want_grads = torch.autograd.grad((want * weights).sum(), (q, k, v))
        worst = max(worst, (got - want).abs().max().item(),
                    *[(a - b).abs().max().item() for a, b in zip(got_grads, want_grads)])
    print(f"kernel: max abs difference of outputs and gradients over 40 layouts = {worst:.2e}")
    assert worst < 1e-10


def module_check():
    torch.manual_seed(0)
    config = navit.Qwen2Config(hidden_size=48, num_attention_heads=6, num_key_value_heads=2, intermediate_size=64,
                               num_hidden_layers=1, vocab_size=32)
    config.qk_norm = True
    config.freeze_und = False
    attention = navit.PackedAttentionMoT(config, layer_idx=0).to(torch.bfloat16).train()
    samples = [([5, 9, 7, 4, 9, 6, 3], ["causal", "full", "noise", "causal", "causal", "noise", "full"]),
               ([11, 8], ["causal", "noise"])]
    lens = [sum(s[0]) for s in samples]
    total = sum(lens)
    sequence = torch.randn(total, 48).to(torch.bfloat16)
    und = torch.tensor([i for i in range(total) if i % 3], dtype=torch.long)
    gen = torch.tensor([i for i in range(total) if not i % 3], dtype=torch.long)
    angles = torch.randn(total, 8)
    position = (angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16))
    masks = [prepare_attention_mask_per_sample(*sample) for sample in samples]
    plan = SegmentAttention(lens, [segment_spec(*sample) for sample in samples], torch.device("cpu"))
    navit.flash_attn_varlen_func = reference_varlen
    navit.sdpa_kernel = lambda backends: contextlib.nullcontext()
    results = {}
    for name, mask in (("dense", masks), ("segments", plan)):
        attention.zero_grad()
        output = attention.forward_train(sequence, lens, mask, position, und, gen)
        output.float().pow(2).sum().backward()
        results[name] = (output.detach().float(),
                         torch.cat([p.grad.float().flatten() for p in attention.parameters() if p.grad is not None]))
    cos = [torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
           for a, b in zip(results["dense"], results["segments"])]
    print(f"module (bf16 kernels): output cosine {cos[0]:.6f}, parameter-gradient cosine {cos[1]:.6f}")
    assert min(cos) > 0.999


kernel_check()
module_check()
print("OK")
