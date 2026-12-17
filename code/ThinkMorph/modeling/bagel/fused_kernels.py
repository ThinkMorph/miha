"""Triton kernels for fast_draw's "fused" and "graphs" levels that do the eager floating-point operations of the
image-drawing ("gen") forward bit for bit on torch 2.13.

Adapted from ThinkMorph-Pro's unirl/models/bagel/fused_kernels.py, itself adapted from Faster-R3 (AI4AI-for-Anything's
ResearchBoost-Agent), modeling/bagel/fused_ops.py and modeling/bagel/fused_flow.py, licensed under the Apache License,
Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

Each kernel does an eager op chain with the same floating-point operations, in the same order, with the same roundings:
- rms_norm: Qwen2RMSNorm (x.float(); x * x; mean(-1); + eps; rsqrt; x * r; .to(bf16); weight * y), optionally after
  the residual add (bf16 + bf16 -> bf16). The mean is ATen's CUDA reduction (Reduce.cuh, MeanOps: sum, then * factor),
  whose order of additions follows its launch configuration, a function of the row length and the number of rows. The
  kernel follows it (per-lane vector accumulators, their combine, shared-memory halving, the warp's shuffle-down tree)
  where one block row reduces one output row.
- flow_head_norm_rope: the gen path's q or k head norms (fp32, each expert's rows with its own weight) and RoPE (fp32,
  with the row's bf16 cos and sin), stored as bf16 at the row's place or at its row of the merged cache, with its v.
- silu_mul: silu(gate) * up: x / (1 + expf(-x)) with IEEE non-FTZ division, rounded to bf16, then * up.

Changed for torch 2.13: its reduction folds the warp with decreasing shuffle offsets and vectorizes rows of 128 values
too, so a head's 128 values reduce as 32 lanes of 4 with lane m paired with lane m + 16 first; rsqrt is the non-FTZ
rsqrt.approx.f32 that torch.rsqrt compiles to; every kernel compiles without flush-to-zero and, but for silu_mul at
SILU_FP_FUSION, without FMA contraction; head norm weights may be fp32; a non-appended cache takes its rows through
dest; self_check runs every kernel against the eager ops on the GPU at hand. A wrapper returns None (and counts a
fallback) for what it does not cover: no Triton, other dtypes, devices, shapes or reduction configurations.
"""

from __future__ import annotations

import threading

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAVE_TRITON = True
except Exception:  # a CPU-only environment
    _HAVE_TRITON = False

# Kernel calls and uncovered calls in this process (Python runs when a graph records, not when it replays).
stats = dict(rms=0, add_rms=0, silu=0, flow_qk=0, fallback=0)

# FMA contraction in silu_mul: the setting under which it matches ATen's silu on every bfloat16 gate.
SILU_FP_FUSION = False

_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
_CHECK_LOCK = threading.Lock()
_CHECKS = {}


def available():
    return _HAVE_TRITON


def is_silu(act_fn):
    """Whether act_fn(x) is ATen's silu(x), which silu_mul follows: torch.nn.SiLU (not in place) or transformers'
    SiLUActivation (ACT2FN["silu"], nn.functional.silu) with its own forward, no Hub kernel swapped in."""
    cls = type(act_fn)
    if "forward" in getattr(act_fn, "__dict__", {}):  # a forward set on the instance
        return False
    if isinstance(act_fn, torch.nn.SiLU):
        return not act_fn.inplace and cls.forward is torch.nn.SiLU.forward
    return (
        cls.__name__ == "SiLUActivation"
        and cls.__module__ == "transformers.activations"
        and getattr(cls.forward, "__qualname__", "") == "SiLUActivation.forward"
    )


def _last_pow2(n):
    return 1 << (int(n).bit_length() - 1)


def torch_mean_block_width(num_rows, row_len):
    """(vectorized, block width) of torch 2.13's CUDA mean over the last dim of a contiguous, 16-byte aligned fp32
    [num_rows, row_len] tensor (setReduceConfig), or None where a row is split across warps or vectorization leaves a
    tail."""
    if num_rows < 1 or row_len < 1:
        return None
    vectorized = row_len >= 128
    if vectorized and row_len % 4:
        return None
    dim0 = row_len // 4 if vectorized else row_len
    d0 = 512 if dim0 >= 512 else _last_pow2(dim0)
    d1 = 512 if num_rows >= 512 else _last_pow2(num_rows)
    bw = min(d0, 32)
    bh = min(d1, 512 // bw)
    bw = min(d0, 512 // bh)
    if -(-row_len // bw) >= min(bh * 16, 256):
        return None
    return (vectorized, bw) if bw >= 32 else None


def torch_mean_factor(num_rows, row_len):
    # static_cast<float>(num_output_elements) / numel  (float / int64 -> float division)
    return float(np.float32(num_rows) / np.float32(num_rows * row_len))


if _HAVE_TRITON:

    @triton.jit
    def _rsqrt(x):
        # torch.rsqrt's rsqrt.approx.f32, without flush-to-zero
        return tl.inline_asm_elementwise("rsqrt.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True,
                                         pack=1)

    @triton.jit
    def _fold(t, BW: tl.constexpr):
        # block_x_reduce: shared-memory halving down to one warp, then shuffle-down offsets 16 to 1; lane 0's sum
        if BW >= 512:
            t = tl.sum(tl.reshape(t, (2, 256)), axis=0)
        if BW >= 256:
            t = tl.sum(tl.reshape(t, (2, 128)), axis=0)
        if BW >= 128:
            t = tl.sum(tl.reshape(t, (2, 64)), axis=0)
        if BW >= 64:
            t = tl.sum(tl.reshape(t, (2, 32)), axis=0)
        t = tl.sum(tl.reshape(t, (2, 16)), axis=0)
        t = tl.sum(tl.reshape(t, (2, 8)), axis=0)
        t = tl.sum(tl.reshape(t, (2, 4)), axis=0)
        t = tl.sum(tl.reshape(t, (2, 2)), axis=0)
        return tl.sum(tl.reshape(t, (2, 1)), axis=0)

    @triton.jit
    def _elem(x_row, r_row, offs, mask, HAS_RES: tl.constexpr):
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_RES:
            r = tl.load(r_row + offs, mask=mask, other=0.0).to(tl.float32)
            x = (x + r).to(tl.bfloat16).to(tl.float32)
        return x

    @triton.jit
    def _rmsnorm_kernel(x_ptr, r_ptr, w_ptr, y_ptr, ro_ptr, rs_ptr, eps, factor, H: tl.constexpr, BW: tl.constexpr,
                        HAS_RES: tl.constexpr, STORE_RS: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * H
        r_row = r_ptr + row * H
        # vectorized thread reduce (4 per vector): lane l accumulates vectors l, l + BW, ... into 4 accumulators
        V: tl.constexpr = H // 4
        K: tl.constexpr = (V + BW - 1) // BW
        lane = tl.arange(0, BW)
        a0 = tl.zeros([BW], tl.float32)
        a1 = tl.zeros([BW], tl.float32)
        a2 = tl.zeros([BW], tl.float32)
        a3 = tl.zeros([BW], tl.float32)
        for k in tl.static_range(K):
            j = lane + BW * k
            m = j < V
            e = _elem(x_row, r_row, 4 * j + 0, m, HAS_RES)
            a0 = a0 + e * e
            e = _elem(x_row, r_row, 4 * j + 1, m, HAS_RES)
            a1 = a1 + e * e
            e = _elem(x_row, r_row, 4 * j + 2, m, HAS_RES)
            a2 = a2 + e * e
            e = _elem(x_row, r_row, 4 * j + 3, m, HAS_RES)
            a3 = a3 + e * e
        t = ((a0 + a1) + a2) + a3
        rs = _rsqrt(_fold(t, BW) * factor + eps)
        if STORE_RS:
            tl.store(rs_ptr + row + tl.arange(0, 1), rs)
        offs = tl.arange(0, BLOCK)
        msk = offs < H
        x = _elem(x_row, r_row, offs, msk, HAS_RES)
        if HAS_RES:
            tl.store(ro_ptr + row * H + offs, x.to(tl.bfloat16), mask=msk)
        y = (x * rs).to(tl.bfloat16).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=msk, other=0.0).to(tl.float32)
        tl.store(y_ptr + row * H + offs, (w * y).to(tl.bfloat16), mask=msk)

    @triton.jit(do_not_specialize=["T"])
    def _flow_head_norm_rope_kernel(xt_ptr, xg_ptr, wt_ptr, wg_ptr, cos_ptr, sin_ptr, inv_ptr, dest_ptr, out_ptr,
                                    vt_ptr, vg_ptr, vout_ptr, rs_ptr, T, eps, NH: tl.constexpr, NHP: tl.constexpr,
                                    HAS_DEST: tl.constexpr, HAS_V: tl.constexpr, STORE_RS: tl.constexpr):
        # Row i of the original order is row inverse[i] of the text rows, then of the image rows. A head's 128 values
        # reduce as torch 2.13's vectorized mean reduces them: lane m holds values 4m to 4m + 3 (lanes 0-15 the low
        # half, lanes 16-31 the high half), combines their squares in order, and the shuffle-down tree adds lane m + 16
        # to lane m first.
        i = tl.program_id(0).to(tl.int64)
        j = tl.load(inv_ptr + i)
        h1 = tl.arange(0, NHP)
        hh = h1[:, None]
        mm = tl.arange(0, 16)[None, :]
        hm = hh < NH
        lo = hh * 128 + 4 * mm
        if j < T:
            xr = xt_ptr + j * (NH * 128)
            vr = vt_ptr + j * (NH * 128)
            wr = wt_ptr
        else:
            xr = xg_ptr + (j - T) * (NH * 128)
            vr = vg_ptr + (j - T) * (NH * 128)
            wr = wg_ptr
        xl0 = tl.load(xr + lo, mask=hm, other=0.0).to(tl.float32)
        xl1 = tl.load(xr + lo + 1, mask=hm, other=0.0).to(tl.float32)
        xl2 = tl.load(xr + lo + 2, mask=hm, other=0.0).to(tl.float32)
        xl3 = tl.load(xr + lo + 3, mask=hm, other=0.0).to(tl.float32)
        xh0 = tl.load(xr + lo + 64, mask=hm, other=0.0).to(tl.float32)
        xh1 = tl.load(xr + lo + 65, mask=hm, other=0.0).to(tl.float32)
        xh2 = tl.load(xr + lo + 66, mask=hm, other=0.0).to(tl.float32)
        xh3 = tl.load(xr + lo + 67, mask=hm, other=0.0).to(tl.float32)
        sq_lo = ((xl0 * xl0 + xl1 * xl1) + xl2 * xl2) + xl3 * xl3
        sq_hi = ((xh0 * xh0 + xh1 * xh1) + xh2 * xh2) + xh3 * xh3
        t = sq_lo + sq_hi
        t = tl.sum(tl.reshape(t, (NHP, 2, 8)), axis=1)
        t = tl.sum(tl.reshape(t, (NHP, 2, 4)), axis=1)
        t = tl.sum(tl.reshape(t, (NHP, 2, 2)), axis=1)
        t = tl.sum(t, axis=1)
        r1 = _rsqrt(t * 0.0078125 + eps)
        if STORE_RS:
            tl.store(rs_ptr + i * NH + h1, r1, mask=h1 < NH)
        r = r1[:, None]
        wl = wr + 4 * mm
        zl0 = tl.load(wl).to(tl.float32) * (xl0 * r)
        zl1 = tl.load(wl + 1).to(tl.float32) * (xl1 * r)
        zl2 = tl.load(wl + 2).to(tl.float32) * (xl2 * r)
        zl3 = tl.load(wl + 3).to(tl.float32) * (xl3 * r)
        zh0 = tl.load(wl + 64).to(tl.float32) * (xh0 * r)
        zh1 = tl.load(wl + 65).to(tl.float32) * (xh1 * r)
        zh2 = tl.load(wl + 66).to(tl.float32) * (xh2 * r)
        zh3 = tl.load(wl + 67).to(tl.float32) * (xh3 * r)
        # q * cos + rotate_half(q) * sin, rotate_half(q) being (-q[64:], q[:64]). The low half is a * c - b * s,
        # which IEEE rounds as a * c + (-b) * s, signed zeros included; Triton's -b is 0 - b, which turns -0 into +0.
        cp = cos_ptr + i * 128 + 4 * mm
        sp = sin_ptr + i * 128 + 4 * mm
        ol0 = zl0 * tl.load(cp).to(tl.float32) - zh0 * tl.load(sp).to(tl.float32)
        ol1 = zl1 * tl.load(cp + 1).to(tl.float32) - zh1 * tl.load(sp + 1).to(tl.float32)
        ol2 = zl2 * tl.load(cp + 2).to(tl.float32) - zh2 * tl.load(sp + 2).to(tl.float32)
        ol3 = zl3 * tl.load(cp + 3).to(tl.float32) - zh3 * tl.load(sp + 3).to(tl.float32)
        oh0 = zh0 * tl.load(cp + 64).to(tl.float32) + zl0 * tl.load(sp + 64).to(tl.float32)
        oh1 = zh1 * tl.load(cp + 65).to(tl.float32) + zl1 * tl.load(sp + 65).to(tl.float32)
        oh2 = zh2 * tl.load(cp + 66).to(tl.float32) + zl2 * tl.load(sp + 66).to(tl.float32)
        oh3 = zh3 * tl.load(cp + 67).to(tl.float32) + zl3 * tl.load(sp + 67).to(tl.float32)
        if HAS_DEST:
            orow = tl.load(dest_ptr + i)
        else:
            orow = i
        ob = out_ptr + orow * (NH * 128) + lo
        tl.store(ob, ol0.to(tl.bfloat16), mask=hm)
        tl.store(ob + 1, ol1.to(tl.bfloat16), mask=hm)
        tl.store(ob + 2, ol2.to(tl.bfloat16), mask=hm)
        tl.store(ob + 3, ol3.to(tl.bfloat16), mask=hm)
        tl.store(ob + 64, oh0.to(tl.bfloat16), mask=hm)
        tl.store(ob + 65, oh1.to(tl.bfloat16), mask=hm)
        tl.store(ob + 66, oh2.to(tl.bfloat16), mask=hm)
        tl.store(ob + 67, oh3.to(tl.bfloat16), mask=hm)
        if HAS_V:
            vb = vout_ptr + orow * (NH * 128) + lo
            for c in tl.static_range(4):
                tl.store(vb + c, tl.load(vr + lo + c, mask=hm), mask=hm)
                tl.store(vb + 64 + c, tl.load(vr + lo + 64 + c, mask=hm), mask=hm)

    @triton.jit
    def _silu_mul_kernel(g_ptr, u_ptr, o_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        d = 1.0 + libdevice.exp(-g)
        # IEEE non-FTZ division (ATen's float '/'); libdevice's div_rn would take the FTZ path under Triton's reflect
        s = tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=f,f,f", [g, d], dtype=tl.float32, is_pure=True,
                                      pack=1)
        s = s.to(tl.bfloat16).to(tl.float32)
        tl.store(o_ptr + offs, (s * u).to(tl.bfloat16), mask=m)


def _fallback():
    stats["fallback"] += 1
    return None


def _here(*ts):
    """True if every tensor is contiguous on the current CUDA device, where the kernels launch."""
    return _HAVE_TRITON and all(
        t.is_cuda and t.is_contiguous() and t.get_device() == torch.cuda.current_device() for t in ts
    )


def _ok(*ts):
    return _here(*ts) and all(t.dtype == torch.bfloat16 for t in ts)


def rms_norm(x, weight, eps, residual=None, rs=None):
    """Qwen2RMSNorm (weight, eps) of x [rows, hidden] bit for bit, or with residual, of residual + x, returned with
    that sum; fills rs [rows] (fp32) with each row's rsqrt if given. None if not covered."""
    if x.dim() != 2 or not _ok(x, weight) or weight.dim() != 1 or weight.numel() != x.shape[1]:
        return _fallback()
    if residual is not None and (not _ok(residual) or residual.shape != x.shape):
        return _fallback()
    if rs is not None and (not _here(rs) or rs.dtype != torch.float32 or tuple(rs.shape) != (x.shape[0],)):
        return _fallback()
    n, h = x.shape
    cfg = torch_mean_block_width(n, h)
    if cfg is None or not cfg[0]:
        return _fallback()
    y = torch.empty_like(x)
    ro = torch.empty_like(x) if residual is not None else y
    _rmsnorm_kernel[(n,)](
        x, residual if residual is not None else x, weight, y, ro, rs if rs is not None else y, float(eps),
        torch_mean_factor(n, h), H=h, BW=cfg[1], HAS_RES=residual is not None, STORE_RS=rs is not None,
        BLOCK=triton.next_power_of_2(h), num_warps=4, **_OPTIONS,
    )
    if residual is not None:
        stats["add_rms"] += 1
        return y, ro
    stats["rms"] += 1
    return y


def silu_mul(gate, up, fp_fusion=None):
    """silu(gate) * up as eager bf16 rounds it (FMA contraction at fp_fusion, by default SILU_FP_FUSION). None if not
    covered."""
    if not _ok(gate, up) or gate.shape != up.shape or gate.numel() == 0:
        return _fallback()
    out = torch.empty_like(gate)
    n = gate.numel()
    block = 2048
    _silu_mul_kernel[(triton.cdiv(n, block),)](
        gate, up, out, n, BLOCK=block, num_warps=8,
        enable_fp_fusion=SILU_FP_FUSION if fp_fusion is None else bool(fp_fusion), enable_reflect_ftz=False,
    )
    stats["silu"] += 1
    return out


def flow_head_norm_rope(xt, xg, wt, wg, cos, sin, inverse, eps, out, dest=None, vt=None, vg=None, vout=None, rs=None):
    """The gen path's q or k: the text rows' projections xt [T, heads * 128] normed per head with wt, the image rows'
    xg [G, heads * 128] with wg (eps), then RoPE with cos and sin [T + G, 128]; row i of the original order is row
    inverse[i] of xt, then xg. Writes row i to out[i] (out [T + G, heads, 128]), or with dest to out[dest[i]] and its v
    (vt, vg) to vout[dest[i]]; fills rs [T + G, heads] (fp32) with the rsqrts if given. Returns out, or None if not
    covered."""
    if not _ok(xt, xg, cos, sin, out) or xt.dim() != 2 or xg.dim() != 2 or out.dim() != 3 or out.shape[2] != 128:
        return _fallback()
    heads, t, g = int(out.shape[1]), int(xt.shape[0]), int(xg.shape[0])
    n = t + g
    if heads < 1 or t < 1 or g < 1 or xt.shape[1] != heads * 128 or xg.shape[1] != heads * 128:
        return _fallback()
    if tuple(cos.shape) != (n, 128) or tuple(sin.shape) != (n, 128):
        return _fallback()
    if (not _here(wt, wg) or wt.dtype != wg.dtype or wt.dtype not in (torch.bfloat16, torch.float32)
            or wt.numel() != 128 or wg.numel() != 128):
        return _fallback()
    for index in (inverse,) if dest is None else (inverse, dest):
        if not _here(index) or index.dtype != torch.long or tuple(index.shape) != (n,):
            return _fallback()
    if dest is None and out.shape[0] != n:
        return _fallback()
    v = (vt, vg, vout)
    if any(tensor is None for tensor in v) != all(tensor is None for tensor in v):
        return _fallback()
    if vt is not None and (not _ok(*v) or vt.shape != xt.shape or vg.shape != xg.shape or vout.shape != out.shape):
        return _fallback()
    if rs is not None and (not _here(rs) or rs.dtype != torch.float32 or tuple(rs.shape) != (n, heads)):
        return _fallback()
    if torch_mean_block_width(t * heads, 128) != (True, 32) or torch_mean_block_width(g * heads, 128) != (True, 32):
        return _fallback()
    _flow_head_norm_rope_kernel[(n,)](
        xt, xg, wt, wg, cos, sin, inverse, inverse if dest is None else dest, out,
        xt if vt is None else vt, xg if vg is None else vg, out if vout is None else vout,
        out if rs is None else rs, t, float(eps), NH=heads, NHP=triton.next_power_of_2(heads),
        HAS_DEST=dest is not None, HAS_V=vt is not None, STORE_RS=rs is not None,
        num_warps=4 if heads > 8 else 1, **_OPTIONS,
    )
    stats["flow_qk"] += 1
    return out


def _same(a, b):
    """True if a and b hold the same bits, NaNs of any payload alike."""
    if a is None or a.shape != b.shape or a.dtype != b.dtype:
        return False
    bits = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return bool(((a.view(bits) == b.view(bits)) | (a.isnan() & b.isnan())).all())


def _eager_rms(x, weight, eps, residual=None):
    """Qwen2RMSNorm's ops on x (after the decoder layer's residual add): (output, normed input, rsqrt per row)."""
    if residual is not None:
        x = residual + x
    h = x.float()
    variance = h.pow(2).mean(-1, keepdim=True)
    r = torch.rsqrt(variance + eps)
    return weight * (h * r).to(x.dtype), x, r.squeeze(-1)


def _eager_heads(xt, xg, wt, wg, cos, sin, text, image, eps, heads):
    """PackedAttentionMoT's gen-path ops on q or k: the experts' rows scattered, normed per head, RoPE, bf16."""
    n = text.numel() + image.numel()
    states = xt.new_zeros((n, heads * 128))
    states[text] = xt
    states[image] = xg
    states = states.view(-1, heads, 128).to(torch.float32)
    rs = torch.empty((n, heads), dtype=torch.float32, device=xt.device)
    for rows, w in ((text, wt), (image, wg)):
        x = states[rows]
        variance = x.pow(2).mean(-1, keepdim=True)
        r = torch.rsqrt(variance + eps)
        states[rows] = w * (x * r).to(torch.float32)
        rs[rows] = r.squeeze(-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    rotated = torch.cat((-states[..., 64:], states[..., :64]), dim=-1)
    return ((states * cos) + (rotated * sin)).to(torch.bfloat16), rs


def _check(hidden, heads, kv_heads, weight_dtype):
    """True if every kernel, as fast_draw calls it, matches the eager ops on small cases on the current device."""
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator().manual_seed(1106)
    eps = 1e-6

    def rand(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=generator) * scale).to(dtype).to(device)

    weight = rand(hidden, scale=0.2) + 1
    for rows in (1, 2, 3, 4, 5, 8, 16, 48):  # every block width
        x, residual = rand(rows, hidden, scale=4.0), rand(rows, hidden)
        x[0, : hidden // 2] = 0
        if rows > 1:
            x[1] = rand(hidden, scale=1e-20)  # squares below fp32's normal range
        for res in (None, residual):
            want = _eager_rms(x, weight, eps, res)
            got = rms_norm(x, weight, eps, residual=res)
            got = got if res is not None or got is None else (got, x)
            if got is None or not (_same(got[0], want[0]) and _same(got[1], want[1])):
                return False

    sentinel = -7.0
    for t, g in ((2, 5), (6, 40)):
        n = t + g
        perm = torch.randperm(n, generator=generator)
        inverse = torch.empty(n, dtype=torch.long)
        inverse[perm[:t]] = torch.arange(t)
        inverse[perm[t:]] = t + torch.arange(g)
        text, image, inverse = perm[:t].to(device), perm[t:].to(device), inverse.to(device)
        angles = torch.randn((n, 128), generator=generator) * 3
        cos, sin = angles.cos().to(torch.bfloat16).to(device), angles.sin().to(torch.bfloat16).to(device)
        wt, wg = rand(128, scale=0.3, dtype=weight_dtype) + 1, rand(128, scale=0.3, dtype=weight_dtype) + 1
        for nh, merged in ((heads, False), (kv_heads, True)):  # q in place; k and v into a merged cache
            xt, xg = rand(t, nh * 128, scale=3.0), rand(g, nh * 128, scale=3.0)
            xt[0, :128] = rand(128, scale=1e-20)
            xg[0, :128] = 0  # a zero head: RoPE's outputs are zeros whose signs follow the eager rounding
            want, _ = _eager_heads(xt, xg, wt, wg, cos, sin, text, image, eps, nh)
            if not merged:
                out = torch.full((n, nh, 128), sentinel, dtype=torch.bfloat16, device=device)
                if not _same(flow_head_norm_rope(xt, xg, wt, wg, cos, sin, inverse, eps, out), want):
                    return False
                continue
            vt, vg = rand(t, nh * 128), rand(g, nh * 128)
            v = xt.new_zeros((n, nh * 128))
            v[text] = vt
            v[image] = vg
            past = 9
            for dest in (torch.arange(past, past + n), torch.randperm(n + past, generator=generator)[:n]):
                dest = dest.to(device)
                keys = torch.full((n + past, nh, 128), sentinel, dtype=torch.bfloat16, device=device)
                values = torch.full_like(keys, sentinel)
                want_k, want_v = keys.clone(), values.clone()
                want_k[dest] = want
                want_v[dest] = v.view(n, nh, 128)
                got = flow_head_norm_rope(xt, xg, wt, wg, cos, sin, inverse, eps, keys, dest=dest, vt=vt, vg=vg,
                                          vout=values)
                if got is None or not (_same(keys, want_k) and _same(values, want_v)):
                    return False

    gate = torch.from_numpy(np.arange(1 << 16, dtype=np.uint16).view(np.int16)).view(torch.bfloat16)
    gate = gate.to(device).view(256, 256)
    for up in (torch.ones_like(gate), torch.full_like(gate, 100.0), rand(256, 256, scale=2.0)):
        if not _same(silu_mul(gate, up), torch.nn.functional.silu(gate) * up):
            return False
    return True


def self_check(device, hidden_size, num_heads, num_kv_heads, head_weight_dtype=torch.bfloat16):
    """None if every kernel matches the eager ops bit for bit on small cases of these sizes on device (a CUDA
    device), else why not; checked once per device, sizes and head norm weight dtype. An error that may pass
    (running out of memory, a deadline) propagates instead, and the next call checks again."""
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, int(hidden_size), int(num_heads), int(num_kv_heads), head_weight_dtype)
    with _CHECK_LOCK:
        if key not in _CHECKS:
            if not _HAVE_TRITON:
                reason = "Triton is not installed"
            else:
                counts = dict(stats)  # the check's calls are not fast_draw's
                try:
                    with torch.cuda.device(index), torch.no_grad(), torch.autocast("cuda", enabled=False):
                        same = _check(*key[1:])
                    reason = None if same else "the fused kernels do not match the eager operations on this GPU"
                except (TimeoutError, torch.cuda.OutOfMemoryError):
                    raise
                except Exception as error:
                    if "out of memory" in str(error):  # CUDA's own out-of-memory error, as torch or Triton reports it
                        raise
                    reason = f"the self-check failed ({type(error).__name__}: {error})"
                finally:
                    stats.update(counts)
            _CHECKS[key] = reason
        return _CHECKS[key]
