# Copyright 2025
# SPDX-License-Identifier: Apache-2.0
#
# probe_entropy_switch.py
# ---------------------------------------------------------------------------
# 探针实验：ThinkMorph 在“模式切换 token”（<image_start> / <image_end> / <answer>
# / </think>）解码前一步的熵 / top1 概率 / margin，是否显著高于普通思考 token。
#
# 方法：自由生成（不是 teacher forcing）。从 unified `pid/variant/segments`
# parquet 里直接读前 N 条样本的 system_text / user_text / input_image 作为
# prompt（只是原样读取，不经过 UnifiedSegmentIterableDataset 的 tokenize/打包），
# 喂给 InterleaveInferencer 自由生成，模型自己写 <think>...</think>，自己决定
# 要不要切 <image_start>。在 lm_head 上挂 forward hook，逐 step 记录熵。
#
# 用法：
#   python probe_entropy_switch.py \
#       --model_path /path/to/ThinkMorph/checkpoint \
#       --parquet_path data/unified/thinkmorph_spatial/train-00000-of-00001.parquet \
#       --n_samples 10 \
#       --out probe_free_gen.json
#
# 默认解码策略跟随 inferencer.interleave_inference() 的函数签名默认值：
# do_sample=False（贪心）。如需采样，显式加 --do_sample --text_temperature 0.3。
# ---------------------------------------------------------------------------

import os
import io
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq
from PIL import Image
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights

from data.data_utils import add_special_tokens, pil_img2rgb
from data.transforms import ImageTransform
from modeling.autoencoder import load_ae
from modeling.bagel import BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
from modeling.qwen2 import Qwen2Tokenizer
from inferencer import InterleaveInferencer


MARKERS = ["<image_start>", "<image_end>", "</image_end>", "<answer>", "</think>"]


# ---------------------------------------------------------------------------
# 1. 模型加载（与 inference.ipynb 一致）
# ---------------------------------------------------------------------------
def load_model(model_path: str, max_mem_per_gpu: str = "40GiB"):
    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))

    config = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act='gelu_pytorch_tanh',
        latent_patch_size=2,
        max_latent_size=64,
    )

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    vae_transform = ImageTransform(1024, 512, 16)
    vit_transform = ImageTransform(980, 224, 14)

    device_map = infer_auto_device_map(
        model,
        max_memory={i: max_mem_per_gpu for i in range(torch.cuda.device_count())},
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )
    same_device_modules = [
        'language_model.model.embed_tokens', 'time_embedder', 'latent_pos_embed',
        'vae2llm', 'llm2vae', 'connector', 'vit_pos_embed',
    ]
    if torch.cuda.device_count() == 1:
        first_device = device_map.get(same_device_modules[0], "cuda:0")
        for k in same_device_modules:
            device_map[k] = first_device
    else:
        first_device = device_map.get(same_device_modules[0])
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device

    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=os.path.join(model_path, "model.safetensors"),
        device_map=device_map,
        offload_buffers=True,
        dtype=torch.bfloat16,
        force_hooks=True,
        offload_folder="/tmp/offload",
    )
    model = model.eval()

    inferencer = InterleaveInferencer(
        model=model, vae_model=vae_model, tokenizer=tokenizer,
        vae_transform=vae_transform, vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )
    return inferencer


# ---------------------------------------------------------------------------
# 2. lm_head forward hook：逐 decode-step 记录熵 / top1 概率 / margin
# ---------------------------------------------------------------------------
class EntropyProbe:
    def __init__(self, inferencer):
        self.entropy = []
        self.top1_prob = []
        self.margin = []
        self.handle = inferencer.model.language_model.lm_head.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        logits = output[0] if isinstance(output, tuple) else output
        logits = logits.float()
        probs = F.softmax(logits, dim=-1)
        logp = F.log_softmax(logits, dim=-1)
        H = -(probs * logp).sum(dim=-1)
        self.entropy.append(H.squeeze().item())

        top2 = torch.topk(logits, k=2, dim=-1)
        self.top1_prob.append(probs.max(dim=-1).values.squeeze().item())
        self.margin.append((top2.values[..., 0] - top2.values[..., 1]).squeeze().item())

    def remove(self):
        self.handle.remove()


# ---------------------------------------------------------------------------
# 3. 从 parquet 直接读前 N 条样本的 prompt（system_text/user_text/input_image）
#    这里只是原样读取 segment 字段，不经过 UnifiedSegmentIterableDataset 的
#    tokenize/打包逻辑（那是训练用的，自由生成不需要）。
# ---------------------------------------------------------------------------
def load_prompt_samples(parquet_path: str, n_samples: int):
    table = pq.ParquetFile(parquet_path).read()
    df = table.to_pandas()

    samples = []
    for _, row in df.iterrows():
        if len(samples) >= n_samples:
            break

        pid = row["pid"]
        variant = row["variant"]
        segments = row["segments"]

        system_text, user_text, image = None, None, None
        for seg in segments:
            seg_type = seg["type"]
            if seg_type == "system_text":
                system_text = seg["text"]
            elif seg_type == "user_text":
                user_text = seg["text"]
            elif seg_type == "input_image" and image is None:
                image_bytes = seg["image"]["bytes"]
                with Image.open(io.BytesIO(image_bytes)) as im:
                    image = pil_img2rgb(im.copy())
            # assistant_text / generated_image 属于 ground-truth 目标，
            # 自由生成实验不使用它们，只用来构造 prompt 的三段在这里就够了。
            if system_text is not None and user_text is not None and image is not None:
                break

        if user_text is None:
            continue  # 理论上不会发生，保险起见跳过异常行

        samples.append({
            "pid": pid,
            "variant": variant,
            "system_text": system_text,
            "user_text": user_text,
            "image": image,
        })

    return samples


# ---------------------------------------------------------------------------
# 4. marker 定位 + 熵对齐（基于解码文本的字符串搜索，不依赖 marker 自身分词）
#
# 注意：不能把 marker 字符串单独编码成 token id 再去精确匹配——BPE 是上下文相关
# 的合并规则，同一段字符串孤立编码 vs. 嵌在真实上下文（比如紧贴在 </think> 后面，
# 中间没有空格）里编码，token id 序列可能不一样，即使解码出来的文本里肉眼能看到
# 这几个字符也会匹配失败。所以改成：先在解码出来的文本里做字符串搜索，再反查
# 字符位置对应第几个 token（用逐 token 累积解码长度做映射），完全不依赖 marker
# 自身怎么被分词。
# ---------------------------------------------------------------------------
def build_char_offsets(full_ids, tokenizer):
    """offsets[i] = len(decode(full_ids[:i+1]))，即前 i+1 个 token 解码出的文本长度。"""
    offsets = []
    for i in range(len(full_ids)):
        offsets.append(len(tokenizer.decode(full_ids[:i + 1])))
    return offsets


def find_marker_char_positions(text, marker):
    positions = []
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx == -1:
            break
        positions.append(idx)
        start = idx + 1
    return positions


def analyze_round(text, entropy_slice, top1_slice, margin_slice, tokenizer):
    """entropy_slice[i] 对应预测 full_ids[i] 那一步的分布（含最后预测 eos 的一步，
    这一步没有对应的 full_ids，直接丢弃）。"""
    full_ids = tokenizer.encode(text, add_special_tokens=False)
    n_steps = min(len(entropy_slice), len(full_ids))

    per_marker = {m: [] for m in MARKERS}
    used = set()

    if n_steps > 0:
        offsets = build_char_offsets(full_ids[:n_steps], tokenizer)

        for marker in MARKERS:
            for char_pos in find_marker_char_positions(text, marker):
                # 找到第一个“累积解码长度超过 marker 起始字符位置”的 token 下标，
                # 即 marker 第一个字符开始出现在哪个 token 里；再往前一步就是
                # “决定要不要开始这个 marker”那一刻。
                token_idx = None
                for i, off in enumerate(offsets):
                    if off > char_pos:
                        token_idx = i
                        break
                if token_idx is None:
                    continue
                step_idx = token_idx - 1
                if 0 <= step_idx < n_steps:
                    per_marker[marker].append({
                        "entropy": entropy_slice[step_idx],
                        "top1_prob": top1_slice[step_idx],
                        "margin": margin_slice[step_idx],
                    })
                    used.add(step_idx)

    baseline = [
        {"entropy": entropy_slice[i], "top1_prob": top1_slice[i], "margin": margin_slice[i]}
        for i in range(n_steps) if i not in used
    ]

    forks = analyze_forks(text, full_ids, entropy_slice, top1_slice, margin_slice, tokenizer, n_steps)
    window_analysis = analyze_image_start_window(text, full_ids, entropy_slice, n_steps, tokenizer)

    return {
        "per_marker": per_marker,
        "baseline": baseline,
        "n_steps": n_steps,
        "n_full_ids": len(full_ids),
        "forks": forks,
        "window": window_analysis,
    }


# ---------------------------------------------------------------------------
# 4c. 滑动窗口熵（ARES 论文的思路：单 token 熵噪声大，窗口平均熵更能稳定捕捉
# "推理关键时刻"）。窗口大小 20 token，取 <image_start> 开始之前那段窗口。
# ---------------------------------------------------------------------------
WINDOW_SIZE = 20


def sliding_window_entropy(entropy_seq, window=WINDOW_SIZE):
    """windowed[i] = 以第 i 个 token 结尾（含 i）、往前最多 window 个 token 的熵均值。"""
    windowed = []
    for i in range(len(entropy_seq)):
        start = max(0, i - window + 1)
        windowed.append(float(np.mean(entropy_seq[start:i + 1])))
    return windowed


def analyze_image_start_window(text, full_ids, entropy_slice, n_steps, tokenizer):
    """在每次检测到 <image_start> 的位置，往前取一个 20-token 的滑动窗口，
    算窗口平均熵，同时给出整条序列窗口熵的分布（作为对照基线）。"""
    if n_steps == 0:
        return {"image_start_windows": [], "window_entropy_seq": []}

    offsets = build_char_offsets(full_ids[:n_steps], tokenizer)
    window_entropy_seq = sliding_window_entropy(entropy_slice[:n_steps], window=WINDOW_SIZE)

    image_start_windows = []
    for char_pos in find_marker_char_positions(text, "<image_start>"):
        token_idx = None
        for i, off in enumerate(offsets):
            if off > char_pos:
                token_idx = i
                break
        if token_idx is None:
            continue

        # "靠前的位置"：<image_start> 开始之前那个 token 位置，往前 20 个 token 的窗口熵。
        pre_idx = token_idx - 1
        if 0 <= pre_idx < n_steps:
            image_start_windows.append({
                "image_start_token_idx": token_idx,
                "window_end_idx": pre_idx,
                "window_size": min(WINDOW_SIZE, pre_idx + 1),
                "window_entropy": window_entropy_seq[pre_idx],
            })

    return {
        "image_start_windows": image_start_windows,
        "window_entropy_seq": window_entropy_seq,
    }


# ---------------------------------------------------------------------------
# 4b. 分叉点分析（基于 </think 之后的真实 token 序列，实测得到，见对话记录）
#
# 用真实 checkpoint 的 tokenizer 对 "</think><image_start>" / "</think><answer>"
# / "</think><tool_call>" 编码后发现：
#   </think><image_start> -> ['</','think','><','image','_start','>']
#   </think><answer>...   -> ['</','think','><','answer','>',...]
#   </think><tool_call>.. -> ['</','think','>','<tool_call>',...]
# 也就是说 "</think" 后面紧跟的第一个 token（下标记为 fork1）就已经在
# "调不调用工具"这件事上分叉了（'><' 表示不调用工具，走 image/answer 分支；
# 单独的 '>' 后面接 <tool_call> 这个原生特殊 token 表示调用工具）。
# 只有在没有调用工具（fork1 是 '><'）的情况下，再往后一个 token（fork2）
# 才是真正的 "image vs answer"（切不切视觉模式）分叉点——这才是我们最初想测
# 的那个决策点，不是 marker 字符串本身开头的位置。
# ---------------------------------------------------------------------------
THINK_CLOSE_PREFIX = "</think"  # 不含最后的 '>'，因为后面接的字符会导致 tokenization 不同


def analyze_forks(text, full_ids, entropy_slice, top1_slice, margin_slice, tokenizer, n_steps):
    if n_steps == 0:
        return []

    offsets = build_char_offsets(full_ids[:n_steps], tokenizer)
    forks = []

    for char_pos in find_marker_char_positions(text, THINK_CLOSE_PREFIX):
        end_char = char_pos + len(THINK_CLOSE_PREFIX)  # "</think" 结束、还没读到 '>' 的字符位置
        t = None
        for i, off in enumerate(offsets):
            if off >= end_char:
                t = i  # t 是覆盖了 "</think" 最后一个字符（'k'）的 token 下标
                break
        if t is None:
            continue

        fork1_idx = t + 1
        if fork1_idx >= n_steps:
            continue
        fork1_token_str = tokenizer.decode([full_ids[fork1_idx]])

        entry = {
            "fork1_step": fork1_idx,
            "fork1_token": fork1_token_str,
            "fork1_entropy": entropy_slice[fork1_idx],
            "fork1_top1_prob": top1_slice[fork1_idx],
            "fork1_margin": margin_slice[fork1_idx],
        }

        # 只有 fork1 实际选择了 '><'（没有调用工具）时，fork2 才有意义。
        if fork1_token_str == "><":
            fork2_idx = t + 2
            if fork2_idx < n_steps:
                fork2_token_str = tokenizer.decode([full_ids[fork2_idx]])
                if fork2_token_str.startswith("image"):
                    fork2_choice = "image_start"
                elif fork2_token_str.startswith("answer"):
                    fork2_choice = "answer"
                else:
                    fork2_choice = "other"
                entry.update({
                    "fork2_step": fork2_idx,
                    "fork2_token": fork2_token_str,
                    "fork2_choice": fork2_choice,
                    "fork2_entropy": entropy_slice[fork2_idx],
                    "fork2_top1_prob": top1_slice[fork2_idx],
                    "fork2_margin": margin_slice[fork2_idx],
                })

        forks.append(entry)

    return forks


# ---------------------------------------------------------------------------
# 5. 统计检验（Mann-Whitney U，switch 位置熵 vs. baseline 熵）
# ---------------------------------------------------------------------------
def run_stats(all_round_analyses):
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        print("[warn] scipy 未安装，跳过显著性检验，只打印均值对比。")
        mannwhitneyu = None

    baseline_H = [e["entropy"] for a in all_round_analyses for e in a["baseline"]]
    baseline_top1 = [e["top1_prob"] for a in all_round_analyses for e in a["baseline"]]
    baseline_margin = [e["margin"] for a in all_round_analyses for e in a["baseline"]]

    print(f"\n=== 统计汇总（baseline n={len(baseline_H)}） ===")
    for marker in MARKERS:
        switch_H = [e["entropy"] for a in all_round_analyses for e in a["per_marker"].get(marker, [])]
        switch_top1 = [e["top1_prob"] for a in all_round_analyses for e in a["per_marker"].get(marker, [])]
        switch_margin = [e["margin"] for a in all_round_analyses for e in a["per_marker"].get(marker, [])]

        if len(switch_H) == 0:
            print(f"[{marker}] 未在生成结果中出现，n=0")
            continue

        mean_switch_H = float(np.mean(switch_H))
        mean_base_H = float(np.mean(baseline_H)) if baseline_H else float("nan")
        effect = (mean_switch_H - mean_base_H) / (np.std(baseline_H) + 1e-8) if baseline_H else float("nan")

        line = (f"[{marker}] n={len(switch_H)}, mean_H={mean_switch_H:.3f} vs baseline={mean_base_H:.3f}, "
                f"effect_size={effect:.2f}, mean_top1={np.mean(switch_top1):.3f} vs "
                f"{np.mean(baseline_top1) if baseline_top1 else float('nan'):.3f}, "
                f"mean_margin={np.mean(switch_margin):.3f} vs "
                f"{np.mean(baseline_margin) if baseline_margin else float('nan'):.3f}")

        if mannwhitneyu is not None and len(switch_H) >= 2 and len(baseline_H) >= 2:
            stat, p = mannwhitneyu(switch_H, baseline_H, alternative="greater")
            line += f", p={p:.4g}"
        print(line)


def run_fork_stats(all_round_analyses):
    """基于 </think 之后真实分叉 token 的熵统计，这是回答"模型切视觉模式犹不犹豫"
    这个问题真正干净的指标（见 analyze_forks 的说明）。"""
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        mannwhitneyu = None

    baseline_H = [e["entropy"] for a in all_round_analyses for e in a["baseline"]]

    all_forks = [f for a in all_round_analyses for f in a["forks"]]
    fork1_H = [f["fork1_entropy"] for f in all_forks]
    fork1_top1 = [f["fork1_top1_prob"] for f in all_forks]
    fork1_margin = [f["fork1_margin"] for f in all_forks]

    fork2_entries = [f for f in all_forks if "fork2_entropy" in f]
    fork2_H = [f["fork2_entropy"] for f in fork2_entries]
    fork2_top1 = [f["fork2_top1_prob"] for f in fork2_entries]
    fork2_margin = [f["fork2_margin"] for f in fork2_entries]

    n_image = sum(1 for f in fork2_entries if f["fork2_choice"] == "image_start")
    n_answer = sum(1 for f in fork2_entries if f["fork2_choice"] == "answer")
    n_other = sum(1 for f in fork2_entries if f["fork2_choice"] == "other")

    print(f"\n=== 分叉点统计（baseline n={len(baseline_H)}） ===")

    if fork1_H:
        mean_fork1_H = float(np.mean(fork1_H))
        mean_base_H = float(np.mean(baseline_H)) if baseline_H else float("nan")
        effect = (mean_fork1_H - mean_base_H) / (np.std(baseline_H) + 1e-8) if baseline_H else float("nan")
        line = (f"[fork1: 调不调用工具] n={len(fork1_H)}, mean_H={mean_fork1_H:.3f} vs baseline={mean_base_H:.3f}, "
                f"effect_size={effect:.2f}, mean_top1={np.mean(fork1_top1):.3f}, mean_margin={np.mean(fork1_margin):.3f}")
        if mannwhitneyu is not None and len(fork1_H) >= 2 and len(baseline_H) >= 2:
            stat, p = mannwhitneyu(fork1_H, baseline_H, alternative="greater")
            line += f", p={p:.4g}"
        print(line)
    else:
        print("[fork1: 调不调用工具] 未找到 </think，n=0")

    if fork2_H:
        mean_fork2_H = float(np.mean(fork2_H))
        mean_base_H = float(np.mean(baseline_H)) if baseline_H else float("nan")
        effect = (mean_fork2_H - mean_base_H) / (np.std(baseline_H) + 1e-8) if baseline_H else float("nan")
        line = (f"[fork2: image_start vs answer] n={len(fork2_H)} (image={n_image}, answer={n_answer}, other={n_other}), "
                f"mean_H={mean_fork2_H:.3f} vs baseline={mean_base_H:.3f}, effect_size={effect:.2f}, "
                f"mean_top1={np.mean(fork2_top1):.3f}, mean_margin={np.mean(fork2_margin):.3f}")
        if mannwhitneyu is not None and len(fork2_H) >= 2 and len(baseline_H) >= 2:
            stat, p = mannwhitneyu(fork2_H, baseline_H, alternative="greater")
            line += f", p={p:.4g}"
        print(line)
    else:
        print("[fork2: image_start vs answer] 未找到（可能都走了 tool_call 分支，或没有 </think），n=0")


def run_window_stats(all_round_analyses):
    """滑动窗口熵（ARES 论文思路）：<image_start> 前 WINDOW_SIZE 个 token 的窗口
    平均熵，对比整条序列窗口熵的分布。单 token 熵噪声大，窗口平均更稳定。"""
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        mannwhitneyu = None

    all_window_seqs = [a["window"]["window_entropy_seq"] for a in all_round_analyses]
    baseline_window_H = [w for seq in all_window_seqs for w in seq]

    image_start_window_H = [
        e["window_entropy"]
        for a in all_round_analyses
        for e in a["window"]["image_start_windows"]
    ]

    print(f"\n=== 滑动窗口熵统计（window={WINDOW_SIZE}, baseline n={len(baseline_window_H)}） ===")
    if not image_start_window_H:
        print("[<image_start> 前置窗口] 未找到 <image_start>，n=0")
        return

    mean_switch = float(np.mean(image_start_window_H))
    mean_base = float(np.mean(baseline_window_H)) if baseline_window_H else float("nan")
    effect = (mean_switch - mean_base) / (np.std(baseline_window_H) + 1e-8) if baseline_window_H else float("nan")

    line = (f"[<image_start> 前置窗口] n={len(image_start_window_H)}, "
            f"mean_window_H={mean_switch:.3f} vs baseline={mean_base:.3f}, effect_size={effect:.2f}")
    if mannwhitneyu is not None and len(image_start_window_H) >= 2 and len(baseline_window_H) >= 2:
        stat, p = mannwhitneyu(image_start_window_H, baseline_window_H, alternative="greater")
        line += f", p={p:.4g}"
    print(line)


# ---------------------------------------------------------------------------
# 6. 主流程
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--parquet_path", required=True)
    parser.add_argument("--n_samples", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    # 默认跟随 inferencer.interleave_inference() 的函数签名默认值：do_sample=False（贪心）
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--text_temperature", type=float, default=0.3)
    parser.add_argument("--max_think_token_n", type=int, default=1500)
    parser.add_argument("--max_rounds", type=int, default=3)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("[1/4] Reading parquet samples...", flush=True)
    samples = load_prompt_samples(args.parquet_path, args.n_samples)
    print(f"[1/4] Loaded {len(samples)} prompt samples from {args.parquet_path}", flush=True)

    print("[2/4] Loading model (this can take a few minutes: device_map inference + reading checkpoint from disk)...", flush=True)
    inferencer = load_model(args.model_path)
    print("[2/4] Model loaded.", flush=True)

    probe = EntropyProbe(inferencer)
    print("[3/4] Starting generation over samples...", flush=True)

    # монkey-patch gen_text，记录每个 round 对应的 entropy 切片，避免跨 round
    # 拼接文本重新 tokenize 造成的对齐误差。
    orig_gen_text = inferencer.gen_text
    round_records = []

    def wrapped_gen_text(*a, **kw):
        start = len(probe.entropy)
        text = orig_gen_text(*a, **kw)
        end = len(probe.entropy)
        round_records.append((start, end, text))
        return text

    inferencer.gen_text = wrapped_gen_text

    all_results = []
    all_round_analyses = []

    for sample in samples:
        round_records.clear()

        input_list = []
        if sample["system_text"]:
            input_list.append(sample["system_text"])
        if sample["image"] is not None:
            input_list.append(sample["image"])
        input_list.append(sample["user_text"])

        output_list = inferencer(
            input_list=input_list,
            think=False,  # 已经在 input_list 里塞了真实训练用的 system_text，不用 inferencer 自带的硬编码 system prompt
            understanding_output=False,
            do_sample=args.do_sample,
            text_temperature=args.text_temperature,
            max_think_token_n=args.max_think_token_n,
            max_rounds=args.max_rounds,
        )
        gen_text_full = "".join(o for o in output_list if isinstance(o, str))

        sample_round_analyses = []
        for start, end, text in round_records:
            entropy_slice = probe.entropy[start:end]
            top1_slice = probe.top1_prob[start:end]
            margin_slice = probe.margin[start:end]
            analysis = analyze_round(text, entropy_slice, top1_slice, margin_slice, inferencer.tokenizer)
            sample_round_analyses.append(analysis)
            all_round_analyses.append(analysis)

        all_results.append({
            "pid": sample["pid"],
            "variant": sample["variant"],
            "user_text": sample["user_text"],
            "gen_text": gen_text_full,
            "rounds": sample_round_analyses,
        })

        found = {m: sum(len(a["per_marker"].get(m, [])) for a in sample_round_analyses) for m in MARKERS}
        print(f"[{sample['pid']}:{sample['variant']}] rounds={len(sample_round_analyses)}, markers_found={found}")

        # 增量保存：每跑完一条样本就覆盖写一次 json + 打印一次阶段性统计汇总，
        # 这样中途 Ctrl-C 或者想先看看趋势，不用等全部样本跑完。
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({
                "model_path": args.model_path,
                "parquet_path": args.parquet_path,
                "do_sample": args.do_sample,
                "text_temperature": args.text_temperature,
                "n_samples_requested": len(samples),
                "n_samples_done": len(all_results),
                "results": all_results,
            }, f, ensure_ascii=False, indent=2)
        print(f"[incremental save] {len(all_results)}/{len(samples)} samples saved to {args.out}", flush=True)
        print(f"--- partial stats after {len(all_results)}/{len(samples)} samples ---", flush=True)
        run_stats(all_round_analyses)
        run_fork_stats(all_round_analyses)
        run_window_stats(all_round_analyses)

    probe.remove()

    print(f"\nAll {len(all_results)} samples done. Final results already saved to {args.out}.")
    print("=== 最终统计汇总 ===")
    run_stats(all_round_analyses)
    run_fork_stats(all_round_analyses)
    run_window_stats(all_round_analyses)


if __name__ == "__main__":
    main()
