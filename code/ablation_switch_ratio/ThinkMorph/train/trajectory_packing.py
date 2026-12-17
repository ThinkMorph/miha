"""Packed trajectory training with the objective of the independent-slot loop (pretrain_unified_navit.py).

The independent loop runs every trajectory of an optimizer step in its own forward/backward. With A accumulation
rounds of S slots on each of W ranks it minimises

    L = 1/A * sum_r [ sum_{t in CE_r} ce_t / N_r  +  mse_weight * sum_{p in MSE_r} mse_p / M_r ]

where round r holds W*S trajectories, N_r and M_r are their CE and MSE token counts across all ranks (an MSE term
with M_r = 0 is 0), and each rank scales its loss by W because FSDP averages gradients over ranks. The packed path
keeps the loader, the order of the trajectories and their rounds, and runs the A*S trajectories of a rank in as few
forwards as fit a token budget, with every token weighted by its own round: W / (A * N_r) for CE and
W / (A * M_r) for MSE. The gradient is then that of L; only bf16 rounding and the forward's noise draws differ.

Attention stays per trajectory: with use_flex=False the model attends sample by sample through
nested_attention_masks, and position ids restart in every trajectory. Each trajectory's images go through the VAE
on their own (padded only to that trajectory's largest image, as in the independent loop) before the latents are
merged, so no image is encoded with more padding than before.

--ce_normalization route / route_decision (four-mode runs only) replace the round's one CE and one MSE denominator by
per-mode ones: L = 1/A * sum_r sum_m c_rm/C_r * [CE mean of mode m in round r + mse_weight * its MSE mean], c_rm the
round's trajectories of mode m, C_r all of them (route_scales); route_decision leaves the route decision tokens
(decision_positions) out of the CE means and weighs them as 'token' does. 'token' is the objective above.
--ce_normalization token_answer_route (user 2026-10-16, Jigsaw unified) is 'token' except for the answer of the
answer_only trajectories (answer_positions): those tokens are averaged and weighted by the round's answer_only share,
c_a/C_r * mean CE, and the other CE tokens are averaged over the rest, sum ce / (N_r - L_a); MSE as in 'token'
(answer_route_scales).
--ce_normalization token_answer_span (user 2026-10-24, Frozen Lake) is the same objective with the answer tokens the
data marks instead of answer_positions: answer_from on the answer_only assistant_text (dataset_base.py
ce_answer_positions), i.e. everything after the route decision '<answer', the stop ('</answer>', <|im_end|>) included,
which token_answer_route left at the 'token' weight (marked_answer_positions).
"""
from itertools import combinations

import torch
import torch.nn.functional as F

# Index tensors that point into the packed sequence and so move with each trajectory's offset.
OFFSET_KEYS = ("packed_text_indexes", "packed_vae_token_indexes", "packed_vit_token_indexes",
               "mse_loss_indexes", "ce_loss_indexes")
# Per-token tensors that are concatenated as they are.
CONCAT_KEYS = ("packed_text_ids", "packed_position_ids", "packed_latent_position_ids", "packed_vit_tokens",
               "packed_vit_position_ids", "vit_token_seqlens", "packed_timesteps", "packed_label_ids",
               "ce_loss_weights")
LIST_KEYS = ("sample_lens", "nested_attention_masks", "patchified_vae_latent_shapes")


def merge_trajectory_batches(parts):
    """Merge single-trajectory batch dicts (SimpleCustomBatch.to_dict(), batch_data_indexes removed) into one packed
    batch, as PackedDataset would have packed the same samples. A part may carry 'padded_latent' (its own VAE
    latents, encoded from its own padded_images); latents are zero-padded to a common size and stacked, and the model
    crops each one to its patchified shape."""
    if any("split_lens" in part for part in parts):
        raise ValueError("trajectory packing needs use_flex=False (per-sample nested_attention_masks)")
    keys = set().union(*parts)
    merged = {"sequence_length": sum(part["sequence_length"] for part in parts)}
    for key in LIST_KEYS:
        if key in keys:
            merged[key] = [item for part in parts for item in part.get(key, [])]
    offset = 0
    pieces = {key: [] for key in OFFSET_KEYS + CONCAT_KEYS if key in keys}
    for part in parts:
        for key in pieces:
            if key in part:
                pieces[key].append(part[key] + offset if key in OFFSET_KEYS else part[key])
        offset += part["sequence_length"]
    for key, values in pieces.items():
        merged[key] = torch.cat(values, dim=0)
    if "padded_latent" in keys:
        latents = [part["padded_latent"] for part in parts if "padded_latent" in part]
        height = max(latent.shape[-2] for latent in latents)
        width = max(latent.shape[-1] for latent in latents)
        merged["padded_latent"] = torch.cat(
            [F.pad(latent, (0, width - latent.shape[-1], 0, height - latent.shape[-2])) for latent in latents], dim=0)
    if "padded_images" in keys:
        raise ValueError("encode each trajectory's padded_images before merging (padded_latent)")
    return merged


def needed_groups(lengths, max_tokens):
    """Greedy count of contiguous groups whose token sum stays within max_tokens (a longer item stands alone)."""
    groups, current = 0, None
    for length in lengths:
        if current is None or current + length > max_tokens:
            groups, current = groups + 1, length
        else:
            current += length
    return groups


def round_groups(rounds, lengths, max_tokens):
    """
    round's trajectories (contiguous in the item order) split greedily only when they exceed max_tokens.
    """
    groups, current, total, current_round = [], [], 0, None
    for index, (round_index, length) in enumerate(zip(rounds, lengths)):
        if current and (round_index != current_round or total + length > max_tokens):
            groups.append(current)
            current, total = [], 0
        current.append(index)
        total += length
        current_round = round_index
    if current:
        groups.append(current)
    return groups


def refine_groups(groups, lengths, num_groups):
    """Split the heaviest splittable group at its most balanced cut until there are num_groups (every rank must run
    the same number of forwards)."""
    groups = [list(group) for group in groups]
    while len(groups) < num_groups:
        candidates = [g for g in range(len(groups)) if len(groups[g]) > 1]
        if not candidates:
            raise ValueError(f"cannot split {len(lengths)} trajectories into {num_groups} forwards")
        g = max(candidates, key=lambda g: sum(lengths[i] for i in groups[g]))
        group = groups[g]
        cut = min(range(1, len(group)), key=lambda c: max(sum(lengths[i] for i in group[:c]),
                                                          sum(lengths[i] for i in group[c:])))
        groups[g:g + 1] = [group[:cut], group[cut:]]
    return groups


def split_into_groups(lengths, num_groups):
    """Exactly num_groups contiguous, order-preserving groups of item indexes with the smallest largest token sum.
    Every rank must run the same number of forwards (FSDP collectives), so a rank splits further than it needs."""
    count = len(lengths)
    if not 1 <= num_groups <= count:
        raise ValueError(f"cannot split {count} trajectories into {num_groups} forwards")
    best = None
    for cuts in combinations(range(1, count), num_groups - 1):
        bounds = (0, *cuts, count)
        groups = [list(range(bounds[i], bounds[i + 1])) for i in range(num_groups)]
        largest = max(sum(lengths[i] for i in group) for group in groups)
        if best is None or largest < best[0]:
            best = (largest, groups)
    return best[1]


def token_weights(spans, ce_scales, mse_scales, device, decision_scales=None):
    """Per-token CE and MSE weights of one packed forward, in the merged order: span s contributes s['ce'] CE and
    s['mse'] MSE tokens of round s['round'], weighted by that round's scale. A round's scale may instead be a
    vector over the four-mode modes (--ce_normalization route*), picked by s['mode']; with decision_scales the
    span's s['decisions'] (positions among its CE tokens) take their round's decision scale."""
    def scale(scales, span):
        value = scales[span["round"]]
        return value if value.dim() == 0 else value[span["mode"]]

    ce, mse = [], []
    for span in spans:
        if span["ce"]:
            weights = scale(ce_scales, span).expand(span["ce"])
            if decision_scales is not None and span["decisions"]:
                weights = weights.clone()
                weights[span["decisions"]] = decision_scales[span["round"]]
            ce.append(weights)
        if span["mse"]:
            mse.append(scale(mse_scales, span).expand(span["mse"]))
    empty = torch.zeros(0, device=device)
    return (torch.cat(ce) if ce else empty), (torch.cat(mse) if mse else empty)


def decision_positions(label_tokens, answer_only):
    """Positions, among one four-mode trajectory's CE labels (tokenizer.convert_ids_to_tokens of
    packed_label_ids), of the tokens that choose its route: the first answer token ('<' of <answer> against '<th' of
    <think>) and, after a <think>, the token holding the '>' of the first '</think>' and the next one ('><' 'answer',
    '>\\n' '<tool_call>', '><' 'image'). The '</' before it often merges with the preceding text, so the tag is
    found by characters, not by token ids."""
    starts, text = [], ""
    for token in label_tokens:
        starts.append(len(text))
        text += token
    at = text.find("</think>")
    if answer_only:
        if at >= 0:
            raise ValueError("an answer_only trajectory holds a '</think>'")
        return [0]
    if at < 0:
        raise ValueError("a reasoning trajectory has no '</think>'")
    close = at + len("</think>") - 1
    index = max(i for i, start in enumerate(starts) if start <= close)
    if index + 1 >= len(label_tokens):
        raise ValueError("a trajectory ends at its first '</think>'")
    return [0, index, index + 1]


def answer_positions(label_tokens):
    """Positions, among one answer_only trajectory's CE labels (tokenizer.convert_ids_to_tokens of
    packed_label_ids), of the answer: every token covering a character between '<answer>' and '</answer>'. The first
    answer character often merges with the tag's '>' ('<' 'answer' '>A' '</' 'answer' '>'), so the answer is found by
    characters, not by token ids, and '>A' counts as an answer token."""
    starts, text = [], ""
    for token in label_tokens:
        starts.append(len(text))
        text += token
    open_at = text.find("<answer>")
    if open_at < 0:
        raise ValueError("an answer_only trajectory has no '<answer>'")
    begin = open_at + len("<answer>")
    end = text.find("</answer>", begin)
    if end < 0:
        raise ValueError("an answer_only trajectory has no '</answer>'")
    if end == begin:
        raise ValueError("an answer_only trajectory has an empty answer")
    stops = starts[1:] + [len(text)]
    return [i for i, (start, stop) in enumerate(zip(starts, stops)) if start < end and stop > begin]


def marked_answer_positions(positions, answer_only, num_labels):
    """--ce_normalization token_answer_span: the positions, among one trajectory's CE labels, of the answer its data
    marked (dataset_base.py ce_answer_positions); there must be some exactly on answer_only trajectories, inside the
    trajectory's num_labels CE labels."""
    positions = list(positions)
    if answer_only != bool(positions):
        raise ValueError(f"{'an answer_only' if answer_only else 'a non-answer_only'} trajectory with {len(positions)} "
                         "marked answer positions (token_answer_span needs answer_from on exactly the answer_only rows)")
    if positions and not 0 <= positions[0] <= positions[-1] < num_labels:
        raise ValueError(f"marked answer positions {positions[0]}..{positions[-1]} outside the {num_labels} CE labels")
    return positions


def answer_route_scales(rows, answer_rows, answer_tokens, ce_tokens, world_size, accumulation):
    """Token scales of one round for --ce_normalization token_answer_route, from the round's counts across all ranks:
    rows C (trajectories), answer_rows c_a (answer_only trajectories), answer_tokens L_a (their answer tokens,
    answer_positions) and ce_tokens N (all CE tokens). The round's CE objective is
    sum_{CE tokens but the answers} ce / (N - L_a) + c_a/C * (mean CE of the answer tokens), so a CE token weighs
    world_size / (accumulation * (N - L_a)) and an answer token world_size * c_a / (accumulation * C * L_a); every
    other token, the answer_only '<' (the route decision) and tags included, keeps the 'token' weight up to the
    N - L_a denominator, and MSE is as in 'token'. Returns the scalar CE scale and the scalar answer scale."""
    rows, answer_rows, answer_tokens, ce_tokens = (x.double() for x in (rows, answer_rows, answer_tokens, ce_tokens))
    factor = world_size / accumulation
    rest = ce_tokens - answer_tokens
    ce = torch.where(rest > 0, factor / rest.clamp(min=1), torch.zeros_like(rest)).float()
    answer = torch.where(answer_tokens > 0, factor * answer_rows / (rows.clamp(min=1) * answer_tokens.clamp(min=1)),
                         torch.zeros_like(answer_tokens)).float()
    return ce, answer


def route_scales(rows, ce_tokens, mse_tokens, decision_tokens, world_size, accumulation, protect_decisions):
    """Token scales of one round for --ce_normalization route / route_decision, from the round's per-mode counts
    across all ranks (trajectories, CE tokens, MSE tokens, decision tokens). The round's objective is
    sum_m c_m/C * (CE mean of mode m + mse_weight * MSE mean of mode m), so a CE token of mode m weighs
    world_size * c_m / (accumulation * C * N_m), N_m the mode's CE tokens (without its decision tokens when
    protected; those then weigh world_size / (accumulation * N), N all CE tokens of the round, as in 'token').
    Returns the per-mode CE and MSE scale vectors and the scalar decision scale."""
    rows, ce_tokens, mse_tokens, decision_tokens = (x.double() for x in (rows, ce_tokens, mse_tokens, decision_tokens))
    share = rows / rows.sum().clamp(min=1)
    content = ce_tokens - decision_tokens if protect_decisions else ce_tokens
    factor = world_size / accumulation

    def per_mode(tokens):
        return torch.where(tokens > 0, factor * share / tokens.clamp(min=1), torch.zeros_like(tokens)).float()

    decision = (factor / ce_tokens.sum().clamp(min=1)).float()
    return per_mode(content), per_mode(mse_tokens), decision


def round_scales(round_tokens, world_size, accumulation):
    """Scale of one token of each round: world_size / (accumulation * tokens), 0 for a round without tokens."""
    return [torch.where(tokens > 0, world_size / (accumulation * tokens.clamp(min=1).double()),
                        torch.zeros((), dtype=torch.float64, device=tokens.device)).float()
            for tokens in round_tokens]
