"""Replay a rollout trajectory through ThinkMorph's SFT data path to get per-token log-probs.

A trajectory is the SFT ``segments`` list of one rollout: system_text, input_image, user_text,
assistant_text, environment (text or image) and generated_image_context, in order, with the sampled
token ids of each assistant_text segment. ``compile_trajectory`` builds the sequence plan
``UnifiedSegmentIterableDataset.parse_row`` would build for it, except that

* no segment is dropped (``enable_cfg`` off);
* every image is VAE + ViT context, as in the rollout, whose context (AdaEval's ``_build_context`` with
  image generation on) adds both for every image, tool observations included, both from the image resized
  to the VAE size;
* an assistant_text segment uses its sampled token ids rather than re-tokenizing its text;
* an image the model drew is context only (``generated_image_context``): no image loss in this version.

``TrajectoryPacker`` then runs ``PackedDataset.pack_sequence`` / ``to_tensor`` on the plan unchanged, so
the sequence, its rope positions and its loss positions are SFT's: every text segment is
``<|im_start|> ids <|im_end|>`` and an assistant segment is scored on ``ids + [<|im_end|>]``.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image

_IMAGE_POOL: Optional[ThreadPoolExecutor] = None
TEXT_CONTEXT_TYPES = ("system_text", "user_text")
# The dtype the dense attention masks go to the GPU in (replay_logps).
MASK_DTYPE = torch.bfloat16
IMAGE_CONTEXT_TYPES = ("input_image", "generated_image_context")
VAE_BATCH_PIXELS = 16 * 1024 * 1024


def _plan(kind: str, loss: int) -> Dict[str, Any]:
    return {"type": kind, "enable_cfg": 0, "loss": loss, "special_token_loss": 0, "special_token_label": None}


def _image(value: Any) -> Image.Image:
    from data.data_utils import pil_img2rgb

    if isinstance(value, Image.Image):
        return pil_img2rgb(value)
    if isinstance(value, dict):
        value = value["bytes"]
    with Image.open(io.BytesIO(value)) as image:
        return pil_img2rgb(image.copy())


def _image_key(value: Any, vae_transform: Any, vit_transform: Any) -> Tuple[int, int, int]:
    return id(value["bytes"] if isinstance(value, dict) else value), id(vae_transform), id(vit_transform)


def image_tensors(value: Any, vae_transform: Any, vit_transform: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    # InterleavedBaseIterableDataset._add_image(need_loss=False, need_vae=True, need_vit=True), on the image the
    # rollout's context holds: AdaEval with image generation on (_load_conversation_image) resizes every image
    # to the VAE size first and feeds that one to both the VAE and the ViT (SFT's ViT sees the original).
    pil = vae_transform.resize_transform(_image(value))
    return vae_transform(pil), vit_transform(pil)


def _digest(value: Any, cache: Dict[int, Tuple[Any, str]]) -> str:
    raw = value["bytes"] if isinstance(value, dict) else value
    kept = cache.get(id(raw))
    if kept is not None and kept[0] is raw:
        return kept[1]
    digest = hashlib.blake2b(digest_size=16)
    if isinstance(raw, Image.Image):
        digest.update(f"pil:{raw.mode}:{raw.size[0]}x{raw.size[1]}".encode())
        digest.update(raw.tobytes())
    else:
        digest.update(b"raw:")
        digest.update(bytes(raw))
    cache[id(raw)] = (raw, digest.hexdigest())
    return cache[id(raw)][1]


def prefix_key(task: str, segments: Sequence[Dict[str, Any]],
               cache: Optional[Dict[int, Tuple[Any, str]]] = None) -> Tuple[int, str]:
    cache = {} if cache is None else cache
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(task).encode("utf-8"))
    count = 0
    for segment in segments:
        kind = segment["type"]
        if kind == "assistant_text":
            break
        if kind in IMAGE_CONTEXT_TYPES or (kind == "environment" and segment.get("image") is not None):
            digest.update(b"\0image\0")
            digest.update(_digest(segment["image"], cache).encode())
        else:
            digest.update(b"\0text\0")
            digest.update(str(segment.get("text")).encode("utf-8"))
        count += 1
    return count, digest.hexdigest()


def share_prefix() -> bool:
    return os.environ.get("UNIRL_REPLAY_SHARE_PREFIX", "0") == "1"


def _segment_images(segments: Sequence[Dict[str, Any]]) -> List[Any]:
    return [segment["image"] for segment in segments
            if segment["type"] in IMAGE_CONTEXT_TYPES
            or (segment["type"] == "environment" and segment.get("image") is not None)]


def _image_pool() -> Optional[ThreadPoolExecutor]:
    global _IMAGE_POOL
    workers = int(os.environ.get("UNIRL_REPLAY_THREADS", "8") or 0)
    if workers < 2:
        return None
    if _IMAGE_POOL is None:
        _IMAGE_POOL = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="replay-image")
    return _IMAGE_POOL


def compile_trajectory(segments: Sequence[Dict[str, Any]], tokenizer: Any, vae_transform: Any, vit_transform: Any,
                       images: Optional[Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]]] = None) -> Dict[str, Any]:
    """The sample dict (sequence_plan / text_ids_list / image_tensor_list / num_tokens) of a trajectory."""
    data = {"sequence_plan": [], "text_ids_list": [], "image_tensor_list": [], "num_tokens": 0}
    rope = [0]

    def text(ids: List[int], loss: bool) -> None:
        if loss and "prefix" not in data:
            data["prefix"] = {"content": data["num_tokens"], "rope": rope[0],
                              "tokens": data["num_tokens"] + 2 * len(data["sequence_plan"])}
        rope[0] += len(ids) + 2
        data["sequence_plan"].append(_plan("text", int(loss)))
        data["text_ids_list"].append(list(ids))
        data["num_tokens"] += len(ids)

    def image(value: Any) -> None:
        kept = None if images is None else images.get(_image_key(value, vae_transform, vit_transform))
        vae_tensor, vit_tensor = image_tensors(value, vae_transform, vit_transform) if kept is None else kept
        data["sequence_plan"].append(_plan("vae_image", 0))
        data["image_tensor_list"].append(vae_tensor)
        data["num_tokens"] += vae_tensor.shape[1] * vae_tensor.shape[2] // vae_transform.stride ** 2
        data["sequence_plan"].append(_plan("vit_image", 0))
        data["image_tensor_list"].append(vit_tensor)
        data["num_tokens"] += vit_tensor.shape[1] * vit_tensor.shape[2] // vit_transform.stride ** 2
        rope[0] += 2

    for index, segment in enumerate(segments):
        kind = segment["type"]
        if kind in TEXT_CONTEXT_TYPES:
            text(tokenizer.encode(segment["text"]), loss=False)
        elif kind == "assistant_text":
            ids = segment.get("token_ids")
            text(tokenizer.encode(segment["text"]) if ids is None else ids, loss=True)
        elif kind in IMAGE_CONTEXT_TYPES:
            image(segment["image"])
        elif kind == "environment":
            has_text = isinstance(segment.get("text"), str) and bool(segment["text"])
            has_image = segment.get("image") is not None
            if has_text == has_image:
                raise ValueError(f"segment {index}: environment must hold exactly one of text or image")
            if has_text:
                text(tokenizer.encode(segment["text"]), loss=False)
            else:
                image(segment["image"])
        else:
            raise ValueError(f"segment {index}: unknown segment type {kind!r}")
    if not any(item["loss"] for item in data["sequence_plan"]):
        raise ValueError("trajectory has no assistant_text segment")
    return data


def make_packer_class():
    """TrajectoryPacker, defined lazily: ThinkMorph's data package is importable only after ensure_code_paths."""
    from data.data_utils import get_flattened_position_ids_extrapolate
    from data.dataset_base import DataConfig, PackedDataset

    class TrajectoryPacker(PackedDataset):
        """PackedDataset's pack_sequence / to_tensor on one compiled trajectory, without its datasets."""

        def __init__(self, special_tokens: Dict[str, int], *, vae_image_downsample: int = 16, max_latent_size: int = 64,
                     vit_patch_size: int = 14, max_num_patch_per_side: int = 70) -> None:
            # Deliberately not PackedDataset.__init__, which builds and iterates the SFT datasets.
            self.use_flex = False
            for key, value in special_tokens.items():
                setattr(self, key, value)
            self.data_config = DataConfig(
                grouped_datasets={},
                text_cond_dropout_prob=0.0,
                vit_cond_dropout_prob=0.0,
                vae_cond_dropout_prob=0.0,
                vae_image_downsample=vae_image_downsample,
                max_latent_size=max_latent_size,
                vit_patch_size=vit_patch_size,
                max_num_patch_per_side=max_num_patch_per_side,
            )
            self.interpolate_pos = False
            self.get_flattened_position_ids = get_flattened_position_ids_extrapolate

        def pack(self, sample: Dict[str, Any]) -> Dict[str, Any]:
            status = self.set_sequence_status()
            return self.to_tensor(self.pack_sequence(sample, status))

        def pack_many(self, samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            from modeling.bagel.segment_attention import attention_segments

            status = self.set_sequence_status()
            limits = []
            segments = []
            counts = []
            self.use_flex = True
            try:
                for sample in samples:
                    start = len(status["split_lens"])
                    first_position = len(status["packed_position_ids"])
                    first_label = len(status["packed_label_ids"])
                    shift = int(sample.get("rope_start", 0))
                    status = self.pack_sequence(sample, status)
                    if shift:
                        positions = status["packed_position_ids"]
                        positions[first_position:] = [value + shift for value in positions[first_position:]]
                    counts.append(len(status["packed_label_ids"]) - first_label)
                    limits.append(attention_limits(status["split_lens"][start:], status["attn_modes"][start:]))
                    segments.append(attention_segments(status["split_lens"][start:], status["attn_modes"][start:]))
            finally:
                self.use_flex = False
            status["nested_attention_masks"] = limits
            status["vae_image_tensors"] = [tensor.new_zeros((tensor.shape[0], 1, 1))
                                           for tensor in status["vae_image_tensors"]]
            data = self.to_tensor(status)
            data.pop("padded_images", None)
            data["attention_segments"] = segments
            data["label_counts"] = counts
            return data

    return TrajectoryPacker


def attention_limits(split_lens: Sequence[int], attn_modes: Sequence[str]) -> torch.Tensor:
    limits: List[int] = []
    start = 0
    for length, mode in zip(split_lens, attn_modes):
        if mode == "causal":
            limits.extend(range(start, start + length))
        elif mode == "full":
            limits.extend([start + length - 1] * length)
        else:
            raise ValueError(f"replay attention mask: split mode {mode!r} is not causal or full")
        start += length
    return torch.tensor(limits, dtype=torch.long)


def dense_attention_mask(limits: torch.Tensor, device: torch.device) -> torch.Tensor:
    limits = limits.to(device)
    size = int(limits.shape[0])
    columns = torch.arange(size, device=device)
    mask = torch.zeros((size, size), dtype=MASK_DTYPE, device=device)
    return mask.masked_fill_(columns[None, :] > limits[:, None], float("-inf"))


def _vae_tensors(sample: Dict[str, Any]) -> List[torch.Tensor]:
    images = [item for item in sample["sequence_plan"] if item["type"] != "text"]
    return [tensor for item, tensor in zip(images, sample["image_tensor_list"]) if item["type"] == "vae_image"]


def _padded(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    height = max(tensor.shape[1] for tensor in tensors)
    width = max(tensor.shape[2] for tensor in tensors)
    padded = torch.zeros((len(tensors), tensors[0].shape[0], height, width))
    for index, tensor in enumerate(tensors):
        padded[index, :, :tensor.shape[1], :tensor.shape[2]] = tensor
    return padded


def _encode_latents(vae: Any, batches: Sequence[Any], device: torch.device) -> List[Any]:
    latents: List[Any] = [None] * len(batches)
    groups: Dict[Tuple[int, ...], List[int]] = {}
    for index, batch in enumerate(batches):
        if batch is not None:
            groups.setdefault(tuple(batch.shape[1:]), []).append(index)
    for shape, members in groups.items():
        pixels = shape[1] * shape[2]
        chunk: List[int] = []
        count = 0
        for index in members + [None]:
            size = 0 if index is None else int(batches[index].shape[0])
            if chunk and (index is None or (count + size) * pixels > VAE_BATCH_PIXELS):
                encoded = vae.encode(torch.cat([batches[i] for i in chunk]).to(device, non_blocking=True))
                offset = 0
                for i in chunk:
                    latents[i] = encoded[offset:offset + batches[i].shape[0]]
                    offset += batches[i].shape[0]
                chunk, count = [], 0
            if index is not None:
                chunk.append(index)
                count += size
    return latents


def build_pack(
    vae: Any,
    packer: Any,
    tokenizer: Any,
    trajectories: Sequence[Dict[str, Any]],
    transforms: Dict[str, Tuple[Any, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    device = torch.device(device)
    count = len(trajectories)
    views = [trajectory["segments"] for trajectory in trajectories]
    owners: List[Optional[int]] = [None] * count
    order = list(range(count))
    if share_prefix() and count > 1:
        first: Dict[str, int] = {}
        digests: Dict[int, Tuple[Any, str]] = {}
        for index, trajectory in enumerate(trajectories):
            length, key = prefix_key(trajectory["task"], trajectory["segments"], digests)
            if not length:
                continue
            owner = first.setdefault(key, index)
            if owner != index:
                owners[index] = owner
                views[index] = trajectory["segments"][length:]
        members: Dict[int, List[int]] = {}
        for index, owner in enumerate(owners):
            members.setdefault(index if owner is None else owner, []).append(index)
        order = [index for group in members.values() for index in group]
    place = {index: position for position, index in enumerate(order)}
    jobs: Dict[Tuple[int, int, int], Tuple[Any, Any, Any]] = {}
    for index in order:
        vae_transform, vit_transform = transforms[trajectories[index]["task"]]
        for value in _segment_images(views[index]):
            jobs.setdefault(_image_key(value, vae_transform, vit_transform), (value, vae_transform, vit_transform))
    pool = _image_pool()
    images = dict(zip(jobs, pool.map(lambda job: image_tensors(*job), jobs.values()))) if pool and len(jobs) > 1 else {}
    samples = [compile_trajectory(views[index], tokenizer, *transforms[trajectories[index]["task"]], images=images)
               for index in order]
    links: Optional[List[Optional[Tuple[int, int]]]] = None
    if any(owner is not None for owner in owners):
        links = []
        for index, sample in zip(order, samples):
            if owners[index] is None:
                links.append(None)
                continue
            prefix = samples[place[owners[index]]]["prefix"]
            sample["rope_start"] = prefix["rope"]
            links.append((place[owners[index]], prefix["tokens"]))
    batches = [(_padded(tensors) if tensors else None) for tensors in map(_vae_tensors, samples)]
    data = packer.pack_many(samples)
    labels = data["packed_label_ids"]
    data.pop("ce_loss_weights", None)
    data.pop("ce_answer_positions", None)
    segments = data.pop("attention_segments")
    counts = data.pop("label_counts")
    limits = [limit.to(device, non_blocking=True) for limit in data.pop("nested_attention_masks")]
    for key, value in list(data.items()):
        if torch.is_tensor(value):
            data[key] = value.to(device, non_blocking=True)
    latents: List[torch.Tensor] = []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        for latent in _encode_latents(vae, batches, device):
            if latent is not None:
                latents.extend(latent.unbind(0))
    pack = {"data": data, "limits": limits, "segments": segments, "latents": latents, "labels": labels}
    if links is not None:
        pack["links"] = links
        pack["limits"] = None
    if order != list(range(count)):
        starts = [0]
        for size in counts:
            starts.append(starts[-1] + size)
        restore = torch.cat([torch.arange(starts[place[index]], starts[place[index] + 1]) for index in range(count)])
        pack["labels"] = labels[restore]
        pack["restore"] = restore.to(device)
    return pack


def score_pack(model: Any, tokenizer: Any, pack: Dict[str, Any], device: torch.device,
               attention: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    device = torch.device(device)
    data = dict(pack["data"])
    attention = attention or os.environ.get("UNIRL_REPLAY_ATTENTION", "dense")
    links = pack.get("links")
    if attention == "segments":
        from modeling.bagel.segment_attention import SegmentAttention

        data["nested_attention_masks"] = SegmentAttention(
            [int(length) for length in data["sample_lens"]], pack["segments"], device,
            expand_kv=os.environ.get("UNIRL_SEGMENT_GQA", "0") != "1", shared=links)
    elif attention == "flex":
        from modeling.bagel.segment_attention import FlexSegmentAttention

        data["nested_attention_masks"] = FlexSegmentAttention(
            [int(length) for length in data["sample_lens"]], pack["segments"], device, shared=links)
    elif attention == "dense":
        if links is not None:
            raise ValueError("score_pack: a pack with shared prefixes needs UNIRL_REPLAY_ATTENTION=segments or flex")
        data["nested_attention_masks"] = [dense_attention_mask(limits, device) for limits in pack["limits"]]
    else:
        raise ValueError(f"score_pack: attention {attention!r} is not dense, segments or flex")
    if pack["latents"]:
        data["padded_latent"] = pack["latents"]
    fused = contextlib.nullcontext()
    if os.environ.get("UNIRL_REPLAY_LORA_ADDMM", "0") == "1":
        from modeling.bagel import lora_addmm

        fused = lora_addmm.replay_scope()
    modes = {module: module.training for module in model.modules()}
    model.train()
    valid = len(tokenizer)
    hook = model.language_model.lm_head.register_forward_hook(
        lambda module, inputs, logits: logits.masked_fill(
            torch.arange(logits.shape[-1], device=logits.device) >= valid, float("-inf"))
        if logits.shape[-1] > valid else None
    )
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16), fused:
            out = model(**data)
    finally:
        hook.remove()
        keep = set(model.language_model.modules()) if torch.is_grad_enabled() else set()
        for module, mode in modes.items():
            if module not in keep:
                module.training = mode
    logps = -out["ce"].float()
    if pack.get("restore") is not None:
        logps = logps.index_select(0, pack["restore"])
    return logps, pack["labels"]


def label_ids(segments: Sequence[Dict[str, Any]], tokenizer: Any, eos_token_id: int) -> List[int]:
    """The tokens a replay scores, in order: each assistant segment's ids then <|im_end|>."""
    labels: List[int] = []
    for segment in segments:
        if segment["type"] == "assistant_text":
            ids = segment.get("token_ids")
            labels.extend(tokenizer.encode(segment["text"]) if ids is None else ids)
            labels.append(eos_token_id)
    return labels


def replay_logps(
    model: Any,
    vae: Any,
    packer: Any,
    tokenizer: Any,
    segments: Sequence[Dict[str, Any]],
    transforms: Tuple[Any, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(log-prob, label id) of every scored token of one trajectory, from one SFT training forward.

    The forward is the one SFT runs (Bagel.forward under bf16 autocast, VAE context encoded without
    gradient); its per-token cross-entropy, computed in fp32 by autocast, is minus the log-prob at
    temperature 1. Gradients flow to whatever the caller left trainable (the LoRA adapters).
    """
    device = torch.device(device)  # the Ray worker hands the bundle its device as a string ("cuda:0")
    vae_transform, vit_transform = transforms
    data = packer.pack(compile_trajectory(segments, tokenizer, vae_transform, vit_transform))
    labels = data["packed_label_ids"]
    data.pop("ce_loss_weights", None)
    data.pop("ce_answer_positions", None)
    for key, value in list(data.items()):
        if torch.is_tensor(value):
            data[key] = value.to(device, non_blocking=True)
        elif key == "nested_attention_masks":
            # The dense additive mask (0 / -inf, N x N) in bf16, which the layers cast it to anyway
            # (qwen2_navit forward_train). In float32, FSDP's mixed-precision input cast made a bf16 copy before
            # every checkpointed decoder layer and the checkpoint kept all of them for the recompute: one N x N
            # copy per layer (28 x 0.87 GB at N = 21k tokens ran the 11-01 GPU check out of memory).
            data[key] = [mask.to(MASK_DTYPE).to(device, non_blocking=True) for mask in value]
    # BAGEL's modules pick forward_train only in train mode (eval mode runs the KV-cache inference
    # forward); no dropout is active in this model (attention dropout 0), so train mode changes nothing else.
    # The flags go back module by module afterwards (a recursive model.train(False) would also put the
    # transformer the train stack keeps in train mode into eval). With gradients on, the transformer stays in
    # train mode: activation checkpointing re-runs its decoder layers in backward, after this returns, and
    # they must take forward_train again.
    modes = {module: module.training for module in model.modules()}
    model.train()
    # The rollout samples from the tokenizer's 151,665 ids only (ThinkMorph's valid_vocab_size): the LM head's
    # 399 padding rows are cut off here too, so both score tokens under the same distribution.
    valid = len(tokenizer)
    hook = model.language_model.lm_head.register_forward_hook(
        lambda module, inputs, logits: logits.masked_fill(
            torch.arange(logits.shape[-1], device=logits.device) >= valid, float("-inf"))
        if logits.shape[-1] > valid else None
    )
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            if "padded_images" in data:
                with torch.no_grad():
                    data["padded_latent"] = vae.encode(data.pop("padded_images"))
            out = model(**data)
    finally:
        hook.remove()
        keep = set(model.language_model.modules()) if torch.is_grad_enabled() else set()
        for module, mode in modes.items():
            if module not in keep:
                module.training = mode
    return -out["ce"].float(), labels


__all__ = ["attention_limits", "build_pack", "compile_trajectory", "dense_attention_mask", "label_ids",
           "make_packer_class", "prefix_key", "replay_logps", "score_pack", "share_prefix"]
