# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import io
from PIL import Image, ImageFile, PngImagePlugin

from .interleave_t2i_dataset import InterleavedBaseIterableDataset, ParquetStandardIterableDataset
from ..data_utils import pil_img2rgb


Image.MAX_IMAGE_PIXELS = 200000000
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2 ** 20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte


class UnifiedSegmentIterableDataset(InterleavedBaseIterableDataset, ParquetStandardIterableDataset):
    """
    Compiler for the unified `pid / variant / segments` Parquet format.

    Each row is one trajectory produced by a source adapter (e.g. Ada tool-use
    traces, ThinkMorph internal-image-generation traces). `parse_row()` walks
    `segments` in order and calls the existing `_add_text()` / `_add_image()`
    helpers from `InterleavedBaseIterableDataset`, exactly like
    `UnifiedEditIterableDataset` does for the original three-list ThinkMorph
    format. Loss is derived purely from `segment["type"]`:

        system_text / user_text   -> _add_text(need_loss=False)
        assistant_text            -> _add_text(need_loss=True)
        input_image                -> conditional VAE context + ViT context, no loss
        environment (text)         -> _add_text(need_loss=False)
        environment (image)        -> conditional VAE context + ViT context, no loss
        generated_image             -> VAE target/context + ViT context
        generated_image_context     -> VAE context + ViT context, no loss (a model-drawn
                                       image the trajectory reacts to but does not imitate)

    `image_mode="vit_only"` is intended for visual-understanding-only SFT such
    as AdaReasoner tool trajectories.  `enable_cfg=False` keeps every turn and
    observation intact instead of randomly dropping trajectory segments.
    """

    TEXT_TYPES = {"system_text", "user_text", "assistant_text"}
    IMAGE_TYPES = {"input_image", "generated_image", "generated_image_context"}
    MODEL_IMAGE_TYPES = {"generated_image", "generated_image_context"}

    def __init__(self, *args, image_mode="vae_vit", enable_cfg=True, **kwargs):
        if image_mode not in {"vae_vit", "vit_only"}:
            raise ValueError(f"unsupported unified image_mode: {image_mode!r}")
        self.image_mode = image_mode
        self.enable_cfg = bool(enable_cfg)
        super().__init__(*args, **kwargs)

    def parse_row(self, row):
        pid = row["pid"]
        variant = row["variant"]
        segments = row["segments"]

        if not isinstance(pid, str) or not pid:
            raise ValueError("pid must be a non-empty string")
        if not isinstance(variant, str) or not variant:
            raise ValueError("variant must be a non-empty string")
        # `segments` comes back from `read_row_group(...).to_pandas()` as a
        # numpy.ndarray of dict-like structs, not a Python list.
        if segments is None or not hasattr(segments, "__iter__") or len(segments) == 0:
            raise ValueError(f"sample={pid}:{variant}: segments must be non-empty")

        data = self._init_data()
        # Tool-only trajectories need visual-understanding context, but do not
        # need every environment screenshot duplicated into the VAE stream.
        # Native-generation trajectories retain VAE context for all images.
        self._row_has_generated_image = any(
            segment.get("type") == "generated_image" for segment in segments
        )
        # A row whose only model-drawn images are context (no MSE target) still
        # keeps VAE context for its tool images, like any row the model draws in,
        # but it has no image target, so its image conditions are never dropped.
        self._row_has_model_image = any(
            segment.get("type") in self.MODEL_IMAGE_TYPES for segment in segments
        )

        for segment_index, segment in enumerate(segments):
            try:
                data = self._compile_segment(data, segment)
            except Exception as error:
                raise ValueError(
                    f"sample={pid}:{variant}, segment={segment_index}: {error}"
                ) from error

        if not self._has_training_target(data):
            raise ValueError(f"sample={pid}:{variant}: no training target")
        if self._row_has_model_image and not self._row_has_generated_image:
            data["generated_context_only"] = True

        return data

    def _compile_segment(self, data, segment):
        segment_type = segment.get("type")

        if segment_type in self.TEXT_TYPES:
            text = self._require_text(segment)
            # Optional (answer_only rows of e.g. frozen_lake_sft_1024_answer_span): the character offset where the
            # answer weighted by CE_NORMALIZATION=token_answer_span starts.
            answer_from = segment.get("answer_from")
            if answer_from is not None and segment_type != "assistant_text":
                raise ValueError(f"answer_from on a {segment_type} segment")
            return self._add_text(
                data,
                text,
                need_loss=segment_type == "assistant_text",
                enable_cfg=self.enable_cfg,
                answer_from=None if answer_from is None else int(answer_from),
            )

        if segment_type in self.IMAGE_TYPES:
            is_generated = segment_type == "generated_image"
            if segment_type in self.MODEL_IMAGE_TYPES and self.image_mode == "vit_only":
                raise ValueError(f"{segment_type} is incompatible with image_mode='vit_only'")
            image = self._decode_image(self._require_image(segment))
            return self._add_image(
                data,
                image,
                need_loss=is_generated,
                need_vae=self.image_mode == "vae_vit",
                need_vit=True,
                # Conditional dropout is meaningful for native image
                # generation rows, whose non-droppable generated-image target
                # guarantees that the VAE/MoT branch remains present.  A
                # tool-only row may have just one conditional VAE image;
                # dropping it would remove `padded_images` entirely while the
                # mixed model still runs with visual_gen=True.
                enable_cfg=self.enable_cfg and self._row_has_generated_image,
            )

        if segment_type == "environment":
            return self._add_environment(data, segment)

        raise ValueError(f"unknown segment type: {segment_type!r}")

    def _add_environment(self, data, segment):
        has_text = isinstance(segment.get("text"), str) and bool(segment["text"])
        has_image = segment.get("image") is not None

        if has_text == has_image:
            raise ValueError("environment must contain exactly one of text or image")

        if has_text:
            return self._add_text(
                data,
                segment["text"],
                need_loss=False,
                enable_cfg=self.enable_cfg,
            )

        image = self._decode_image(self._require_image(segment))
        return self._add_image(
            data,
            image,
            need_loss=False,
            need_vae=(
                self.image_mode == "vae_vit" and self._row_has_model_image
            ),
            need_vit=True,
            enable_cfg=self.enable_cfg and self._row_has_generated_image,
        )

    def _require_text(self, segment):
        text = segment.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError(f"{segment.get('type')!r} requires non-empty text")
        if segment.get("image") is not None:
            raise ValueError(f"{segment.get('type')!r} cannot contain image")
        return text

    def _require_image(self, segment):
        image_value = segment.get("image")
        if image_value is None:
            raise ValueError(f"{segment.get('type')!r} requires an image")
        # Arrow struct scalars behave like Mapping but are not always `dict`.
        image_bytes = image_value["bytes"]
        image_path = image_value["path"]
        if not image_bytes:
            raise ValueError("image.bytes must be non-empty")
        if not isinstance(image_path, str):
            raise ValueError("image.path must be a string")
        if segment.get("text") not in (None, ""):
            raise ValueError(f"{segment.get('type')!r} cannot contain text")
        return image_value

    def _decode_image(self, image_value):
        with Image.open(io.BytesIO(image_value["bytes"])) as image:
            return pil_img2rgb(image.copy())

    def _has_training_target(self, data):
        return any(item["loss"] == 1 for item in data["sequence_plan"])
