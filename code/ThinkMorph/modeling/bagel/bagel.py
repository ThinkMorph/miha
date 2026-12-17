# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import copy
import os
from collections import deque
from typing import List, Tuple, Optional, Dict, Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel

from data.data_utils import (
    create_sparse_mask, 
    get_flattened_position_ids_extrapolate, 
    get_flattened_position_ids_interpolate,
    patchify, 
)
from .qwen2_navit import BatchDecodeCache, DecodeCache, NaiveCache
from . import fast_decode as _fast_decode
from . import fast_draw as _fast_draw
from .modeling_utils import MLPconnector, TimestepEmbedder, PositionEmbedding
from modeling.cache_utils.taylorseer import cache_init

from tqdm import tqdm


class BagelConfig(PretrainedConfig):
    def __init__(
        self,
        visual_gen=True,
        visual_und=True,
        llm_config=None,
        vit_config=None,
        vae_config=None,
        latent_patch_size=2,
        max_latent_size=32,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        interpolate_pos=False,
        timestep_shift=1.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.visual_gen = visual_gen
        self.visual_und = visual_und
        self.llm_config = llm_config
        self.vit_config = vit_config
        self.vae_config = vae_config
        self.latent_patch_size = latent_patch_size
        self.max_latent_size = max_latent_size
        self.vit_max_num_patch_per_side = vit_max_num_patch_per_side
        self.connector_act = connector_act
        self.interpolate_pos = interpolate_pos
        self.timestep_shift = timestep_shift


class Bagel(PreTrainedModel):
    config_class = BagelConfig
    base_model_prefix = 'bagel'

    def __init__(self, language_model, vit_model, config: BagelConfig):
        super().__init__(config)    
        self.language_model = language_model
        self.hidden_size = config.llm_config.hidden_size
        self.use_moe = "Mo" in config.llm_config.layer_module
        self.num_heads = config.llm_config.num_attention_heads

        if config.visual_gen:
            self.latent_patch_size = config.latent_patch_size
            self.timestep_shift = config.timestep_shift
            self.latent_downsample = config.vae_config.downsample * config.latent_patch_size
            self.max_latent_size = config.max_latent_size
            self.latent_channel = config.vae_config.z_channels
            self.patch_latent_dim = self.latent_patch_size ** 2 * self.latent_channel
            self.time_embedder = TimestepEmbedder(self.hidden_size)
            self.vae2llm = nn.Linear(self.patch_latent_dim, self.hidden_size)
            self.llm2vae = nn.Linear(self.hidden_size, self.patch_latent_dim)
            self.latent_pos_embed = PositionEmbedding(self.max_latent_size, self.hidden_size)

        if config.visual_und:
            self.vit_model = vit_model
            self.vit_patch_size = config.vit_config.patch_size
            self.vit_max_num_patch_per_side = config.vit_max_num_patch_per_side
            self.vit_hidden_size = config.vit_config.hidden_size
            self.connector = MLPconnector(self.vit_hidden_size, self.hidden_size, config.connector_act)
            self.vit_pos_embed = PositionEmbedding(self.vit_max_num_patch_per_side, self.hidden_size)

        if config.interpolate_pos:
            self.get_flattened_position_ids = get_flattened_position_ids_interpolate
        else:
            self.get_flattened_position_ids = get_flattened_position_ids_extrapolate

        self.config = config
        self._init_weights()

    def _init_weights(self):
        if self.config.visual_gen:
            nn.init.constant_(self.llm2vae.weight, 0)
            nn.init.constant_(self.llm2vae.bias, 0)

    def forward(
        self,
        sequence_length: int,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        sample_lens: List[int],
        packed_position_ids: torch.LongTensor,
        nested_attention_masks: List[torch.Tensor] = None,
        split_lens: List[int] = None,
        attn_modes: List[str] = None,
        # for visual understanding
        ce_loss_indexes: Optional[torch.BoolTensor] = None,
        packed_label_ids: Optional[torch.LongTensor] = None,
        packed_vit_tokens: Optional[torch.Tensor] = None,
        packed_vit_token_indexes: Optional[torch.LongTensor] = None,
        packed_vit_position_ids: Optional[torch.LongTensor] = None,
        vit_token_seqlens: Optional[torch.IntTensor] = None,
        # for visual generation
        padded_latent: Optional[torch.Tensor] = None,
        patchified_vae_latent_shapes: Optional[List[Tuple[int, int]]] = None,
        packed_latent_position_ids: Optional[torch.LongTensor] = None,
        packed_vae_token_indexes: Optional[torch.LongTensor] = None,
        packed_timesteps: Optional[torch.LongTensor] = None,
        mse_loss_indexes: Optional[torch.BoolTensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            sequence_length: length of sequence.
            packed_text_ids: 1-D int tensor, packed text token ids.
            packed_text_indexes: 1-D int tensor, packed text token indexes in sequence.
            sample_lens: A list of N ints, length of each sample in packed_sequence.
            nested_attention_masks: A list of N 2-D float tensor,  where 0.0 means attention and 
                -inf means ignore.
            packed_position_ids: packed 1-D positions, an image has only one global position shared
                by all latent tokens.

            packed_vit_tokens: packed patchified image tokens for vit model.
            packed_vit_position_ids: 1-D int tensor, the position of each token for vit model.
            packed_vit_token_indexes: 1-D int tensor, packed vit token indexes in sequence.
            vit_token_seqlens: 1-D int tensor, the length of each image tokens for vit model.
            packed_label_ids: 1-D int tensor, packed label token ids.
            ce_loss_indexes: 1-D bool tensor, where to compute ce loss.

            padded_latent: padded latent from VAE encoder.
            patchified_vae_latent_shapes: A list of (h, w) tuples, patchfied latent shapes of each image.
            packed_latent_position_ids: 1-D int tensor, the position of each token for latent.
            packed_vae_token_indexes: 1-D int tensor, padded image token indexes in sequence.
            packed_timesteps: 1-D float tensor, flow timesteps. 0 indicates use clean image.
            mse_loss_indexes: 1-D bool tensor, where to compute mse loss.
        """
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros(size=(sequence_length, self.hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        if nested_attention_masks is None:
            sparse_mask = create_sparse_mask(sample_lens, split_lens, attn_modes, packed_text_embedding.device)
            seqlen = sum(sample_lens)
            block_mask = create_block_mask(
                sparse_mask, B=1, H=self.num_heads, Q_LEN=seqlen, KV_LEN=seqlen, 
                device=packed_text_embedding.device, BLOCK_SIZE=128, _compile=True
            )
            attention_mask = block_mask
        else:
            attention_mask = nested_attention_masks

        if self.config.visual_und:
            cu_seqlens = torch.nn.functional.pad(torch.cumsum(vit_token_seqlens, dim=0), (1, 0))
            cu_seqlens = cu_seqlens.to(torch.int32)
            max_seqlen = torch.max(vit_token_seqlens).item()
            packed_vit_token_embed = self.vit_model(
                packed_pixel_values=packed_vit_tokens, 
                packed_flattened_position_ids=packed_vit_position_ids,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )
            packed_vit_token_embed = self.connector(packed_vit_token_embed)
            vit_token_pos_emb = self.vit_pos_embed(packed_vit_position_ids)
            packed_vit_token_embed = packed_vit_token_embed + vit_token_pos_emb
            packed_sequence[packed_vit_token_indexes] = packed_vit_token_embed

        if self.config.visual_gen:
            p = self.latent_patch_size
            packed_latent = []
            for latent, (h, w) in zip(padded_latent, patchified_vae_latent_shapes):
                latent = latent[:, :h * p, :w * p].reshape(self.latent_channel, h, p, w, p)
                latent = torch.einsum("chpwq->hwpqc", latent).reshape(-1, p * p * self.latent_channel)
                packed_latent.append(latent)
            packed_latent_clean = torch.cat(packed_latent, dim=0)

            noise = torch.randn_like(packed_latent_clean)
            packed_timesteps = torch.sigmoid(packed_timesteps)
            packed_timesteps = self.timestep_shift * packed_timesteps / (1 + (self.timestep_shift - 1) * packed_timesteps)
            packed_latent = (1 - packed_timesteps[:, None]) * packed_latent_clean + packed_timesteps[:, None] * noise
            packed_timestep_embeds = self.time_embedder(packed_timesteps)
            latent_token_pos_emb = self.latent_pos_embed(packed_latent_position_ids)
            packed_latent = self.vae2llm(packed_latent) + packed_timestep_embeds + latent_token_pos_emb
            packed_sequence[packed_vae_token_indexes] = packed_latent

        extra_inputs = {}
        if self.use_moe:
            packed_und_token_indexes = packed_text_indexes
            if packed_vit_token_indexes is not None:
                packed_und_token_indexes=torch.cat([packed_text_indexes, packed_vit_token_indexes], dim=0)
            extra_inputs.update(
                packed_und_token_indexes=packed_und_token_indexes,
                packed_gen_token_indexes=packed_vae_token_indexes,
            )

        last_hidden_state = self.language_model(
            packed_sequence=packed_sequence,
            sample_lens=sample_lens,
            attention_mask=attention_mask,
            packed_position_ids=packed_position_ids,
            **extra_inputs,
        )

        mse = None
        if self.config.visual_gen:
            packed_mse_preds = self.llm2vae(last_hidden_state[mse_loss_indexes])
            target = noise - packed_latent_clean # NOTE: v_t=dx_t/dt=x_1-x_0, pointing from data to noise
            has_mse = packed_timesteps > 0
            mse = (packed_mse_preds - target[has_mse]) ** 2

        ce = None
        if ce_loss_indexes is not None:
            packed_ce_preds = self.language_model.lm_head(last_hidden_state[ce_loss_indexes])
            ce = F.cross_entropy(packed_ce_preds, packed_label_ids, reduction="none")

        return dict(mse=mse, ce=ce)


    def prepare_prompts(self, curr_kvlens, curr_rope, prompts, tokenizer, new_token_ids):
        packed_text_ids = list()
        packed_text_position_ids = list()
        text_token_lens = list()
        packed_text_indexes = list()
        packed_key_value_indexes = list()

        curr = 0
        newlens, new_rope = list(), list()
        for prompt, curr_kvlen, curr_position_id in zip(prompts, curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            # A prompt may come as token ids: RL rollouts feed a text the model drew back as the ids it drew,
            # which re-encoding its string does not always reproduce.
            text_ids = list(prompt) if isinstance(prompt, (list, tuple)) else tokenizer.encode(prompt)
            text_ids = [new_token_ids['bos_token_id']] + text_ids + [new_token_ids['eos_token_id']]
            text_token_lens.append(len(text_ids))
            packed_text_ids.extend(text_ids)
            packed_text_position_ids.extend(range(curr_position_id, curr_position_id + len(text_ids)))
            packed_text_indexes.extend(range(curr, curr + len(text_ids)))
            newlens.append(curr_kvlen + len(text_ids))
            new_rope.append(curr_position_id + len(text_ids))
            curr += len(text_ids)

        generation_input = {
            "text_token_lens": torch.tensor(text_token_lens, dtype=torch.int),
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_position_ids": torch.tensor(packed_text_position_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
        }

        return generation_input, newlens, new_rope

    @torch.no_grad
    def forward_cache_update_text(
        self,
        past_key_values: NaiveCache,
        packed_text_ids: torch.IntTensor,
        packed_text_position_ids: torch.LongTensor,
        text_token_lens: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_key_value_indexes: torch.LongTensor,
        key_values_lens: torch.IntTensor,
    ):
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)

        extra_inputs = {}
        if self.use_moe:
            extra_inputs = {"mode": "und"}

        output = self.language_model.forward_inference(
            packed_query_sequence=packed_text_embedding,
            query_lens=text_token_lens,
            packed_query_position_ids=packed_text_position_ids,
            packed_query_indexes=packed_text_indexes,
            past_key_values=past_key_values,
            packed_key_value_indexes=packed_key_value_indexes,
            key_values_lens=key_values_lens,
            update_past_key_values=True,
            is_causal=True,
            **extra_inputs,
        )
        past_key_values = output.past_key_values

        return past_key_values

    def prepare_vit_images(self, curr_kvlens, curr_rope, images, transforms, new_token_ids):
        packed_vit_token_indexes = list()
        vit_token_seqlens, packed_vit_tokens, packed_vit_position_ids = list(), list(), list()
        packed_text_ids, packed_text_indexes = list(), list()
        packed_seqlens, packed_position_ids, packed_indexes = list(), list(), list()
        packed_key_value_indexes = list()

        _curr = curr = 0
        newlens, new_rope = list(), list()
        for image, curr_kvlen, curr_position_id in zip(images, curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            packed_text_ids.append(new_token_ids['start_of_image'])
            packed_text_indexes.append(_curr)
            packed_indexes.append(curr)
            curr += 1
            _curr += 1

            image_tensor = transforms(image)
            vit_position_ids = self.get_flattened_position_ids(
                image_tensor.size(1), image_tensor.size(2), 
                self.vit_patch_size, 
                max_num_patches_per_side=self.vit_max_num_patch_per_side
            )
            vit_tokens = patchify(image_tensor, self.vit_patch_size)
            packed_vit_tokens.append(vit_tokens)
            num_img_tokens = vit_tokens.shape[0]
            packed_vit_position_ids.append(vit_position_ids)
            vit_token_seqlens.append(num_img_tokens)
            packed_vit_token_indexes.extend(range(_curr, _curr + num_img_tokens))
            packed_indexes.extend(range(curr, curr + num_img_tokens))
            curr += num_img_tokens
            _curr += num_img_tokens

            packed_text_ids.append(new_token_ids['end_of_image'])
            packed_text_indexes.append(_curr)
            packed_indexes.append(curr)
            curr += 1
            _curr += 1

            packed_position_ids.extend([curr_position_id] * (num_img_tokens + 2))
            packed_seqlens.append(num_img_tokens + 2)
            newlens.append(curr_kvlen + num_img_tokens + 2)
            new_rope.append(curr_position_id + 1)

        generation_input = {
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "vit_token_seqlens": torch.tensor(vit_token_seqlens, dtype=torch.int),
            "packed_vit_tokens": torch.cat(packed_vit_tokens, dim=0),
            "packed_vit_position_ids": torch.cat(packed_vit_position_ids, dim=0),
            "packed_vit_token_indexes": torch.tensor(packed_vit_token_indexes, dtype=torch.long),
            "packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "packed_seqlens": torch.tensor(packed_seqlens, dtype=torch.int),
            "packed_indexes": torch.tensor(packed_indexes, dtype=torch.long),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
        }

        return generation_input, newlens, new_rope

    @torch.no_grad
    def forward_cache_update_vit(
        self,
        past_key_values: NaiveCache,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_vit_tokens: torch.Tensor,
        packed_vit_token_indexes: torch.LongTensor,
        packed_vit_position_ids: torch.LongTensor,
        vit_token_seqlens: torch.IntTensor,
        packed_position_ids: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        packed_indexes: torch.LongTensor,
        packed_key_value_indexes: torch.LongTensor,
        key_values_lens: torch.IntTensor,
    ):
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros((sum(packed_seqlens), self.hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        cu_seqlens = torch.nn.functional.pad(torch.cumsum(vit_token_seqlens, dim=0), (1, 0))
        cu_seqlens = cu_seqlens.to(torch.int32)
        max_seqlen = torch.max(vit_token_seqlens).item()
        packed_vit_token_embed = self.vit_model(
            packed_pixel_values=packed_vit_tokens, 
            packed_flattened_position_ids=packed_vit_position_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        packed_vit_token_embed = self.connector(packed_vit_token_embed)
        pos_emb = self.vit_pos_embed(packed_vit_position_ids)
        packed_vit_token_embed = packed_vit_token_embed + pos_emb
        if packed_vit_token_embed.dtype != packed_sequence.dtype:
            packed_vit_token_embed = packed_vit_token_embed.to(packed_sequence.dtype)
        packed_sequence[packed_vit_token_indexes] = packed_vit_token_embed

        extra_inputs = {}
        if self.use_moe:
            extra_inputs = {"mode": "und"}

        output = self.language_model.forward_inference(
            packed_query_sequence=packed_sequence,
            query_lens=packed_seqlens,
            packed_query_position_ids=packed_position_ids,
            packed_query_indexes=packed_indexes,
            past_key_values=past_key_values,
            packed_key_value_indexes=packed_key_value_indexes,
            key_values_lens=key_values_lens,
            update_past_key_values=True,
            is_causal=False,
            **extra_inputs,
        )
        past_key_values = output.past_key_values

        return past_key_values

    def prepare_vae_images(self, curr_kvlens, curr_rope, images, transforms, new_token_ids, timestep=0):
        patchified_vae_latent_shapes, packed_vae_position_ids = list(), list()
        packed_vae_token_indexes = list()
        packed_text_ids, packed_text_indexes = list(), list()
        packed_seqlens, packed_position_ids, packed_indexes = list(), list(), list()
        packed_key_value_indexes = list()

        _curr = curr = 0
        vae_image_tensors = list()
        newlens, new_rope = list(), list()
        for image, curr_kvlen, curr_position_id in zip(images, curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            packed_text_ids.append(new_token_ids['start_of_image'])
            packed_text_indexes.append(_curr)
            packed_indexes.append(curr)
            curr += 1
            _curr += 1

            image_tensor = transforms(image)
            vae_image_tensors.append(image_tensor)
            vae_posiiton_ids = self.get_flattened_position_ids(
                image_tensor.size(1), image_tensor.size(2),
                self.latent_downsample, 
                max_num_patches_per_side=self.max_latent_size
            )
            packed_vae_position_ids.append(vae_posiiton_ids)
            H, W = image_tensor.shape[1:]
            h = H // self.latent_downsample
            w = W // self.latent_downsample
            patchified_vae_latent_shapes.append((h, w))

            num_img_tokens = w * h
            packed_vae_token_indexes.extend(range(_curr, _curr + num_img_tokens))
            packed_indexes.extend(range(curr, curr + num_img_tokens))
            curr += num_img_tokens
            _curr += num_img_tokens

            packed_text_ids.append(new_token_ids['end_of_image'])
            packed_text_indexes.append(_curr)
            packed_indexes.append(curr)
            curr += 1
            _curr += 1

            packed_position_ids.extend([curr_position_id] * (num_img_tokens + 2))
            packed_seqlens.append(num_img_tokens + 2)
            newlens.append(curr_kvlen + num_img_tokens + 2)
            new_rope.append(curr_position_id + 1)

        image_sizes = [item.shape for item in vae_image_tensors]
        max_image_size = [max(item) for item in list(zip(*image_sizes))]
        padded_images = torch.zeros(size=(len(vae_image_tensors), *max_image_size))
        for i, image_tensor in enumerate(vae_image_tensors):
            padded_images[i, :, :image_tensor.shape[1], :image_tensor.shape[2]] = image_tensor

        generation_input = {
            "padded_images": padded_images,
            "patchified_vae_latent_shapes": patchified_vae_latent_shapes,
            "packed_vae_position_ids": torch.cat(packed_vae_position_ids, dim=0),
            "packed_timesteps": torch.tensor([timestep]),
            "packed_vae_token_indexes": torch.tensor(packed_vae_token_indexes, dtype=torch.long),
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "packed_seqlens": torch.tensor(packed_seqlens, dtype=torch.int),
            "packed_indexes": torch.tensor(packed_indexes, dtype=torch.long),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
        }

        return generation_input, newlens, new_rope

    @torch.no_grad
    def forward_cache_update_vae(
        self,
        vae_model,
        past_key_values: NaiveCache,
        padded_images: torch.Tensor,
        patchified_vae_latent_shapes: List,
        packed_vae_position_ids: torch.LongTensor,
        packed_timesteps: torch.Tensor,
        packed_vae_token_indexes: torch.LongTensor,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_position_ids: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        packed_indexes: torch.LongTensor,
        key_values_lens: torch.IntTensor,
        packed_key_value_indexes: torch.Tensor,
    ):
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros((sum(packed_seqlens), self.hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        # Accelerate's dispatch hooks move tensor arguments to the execution
        # device but preserve their dtype.  Image transforms produce FP32,
        # while inference checkpoints commonly store the VAE in BF16.  CUDA
        # autocast cannot repair this when the VAE is dispatched through a
        # hook, so align the input explicitly before the first convolution.
        vae_parameter = next(vae_model.parameters())
        padded_images = padded_images.to(
            device=vae_parameter.device,
            dtype=vae_parameter.dtype,
        )
        padded_latent = vae_model.encode(padded_images)

        p = self.latent_patch_size
        packed_latent = list()
        for latent, (h, w) in zip(padded_latent, patchified_vae_latent_shapes):
            latent = latent[:, :h * p, :w * p].reshape(self.latent_channel, h, p, w, p)
            latent = torch.einsum("chpwq->hwpqc", latent).reshape(-1, p * p * self.latent_channel)
            packed_latent.append(latent)
        packed_latent = torch.cat(packed_latent, dim=0)
        packed_pos_embed = self.latent_pos_embed(packed_vae_position_ids)
        packed_timestep_embeds = self.time_embedder(packed_timesteps)
        packed_latent = self.vae2llm(packed_latent) + packed_timestep_embeds + packed_pos_embed
        if packed_latent.dtype != packed_sequence.dtype:
            packed_latent = packed_latent.to(packed_sequence.dtype)
        packed_sequence[packed_vae_token_indexes] = packed_latent

        extra_inputs = {}
        if self.use_moe:
            extra_inputs = {
                "mode": "gen",
                "packed_vae_token_indexes": packed_vae_token_indexes,
                "packed_text_indexes": packed_text_indexes
            }

        output = self.language_model.forward_inference(
            packed_query_sequence=packed_sequence,
            query_lens=packed_seqlens,
            packed_query_position_ids=packed_position_ids,
            packed_query_indexes=packed_indexes,
            past_key_values=past_key_values,
            key_values_lens=key_values_lens,
            packed_key_value_indexes=packed_key_value_indexes,
            update_past_key_values=True,
            is_causal=False,
            **extra_inputs,
        )
        past_key_values = output.past_key_values

        return past_key_values

    def prepare_vae_latent(self, curr_kvlens, curr_rope, image_sizes, new_token_ids):
        packed_text_ids, packed_text_indexes = list(), list()
        packed_vae_position_ids, packed_vae_token_indexes, packed_init_noises = list(), list(), list()
        packed_position_ids, packed_seqlens, packed_indexes = list(), list(), list()
        packed_key_value_indexes = list()

        query_curr = curr = 0
        for (H, W), curr_kvlen, curr_position_id in zip(image_sizes, curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            packed_text_ids.append(new_token_ids['start_of_image'])
            packed_text_indexes.append(query_curr)
            packed_indexes.append(curr)
            curr += 1
            query_curr += 1

            vae_posiiton_ids = self.get_flattened_position_ids(
                H, W,
                self.latent_downsample, 
                max_num_patches_per_side=self.max_latent_size
            )
            packed_vae_position_ids.append(vae_posiiton_ids)

            h, w = H // self.latent_downsample, W // self.latent_downsample
            num_image_tokens = h * w
            packed_init_noises.append(
                torch.randn(num_image_tokens, self.latent_channel * self.latent_patch_size ** 2)
            )
            packed_vae_token_indexes.extend(range(query_curr, query_curr + num_image_tokens))
            packed_indexes.extend(range(curr, curr + num_image_tokens))
            curr += num_image_tokens
            query_curr += num_image_tokens

            packed_text_ids.append(new_token_ids['end_of_image'])
            packed_text_indexes.append(query_curr)
            packed_indexes.append(curr)
            curr += 1
            query_curr += 1

            packed_position_ids.extend([curr_position_id] * (num_image_tokens + 2))
            packed_seqlens.append(num_image_tokens + 2)

        generation_input = {
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "packed_init_noises": torch.cat(packed_init_noises, dim=0),
            "packed_vae_position_ids": torch.cat(packed_vae_position_ids, dim=0),
            "packed_vae_token_indexes": torch.tensor(packed_vae_token_indexes, dtype=torch.long),
            "packed_seqlens": torch.tensor(packed_seqlens, dtype=torch.int),
            "packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
            "packed_indexes": torch.tensor(packed_indexes, dtype=torch.long),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
        }

        return generation_input

    def prepare_vae_latent_cfg(self, curr_kvlens, curr_rope, image_sizes):
        packed_position_ids, packed_indexes, packed_key_value_indexes = list(), list(), list()

        query_curr = curr = 0
        for (H, W), curr_kvlen, curr_position_id in zip(image_sizes, curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            curr += curr_kvlen

            packed_indexes.append(curr)
            curr += 1
            query_curr += 1

            h, w = H // self.latent_downsample, W // self.latent_downsample
            num_image_tokens = h * w
            packed_indexes.extend(range(curr, curr + num_image_tokens))
            curr += num_image_tokens
            query_curr += num_image_tokens

            packed_indexes.append(curr)
            curr += 1
            query_curr += 1

            packed_position_ids.extend([curr_position_id] * (num_image_tokens + 2))

        generation_input = {
            "cfg_packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "cfg_key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
            "cfg_packed_query_indexes": torch.tensor(packed_indexes, dtype=torch.long),
            "cfg_packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
        }

        return generation_input

    @torch.no_grad
    def generate_image(
        self,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_init_noises: torch.Tensor,
        packed_vae_position_ids: torch.LongTensor,
        packed_vae_token_indexes: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        packed_position_ids: torch.LongTensor,
        packed_indexes: torch.LongTensor,
        past_key_values: NaiveCache,
        key_values_lens: torch.IntTensor,
        packed_key_value_indexes: torch.LongTensor,
        num_timesteps: int = 24,
        timestep_shift: float = 1.0,
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
        cfg_interval: Optional[Tuple[float, float]] = [0, 1],
        # cfg_text
        cfg_text_scale: float = 1.0,
        cfg_text_packed_query_indexes: Optional[torch.LongTensor] = None,
        cfg_text_packed_position_ids: Optional[torch.LongTensor] = None,
        cfg_text_past_key_values: Optional[NaiveCache] = None,
        cfg_text_key_values_lens: Optional[torch.IntTensor] = None,
        cfg_text_packed_key_value_indexes: Optional[torch.LongTensor] = None,
        # cfg_img
        cfg_img_scale: float = 1.0,
        cfg_img_packed_query_indexes: Optional[torch.LongTensor] = None,
        cfg_img_packed_position_ids: Optional[torch.LongTensor] = None,
        cfg_img_past_key_values: Optional[NaiveCache] = None,
        cfg_img_key_values_lens: Optional[torch.IntTensor] = None,
        cfg_img_packed_key_value_indexes: Optional[torch.LongTensor] = None,
        cfg_type: str = "parallel",
        # cache_args
        enable_taylorseer=False,
        fast_draw=None,
    ):
        if fast_draw is not None and not enable_taylorseer:
            latents = _fast_draw.generate_image(
                self, fast_draw, packed_text_ids=packed_text_ids, packed_text_indexes=packed_text_indexes,
                packed_init_noises=packed_init_noises, packed_vae_position_ids=packed_vae_position_ids,
                packed_vae_token_indexes=packed_vae_token_indexes, packed_seqlens=packed_seqlens,
                packed_position_ids=packed_position_ids, packed_indexes=packed_indexes,
                past_key_values=past_key_values, key_values_lens=key_values_lens,
                packed_key_value_indexes=packed_key_value_indexes, num_timesteps=num_timesteps,
                timestep_shift=timestep_shift, cfg_renorm_min=cfg_renorm_min, cfg_renorm_type=cfg_renorm_type,
                cfg_interval=cfg_interval, cfg_text_scale=cfg_text_scale,
                cfg_text_packed_query_indexes=cfg_text_packed_query_indexes,
                cfg_text_packed_position_ids=cfg_text_packed_position_ids,
                cfg_text_past_key_values=cfg_text_past_key_values, cfg_text_key_values_lens=cfg_text_key_values_lens,
                cfg_text_packed_key_value_indexes=cfg_text_packed_key_value_indexes, cfg_img_scale=cfg_img_scale,
                cfg_img_packed_query_indexes=cfg_img_packed_query_indexes,
                cfg_img_packed_position_ids=cfg_img_packed_position_ids,
                cfg_img_past_key_values=cfg_img_past_key_values, cfg_img_key_values_lens=cfg_img_key_values_lens,
                cfg_img_packed_key_value_indexes=cfg_img_packed_key_value_indexes, cfg_type=cfg_type,
            )
            if latents is not None:
                return latents
        if enable_taylorseer:
            self.language_model.model.enable_taylorseer = True
            model_pred_cache_dic, model_pred_current = cache_init(self, num_timesteps)
            model_pred_text_cache_dic, model_pred_text_current = cache_init(self, num_timesteps)
            model_pred_img_cache_dic, model_pred_img_current = cache_init(self, num_timesteps)
        else:
            self.language_model.model.enable_taylorseer = False
            model_pred_cache_dic, model_pred_current = None, None
            model_pred_text_cache_dic, model_pred_text_current = None, None
            model_pred_img_cache_dic, model_pred_img_current = None, None
    
        x_t = packed_init_noises

        timesteps = torch.linspace(1, 0, num_timesteps, device=x_t.device)
        timesteps = timestep_shift * timesteps / (1 + (timestep_shift - 1) * timesteps)
        dts =  timesteps[:-1] - timesteps[1:]
        timesteps = timesteps[:-1]

        for i, t in tqdm(enumerate(timesteps), total=len(timesteps)):

            timestep = torch.tensor([t] * x_t.shape[0], device=x_t.device)
            if t > cfg_interval[0] and t <= cfg_interval[1]:
                cfg_text_scale_ = cfg_text_scale
                cfg_img_scale_ = cfg_img_scale
            else:
                cfg_text_scale_ = 1.0
                cfg_img_scale_ = 1.0
            v_t = self._forward_flow(
                x_t=x_t,
                timestep=timestep, 
                packed_vae_token_indexes=packed_vae_token_indexes,
                packed_vae_position_ids=packed_vae_position_ids,
                packed_text_ids=packed_text_ids,
                packed_text_indexes=packed_text_indexes,
                packed_position_ids=packed_position_ids,
                packed_indexes=packed_indexes,
                packed_seqlens=packed_seqlens,
                key_values_lens=key_values_lens,
                past_key_values=past_key_values,
                packed_key_value_indexes=packed_key_value_indexes,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
                # cfg_text
                cfg_text_scale=cfg_text_scale_,
                cfg_text_packed_position_ids=cfg_text_packed_position_ids,
                cfg_text_packed_query_indexes=cfg_text_packed_query_indexes,
                cfg_text_key_values_lens=cfg_text_key_values_lens,
                cfg_text_past_key_values=cfg_text_past_key_values,
                cfg_text_packed_key_value_indexes=cfg_text_packed_key_value_indexes,
                # cfg_img
                cfg_img_scale=cfg_img_scale_,
                cfg_img_packed_position_ids=cfg_img_packed_position_ids,
                cfg_img_packed_query_indexes=cfg_img_packed_query_indexes,
                cfg_img_key_values_lens=cfg_img_key_values_lens,
                cfg_img_past_key_values=cfg_img_past_key_values,
                cfg_img_packed_key_value_indexes=cfg_img_packed_key_value_indexes,
                cfg_type=cfg_type,
                # cache
                model_pred_cache_dic=model_pred_cache_dic,
                model_pred_current=model_pred_current,
                model_pred_text_cache_dic=model_pred_text_cache_dic,
                model_pred_text_current=model_pred_text_current,
                model_pred_img_cache_dic=model_pred_img_cache_dic,
                model_pred_img_current=model_pred_img_current,
            )

            x_t = x_t - v_t.to(x_t.device) * dts[i] # velocity pointing from data to noise
        
        if enable_taylorseer:
            del model_pred_cache_dic, model_pred_current
            del model_pred_text_cache_dic, model_pred_text_current
            del model_pred_img_cache_dic, model_pred_img_current

        unpacked_latent = x_t.split((packed_seqlens - 2).tolist())
        return unpacked_latent

    @torch.no_grad
    def _forward_flow(
        self,
        x_t: torch.Tensor,
        timestep: torch.LongTensor,
        packed_vae_token_indexes: torch.LongTensor,
        packed_vae_position_ids: torch.LongTensor,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        packed_indexes: torch.LongTensor,
        packed_position_ids: torch.LongTensor,
        packed_seqlens: torch.IntTensor,
        key_values_lens: torch.IntTensor,
        past_key_values: NaiveCache,
        packed_key_value_indexes: torch.LongTensor,
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
        # cfg_text
        cfg_text_scale: float = 1.0,
        cfg_text_packed_position_ids: Optional[torch.LongTensor] = None,
        cfg_text_packed_query_indexes: Optional[torch.LongTensor] = None,
        cfg_text_key_values_lens: Optional[torch.Tensor] = None,
        cfg_text_past_key_values: Optional[NaiveCache] = None,
        cfg_text_packed_key_value_indexes: Optional[torch.LongTensor] = None,
        # cfg_img
        cfg_img_scale: float = 1.0,
        cfg_img_packed_position_ids: Optional[torch.LongTensor] = None,
        cfg_img_packed_query_indexes: Optional[torch.LongTensor] = None,
        cfg_img_key_values_lens: Optional[torch.Tensor] = None,
        cfg_img_past_key_values: Optional[NaiveCache] = None,
        cfg_img_packed_key_value_indexes: Optional[torch.LongTensor] = None,
        cfg_type: str = "parallel",
        # cache
        model_pred_cache_dic: Optional[Dict[str, Any]] = None,
        model_pred_current: Optional[int] = None,
        model_pred_text_cache_dic: Optional[Dict[str, Any]] = None,
        model_pred_text_current: Optional[int] = None,
        model_pred_img_cache_dic: Optional[Dict[str, Any]] = None,
        model_pred_img_current: Optional[int] = None,
    ):
        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros((sum(packed_seqlens), self.hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        assert timestep.unique().shape[0] == 1
        packed_pos_embed = self.latent_pos_embed(packed_vae_position_ids)
        packed_timestep_embeds = self.time_embedder(timestep)
        x_t = self.vae2llm(x_t) + packed_timestep_embeds + packed_pos_embed
        if x_t.dtype != packed_sequence.dtype:
            x_t = x_t.to(packed_sequence.dtype)
        packed_sequence[packed_vae_token_indexes] = x_t

        extra_inputs = {}
        if self.use_moe:
            extra_inputs = {
                "mode": "gen",
                "packed_vae_token_indexes": packed_vae_token_indexes,
                "packed_text_indexes": packed_text_indexes
            }
        
        if self.language_model.model.enable_taylorseer:
            self.language_model.model.cache_dic = model_pred_cache_dic
            self.language_model.model.current = model_pred_current

        output = self.language_model.forward_inference(
            packed_query_sequence=packed_sequence,
            query_lens=packed_seqlens,
            packed_query_position_ids=packed_position_ids,
            packed_query_indexes=packed_indexes,
            past_key_values=past_key_values,
            key_values_lens=key_values_lens,
            packed_key_value_indexes=packed_key_value_indexes,
            update_past_key_values=False,
            is_causal=False,
            **extra_inputs,
        )
        v_t = self.llm2vae(output.packed_query_sequence)
        v_t = v_t[packed_vae_token_indexes]

        if cfg_text_scale > 1.0:
            if self.language_model.model.enable_taylorseer:
                self.language_model.model.cache_dic = model_pred_text_cache_dic
                self.language_model.model.current = model_pred_text_current
            cfg_text_output = self.language_model.forward_inference(
                packed_query_sequence=packed_sequence,
                query_lens=packed_seqlens,
                packed_query_position_ids=cfg_text_packed_position_ids,
                packed_query_indexes=cfg_text_packed_query_indexes,
                past_key_values=cfg_text_past_key_values,
                key_values_lens=cfg_text_key_values_lens,
                packed_key_value_indexes=cfg_text_packed_key_value_indexes,
                update_past_key_values=False,
                is_causal=False,
                **extra_inputs,
            )
            cfg_text_v_t = self.llm2vae(cfg_text_output.packed_query_sequence)
            cfg_text_v_t = cfg_text_v_t[packed_vae_token_indexes]

        if cfg_img_scale > 1.0:
            if self.language_model.model.enable_taylorseer:
                self.language_model.model.cache_dic = model_pred_img_cache_dic
                self.language_model.model.current = model_pred_img_current
            cfg_img_output = self.language_model.forward_inference(
                packed_query_sequence=packed_sequence,
                query_lens=packed_seqlens,
                packed_query_position_ids=cfg_img_packed_position_ids,
                packed_query_indexes=cfg_img_packed_query_indexes,
                past_key_values=cfg_img_past_key_values,
                key_values_lens=cfg_img_key_values_lens,
                packed_key_value_indexes=cfg_img_packed_key_value_indexes,
                update_past_key_values=False,
                is_causal=False,
                **extra_inputs,
            )
            cfg_img_v_t = self.llm2vae(cfg_img_output.packed_query_sequence)
            cfg_img_v_t = cfg_img_v_t[packed_vae_token_indexes]

        return _combine_cfg(
            v_t,
            cfg_text_v_t if cfg_text_scale > 1.0 else None,
            cfg_img_v_t if cfg_img_scale > 1.0 else None,
            cfg_text_scale, cfg_img_scale, cfg_renorm_type, cfg_renorm_min,
        )

    def latent_noise(self, image_size):
        """The packed_init_noises prepare_vae_latent draws for one image."""
        H, W = image_size
        h, w = H // self.latent_downsample, W // self.latent_downsample
        return torch.randn(h * w, self.latent_channel * self.latent_patch_size ** 2)

    def _image_batch_layout(self, images, branches, new_token_ids, device):
        """Packing of one generate_image_batch forward pass: one query
        sequence per (branch, image), in that order, each laid out as
        prepare_vae_latent lays out one image and attending to that branch's
        context of that image only."""
        num_layers = self.config.llm_config.num_hidden_layers
        query_lens, key_values_lens, position_ids = [], [], []
        query_indexes, key_value_indexes = [], []
        text_ids, text_indexes, vae_indexes, vae_sources = [], [], [], []
        keys = {layer: [] for layer in range(num_layers)}
        values = {layer: [] for layer in range(num_layers)}
        offsets = [0]
        for image in images:
            offsets.append(offsets[-1] + image["num_tokens"])
        curr = query_curr = 0
        for branch in branches:
            for index, image in enumerate(images):
                cache, kv_len, rope = image["contexts"][branch]
                kv_len = int(kv_len)
                if cache.key_cache[0].shape[0] != kv_len:
                    raise ValueError("generate_image_batch needs each context cache to hold exactly its kv_lens")
                for layer in range(num_layers):
                    keys[layer].append(cache.key_cache[layer])
                    values[layer].append(cache.value_cache[layer])
                key_value_indexes.append(torch.arange(curr, curr + kv_len))
                curr += kv_len
                tokens = image["num_tokens"]
                text_ids += [new_token_ids['start_of_image'], new_token_ids['end_of_image']]
                text_indexes += [query_curr, query_curr + tokens + 1]
                vae_indexes.append(torch.arange(query_curr + 1, query_curr + 1 + tokens))
                vae_sources.append(torch.arange(offsets[index], offsets[index] + tokens))
                query_indexes.append(torch.arange(curr, curr + tokens + 2))
                curr += tokens + 2
                query_curr += tokens + 2
                query_lens.append(tokens + 2)
                key_values_lens.append(kv_len)
                position_ids += [int(rope)] * (tokens + 2)
        past = NaiveCache(num_layers)
        for layer in range(num_layers):
            past.key_cache[layer] = torch.cat(keys[layer], dim=0)
            past.value_cache[layer] = torch.cat(values[layer], dim=0)

        def on_device(values_, dtype):
            return torch.as_tensor(values_, dtype=dtype).to(device)

        return {
            "past_key_values": past,
            "query_lens": on_device(query_lens, torch.int),
            "key_values_lens": on_device(key_values_lens, torch.int),
            "packed_position_ids": on_device(position_ids, torch.long),
            "packed_query_indexes": torch.cat(query_indexes).to(device),
            "packed_key_value_indexes": torch.cat(key_value_indexes).to(device),
            "packed_text_ids": on_device(text_ids, torch.long),
            "packed_text_indexes": on_device(text_indexes, torch.long),
            "packed_vae_token_indexes": torch.cat(vae_indexes).to(device),
            "vae_sources": torch.cat(vae_sources).to(device),
            "sequence_tokens": [image["num_tokens"] for _ in branches for image in images],
            "total_query": query_curr,
        }

    @torch.no_grad
    def generate_image_batch(
        self,
        images,
        new_token_ids,
        num_timesteps: int = 24,
        timestep_shift: float = 1.0,
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
        cfg_interval: Optional[Tuple[float, float]] = [0, 1],
        cfg_text_scale: float = 1.0,
        cfg_img_scale: float = 1.0,
        fast_draw=None,
    ):
        """generate_image for several images, each with its own contexts.

        images: one dict per image with "image_size" (H, W), "noise" (its
        packed_init_noises, see latent_noise) and "contexts": the
        (past_key_values, kv_len, rope) of its conditional, cfg_text and
        cfg_img contexts. Each step is one forward pass over every image and
        every CFG branch the step uses, each a separate sequence attending
        only to its own context, where generate_image runs one pass per
        branch for one image. Timesteps, the CFG schedule, the per-image CFG
        combination and renormalization and the Euler update are those of
        generate_image. Returns the latents in input order.
        """
        if fast_draw is not None:
            latents = _fast_draw.generate_image_batch(
                self, fast_draw, images, new_token_ids, num_timesteps=num_timesteps, timestep_shift=timestep_shift,
                cfg_renorm_min=cfg_renorm_min, cfg_renorm_type=cfg_renorm_type, cfg_interval=cfg_interval,
                cfg_text_scale=cfg_text_scale, cfg_img_scale=cfg_img_scale,
            )
            if latents is not None:
                return latents
        self.language_model.model.enable_taylorseer = False
        device = images[0]["contexts"][0][0].key_cache[0].device
        for image in images:
            H, W = image["image_size"]
            image["num_tokens"] = (H // self.latent_downsample) * (W // self.latent_downsample)
        vae_position_ids = torch.cat([
            self.get_flattened_position_ids(
                image["image_size"][0], image["image_size"][1],
                self.latent_downsample,
                max_num_patches_per_side=self.max_latent_size,
            )
            for image in images
        ]).to(device)
        x_ts = [image["noise"] for image in images]

        timesteps = torch.linspace(1, 0, num_timesteps, device=x_ts[0].device)
        timesteps = timestep_shift * timesteps / (1 + (timestep_shift - 1) * timesteps)
        dts = timesteps[:-1] - timesteps[1:]
        timesteps = timesteps[:-1]

        layout_branches, layout = None, None
        for i, t in enumerate(timesteps):
            if t > cfg_interval[0] and t <= cfg_interval[1]:
                cfg_text_scale_ = cfg_text_scale
                cfg_img_scale_ = cfg_img_scale
            else:
                cfg_text_scale_ = 1.0
                cfg_img_scale_ = 1.0
            branches = (0,) + ((1,) if cfg_text_scale_ > 1.0 else ()) + ((2,) if cfg_img_scale_ > 1.0 else ())
            if branches != layout_branches:
                layout = None  # free the previous merged contexts first
                layout = self._image_batch_layout(images, branches, new_token_ids, device)
                layout_branches = branches

            x_t = torch.cat(x_ts, dim=0)
            timestep = torch.tensor([t] * x_t.shape[0], device=x_t.device)
            packed_text_embedding = self.language_model.model.embed_tokens(layout["packed_text_ids"])
            packed_sequence = packed_text_embedding.new_zeros((layout["total_query"], self.hidden_size))
            packed_sequence[layout["packed_text_indexes"]] = packed_text_embedding
            packed_pos_embed = self.latent_pos_embed(vae_position_ids)
            packed_timestep_embeds = self.time_embedder(timestep)
            x_embed = self.vae2llm(x_t) + packed_timestep_embeds + packed_pos_embed
            if x_embed.dtype != packed_sequence.dtype:
                x_embed = x_embed.to(packed_sequence.dtype)
            packed_sequence[layout["packed_vae_token_indexes"]] = x_embed[layout["vae_sources"]]

            extra_inputs = {}
            if self.use_moe:
                extra_inputs = {
                    "mode": "gen",
                    "packed_vae_token_indexes": layout["packed_vae_token_indexes"],
                    "packed_text_indexes": layout["packed_text_indexes"],
                }
            output = self.language_model.forward_inference(
                packed_query_sequence=packed_sequence,
                query_lens=layout["query_lens"],
                packed_query_position_ids=layout["packed_position_ids"],
                packed_query_indexes=layout["packed_query_indexes"],
                past_key_values=layout["past_key_values"],
                key_values_lens=layout["key_values_lens"],
                packed_key_value_indexes=layout["packed_key_value_indexes"],
                update_past_key_values=False,
                is_causal=False,
                **extra_inputs,
            )
            v_all = self.llm2vae(output.packed_query_sequence)
            v_all = v_all[layout["packed_vae_token_indexes"]].split(layout["sequence_tokens"])
            per_branch = {
                branch: v_all[position * len(images):(position + 1) * len(images)]
                for position, branch in enumerate(branches)
            }
            for index in range(len(images)):
                v_t = _combine_cfg(
                    per_branch[0][index],
                    per_branch[1][index] if 1 in per_branch else None,
                    per_branch[2][index] if 2 in per_branch else None,
                    cfg_text_scale_, cfg_img_scale_, cfg_renorm_type, cfg_renorm_min,
                )
                x_ts[index] = x_ts[index] - v_t.to(x_ts[index].device) * dts[i]
        return x_ts


    def prepare_start_tokens(self, curr_kvlens, curr_rope, new_token_ids):
        packed_start_tokens, packed_key_value_indexes = list(), list()
        packed_query_position_ids = list()

        curr = 0
        for curr_kvlen, curr_position_id in zip(curr_kvlens, curr_rope):
            packed_key_value_indexes.extend(range(curr, curr + curr_kvlen))
            packed_start_tokens.append(new_token_ids['bos_token_id'])
            packed_query_position_ids.append(curr_position_id)
            curr += curr_kvlen

        generation_input = {
            "packed_start_tokens": torch.tensor(packed_start_tokens, dtype=torch.long),
            "packed_query_position_ids": torch.tensor(packed_query_position_ids, dtype=torch.long),
            "key_values_lens": torch.tensor(curr_kvlens, dtype=torch.int),
            "packed_key_value_indexes": torch.tensor(packed_key_value_indexes, dtype=torch.long),
        }

        return generation_input

    @torch.no_grad
    def generate_text(
        self,
        past_key_values: NaiveCache,
        packed_key_value_indexes: torch.LongTensor,
        key_values_lens: torch.IntTensor,
        packed_start_tokens: torch.LongTensor,
        packed_query_position_ids: torch.LongTensor,
        max_length: int,
        do_sample: bool = False,
        temperature: float = 1.0,
        end_token_id: int = None,
        forbidden_token_sequences=None,
        greedy_token_spans=None,
        valid_vocab_size: Optional[int] = None,
        top_p: float = 1.0,
        top_k: int = 0,
        runaway_window: int = 0,
        runaway_count: int = 0,
        runaway_prob: float = 0.0,
    ):
        """Decode up to max_length tokens after the prefilled cache.

        valid_vocab_size: ids at or above it have no tokenizer entry (the LM
        head is padded past the vocabulary); their logits are cut off before
        every step, so neither sampling nor greedy decoding can produce one.

        top_k, top_p: sampled steps draw from the top_k most likely ids
        (0: all), and among those from the smallest set whose renormalized
        probability reaches top_p (nucleus sampling; 1.0: all), as
        transformers' TopK and TopP warpers do.

        One sequence decodes through DecodeCache (no per-token cache rebuild
        or host sync; same attention inputs) unless BAGEL_FAST_DECODE=0.

        runaway_window, runaway_count, runaway_prob: with runaway_window > 0,
        decoding stops as soon as runaway_count of the last runaway_window
        sampled tokens of the first sequence each had probability below
        runaway_prob under the distribution they were drawn from. Text drifting
        into garbage draws nearly every token from a flat tail; ordinary text
        at T=1 draws such a token a few times per thousand.

        Afterwards self.last_text_stop says why the first sequence stopped:
        "eos" (it drew end_token_id), "length" (max_length tokens) or
        "runaway" (see above).
        """
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        if top_k < 0:
            raise ValueError(f"top_k must be non-negative, got {top_k}")
        if runaway_window and not (0 < runaway_count <= runaway_window and 0.0 < runaway_prob < 1.0):
            raise ValueError("runaway detection needs 0 < runaway_count <= runaway_window and runaway_prob in (0, 1)")
        runaway = (runaway_window, runaway_count, runaway_prob) if runaway_window > 0 and do_sample else None
        if (
            os.environ.get("BAGEL_FAST_DECODE", "1") != "0"
            and len(packed_start_tokens) == 1
            and past_key_values is not None
            and past_key_values.key_cache[0] is not None
            and past_key_values.key_cache[0].shape[0] == int(key_values_lens[0])
        ):
            return self._generate_text_single(
                past_key_values, key_values_lens, packed_start_tokens, packed_query_position_ids,
                max_length, do_sample, temperature, end_token_id,
                forbidden_token_sequences, greedy_token_spans, valid_vocab_size, top_p, top_k, runaway,
            )
        # The packed path rebuilds the caller's cache layer by layer; decode
        # into a copy so the caller's context stays as it was.
        past_key_values = copy.deepcopy(past_key_values)
        step = 0
        generated_sequence = []
        curr_tokens = packed_start_tokens
        generated_token_ids = [[] for _ in range(len(curr_tokens))]
        # Per-sample state: sampling remains enabled everywhere except after a
        # complete opening marker and through its complete closing marker.
        greedy_span_state = [False for _ in range(len(curr_tokens))]
        low_draws = deque(maxlen=runaway[0]) if runaway else None
        self.last_text_stop = "length"
        while step < max_length:
            generated_sequence.append(curr_tokens)
            for sample_index, token_id in enumerate(
                curr_tokens.detach().cpu().tolist()
            ):
                generated_token_ids[sample_index].append(int(token_id))
                greedy_span_state[sample_index] = _greedy_span_state(
                    generated_token_ids[sample_index], greedy_span_state[sample_index], greedy_token_spans
                )
            packed_text_embedding = self.language_model.model.embed_tokens(curr_tokens)
            query_lens = torch.ones_like(curr_tokens)
            packed_query_indexes = torch.cumsum(key_values_lens, dim=0) + torch.arange(
                0, len(key_values_lens), 
                device=key_values_lens.device, 
                dtype=key_values_lens.dtype
            )

            uppacked = list(packed_key_value_indexes.split(key_values_lens.tolist(), dim=0))
            for i in range(len(uppacked)):
                uppacked[i] += i
            packed_key_value_indexes = torch.cat(uppacked, dim=0)

            extra_inputs = {}
            if self.use_moe:
                extra_inputs = {"mode": "und"}

            output = self.language_model.forward_inference(
                packed_query_sequence=packed_text_embedding,
                query_lens=query_lens,
                packed_query_position_ids=packed_query_position_ids,
                packed_query_indexes=packed_query_indexes,
                past_key_values=past_key_values,
                key_values_lens=key_values_lens,
                packed_key_value_indexes=packed_key_value_indexes,
                update_past_key_values=True,
                is_causal=True,
                **extra_inputs,
            )
            past_key_values = output.past_key_values
            packed_query_sequence = output.packed_query_sequence
            pred_logits = self.language_model.lm_head(packed_query_sequence)
            if valid_vocab_size is not None:
                pred_logits = pred_logits[..., :valid_vocab_size]
            _mask_forbidden(pred_logits, generated_token_ids, forbidden_token_sequences)

            if do_sample:
                curr_tokens = torch.argmax(pred_logits, dim=-1)
                sampling_mask = torch.tensor(
                    [not state for state in greedy_span_state],
                    dtype=torch.bool,
                    device=pred_logits.device,
                )
                if sampling_mask.any():
                    probs = _truncate(nn.functional.softmax(
                        pred_logits[sampling_mask] / temperature, dim=-1
                    ), top_k, top_p)
                    curr_tokens[sampling_mask] = torch.multinomial(
                        probs, num_samples=1
                    ).squeeze(1)
            else:
                curr_tokens = torch.argmax(pred_logits, dim=-1)

            uppacked = list(packed_key_value_indexes.split(key_values_lens.tolist(), dim=0))
            for i in range(len(uppacked)):
                uppacked[i] = torch.cat(
                    [uppacked[i], torch.tensor([uppacked[i][-1] + 1], device=uppacked[i].device)], dim=0
                )
            packed_key_value_indexes = torch.cat(uppacked, dim=0)
            key_values_lens = key_values_lens + 1
            packed_query_position_ids = packed_query_position_ids + 1
            step += 1

            if end_token_id is not None and curr_tokens[0] == end_token_id: # only support batch=1
                self.last_text_stop = "eos"
                break
            if low_draws is not None and bool(sampling_mask[0]):
                low_draws.append(bool(probs[0, curr_tokens[0]] < runaway[2]))
                if sum(low_draws) >= runaway[1]:
                    self.last_text_stop = "runaway"
                    break

        output_device = generated_sequence[0].device
        return torch.stack([i.to(output_device) for i in generated_sequence], dim=0)

    def _generate_text_single(
        self, past_key_values, key_values_lens, packed_start_tokens, packed_query_position_ids,
        max_length, do_sample, temperature, end_token_id,
        forbidden_token_sequences, greedy_token_spans, valid_vocab_size, top_p=1.0, top_k=0, runaway=None,
    ):
        """generate_text for one sequence: same tokens, one host sync per token.

        Every decoding input lives on the cache's device, so the device hooks
        of a dispatched model move nothing, and the per-step bookkeeping of the
        packed path (index rebuilds, .item() per layer) is gone. The sampling
        ops are the packed path's for a one-row batch.
        """
        device = past_key_values.key_cache[0].device
        cache = DecodeCache(past_key_values, capacity=int(key_values_lens[0]) + max_length)
        key_values_lens = key_values_lens.to(device)
        packed_query_position_ids = packed_query_position_ids.to(device)
        query_lens = torch.ones(1, dtype=torch.long, device=device)
        curr_tokens = packed_start_tokens.to(device)
        token = int(packed_start_tokens[0])
        generated_token_ids = [[]]
        greedy = False
        extra_inputs = {"mode": "und"} if self.use_moe else {}
        step = 0
        low_draws = deque(maxlen=runaway[0]) if runaway else None
        self.last_text_stop = "length"
        while step < max_length:
            generated_token_ids[0].append(token)
            greedy = _greedy_span_state(generated_token_ids[0], greedy, greedy_token_spans)
            packed_text_embedding = self.language_model.model.embed_tokens(curr_tokens)
            output = self.language_model.forward_inference(
                packed_query_sequence=packed_text_embedding,
                query_lens=query_lens,
                packed_query_position_ids=packed_query_position_ids,
                packed_query_indexes=key_values_lens,
                past_key_values=cache,
                key_values_lens=key_values_lens,
                packed_key_value_indexes=None,
                update_past_key_values=True,
                is_causal=True,
                **extra_inputs,
            )
            cache.advance()
            pred_logits = self.language_model.lm_head(output.packed_query_sequence)
            if valid_vocab_size is not None:
                pred_logits = pred_logits[..., :valid_vocab_size]
            _mask_forbidden(pred_logits, generated_token_ids, forbidden_token_sequences)

            if do_sample and not greedy:
                probs = _truncate(nn.functional.softmax(pred_logits / temperature, dim=-1), top_k, top_p)
                curr_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                curr_tokens = torch.argmax(pred_logits, dim=-1)
            token = int(curr_tokens[0])
            key_values_lens = key_values_lens + 1
            packed_query_position_ids = packed_query_position_ids + 1
            step += 1

            if end_token_id is not None and token == end_token_id:
                self.last_text_stop = "eos"
                break
            if low_draws is not None and do_sample and not greedy:
                low_draws.append(bool(probs[0, token] < runaway[2]))
                if sum(low_draws) >= runaway[1]:
                    self.last_text_stop = "runaway"
                    break

        return torch.tensor(generated_token_ids[0], dtype=torch.long).unsqueeze(1)

    # for evaluation
    @torch.no_grad()
    def chat(
        self,
        tokenizer,
        new_token_ids,
        image_transform,
        images,
        prompt,
        max_length: int,
        do_sample: bool = False,
        temperature: float = 1.0,
    ):
        device = next(self.parameters()).device

        if isinstance(new_token_ids, dict):
            for k, v in new_token_ids.items():
                if torch.is_tensor(v):
                    new_token_ids[k] = v.to(device)
        elif torch.is_tensor(new_token_ids):
            new_token_ids = new_token_ids.to(device)

        # prefill
        past_key_values = NaiveCache(self.config.llm_config.num_hidden_layers)
        newlens = [0]
        new_rope = [0]

        # add images
        for image in images:
            generation_input, newlens, new_rope = self.prepare_vit_images(
                curr_kvlens=newlens,
                curr_rope=new_rope, 
                images=[image], 
                transforms=image_transform,
                new_token_ids=new_token_ids,
            )
            for k, v in generation_input.items():
                if torch.is_tensor(v):
                    generation_input[k] = v.to(device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.forward_cache_update_vit(past_key_values, **generation_input)

        # add text
        generation_input, newlens, new_rope = self.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope, 
            prompts=[prompt],
            tokenizer=tokenizer, 
            new_token_ids=new_token_ids,
        )
        for k, v in generation_input.items():
            if torch.is_tensor(v):
                generation_input[k] = v.to(device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.forward_cache_update_text(past_key_values, **generation_input)

        # decode
        generation_input = self.prepare_start_tokens(newlens, new_rope, new_token_ids)
        for k, v in generation_input.items():
            if torch.is_tensor(v):
                generation_input[k] = v.to(device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            unpacked_latent = self.generate_text(
                past_key_values=past_key_values,
                max_length=max_length,
                do_sample=do_sample,
                temperature=temperature,
                end_token_id=new_token_ids['eos_token_id'],
                **generation_input,
            )
        output = tokenizer.decode(unpacked_latent[:,0])
        output = output.split('<|im_end|>')[0].split('<|im_start|>')[1]

        return output


class _DecodeRow:
    """One sequence of a BatchTextDecoder: its slot, decoding settings and
    the state Bagel._generate_text_single keeps for it."""

    def __init__(self, key, slot, rope, start_token, max_length, end_token_id, do_sample, temperature,
                 top_p, top_k, forbidden_token_sequences, greedy_token_spans, valid_vocab_size, runaway, rng):
        self.key, self.slot = key, slot
        self.position = int(rope)
        self.token = int(start_token)
        self.history = []
        self.greedy = False
        self.steps = 0
        self.max_length = int(max_length)
        self.end_token_id = end_token_id
        self.do_sample, self.temperature, self.top_p, self.top_k = do_sample, temperature, top_p, top_k
        self.forbidden_token_sequences = forbidden_token_sequences
        self.greedy_token_spans = greedy_token_spans
        self.valid_vocab_size = valid_vocab_size
        self.runaway = runaway
        self.low_draws = deque(maxlen=runaway[0]) if runaway else None
        self.rng = rng
        self.generator = None
        self.sampled = []  # every drawn token, the final one included (BatchTextDecoder(record=True))
        self.logps = []

    def sampling_generator(self, device):
        """The generator this row samples with: its rng's stream on `device`,
        or the default generator (None) for a row without one."""
        if self.rng is None:
            return None
        if self.generator is None:
            self.generator = self.rng.generator(device)
        return self.generator


class BatchTextDecoder:
    """Bagel._generate_text_single for several sequences at once.

    Every step runs one forward pass over the next token of every active
    sequence (BatchDecodeCache keeps their contexts apart). Each sequence
    joins with its own prefilled context, settings and random stream and
    leaves when it stops, between steps, so sequences of different lengths
    never wait on each other. The sampling of a sequence is
    _generate_text_single's for it alone, in the same order, drawing from
    its own stream (`rng`, an object with generator(device) and
    store(generator), or None for the default generator); the batched
    matmuls round differently, so its tokens agree with a decode on its
    own up to that rounding.

    record=True also keeps, per sequence, every drawn token (the stop token
    included) with its fp32 log-probability under the distribution it was
    drawn from (the logits after masking and top-k/top-p, divided by the
    temperature; 0.0 for a greedy pick); pop_record(key) returns them once
    the sequence stopped. RL replays score exactly these tokens.

    fast_decode="lean" or "graphs" runs each step on a CUDA device with
    fewer host waits ("graphs" also replays the dense per-layer work from
    CUDA graphs; see fast_decode.py) and returns the same tokens, stops and
    log-probs; None, the default, runs the plain step.
    """

    def __init__(self, model, slots: int, record: bool = False, fast_decode: Optional[str] = None):
        self.model = model
        self.cache = BatchDecodeCache(model.config.llm_config.num_hidden_layers, slots)
        self.free = list(range(int(slots)))
        self.rows = {}  # key -> _DecodeRow, in the order the rows joined
        self.device = None
        self.record = bool(record)
        self.records = {}  # key -> {"tokens", "logps", "stop"} of stopped sequences (record=True)
        self.fast_decode = _fast_decode.check_level(fast_decode)
        self.graph_run = {}  # fast_decode="graphs" state of the steps since the decoder was last empty

    def pop_record(self, key):
        """The drawn tokens, their log-probs and the stop reason of a stopped sequence."""
        return self.records.pop(key)

    @property
    def active(self):
        return len(self.rows)

    def add(
        self,
        key,
        past_key_values: NaiveCache,
        kv_len: int,
        rope: int,
        start_token: int,
        max_length: int,
        end_token_id: int = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        forbidden_token_sequences=None,
        greedy_token_spans=None,
        valid_vocab_size: Optional[int] = None,
        runaway_window: int = 0,
        runaway_count: int = 0,
        runaway_prob: float = 0.0,
        rng=None,
    ):
        """Start decoding a prefilled context; arguments as generate_text."""
        if key in self.rows:
            raise ValueError(f"sequence {key!r} is already decoding")
        if not self.free:
            raise ValueError("BatchTextDecoder has no free slot")
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        if top_k < 0:
            raise ValueError(f"top_k must be non-negative, got {top_k}")
        if runaway_window and not (0 < runaway_count <= runaway_window and 0.0 < runaway_prob < 1.0):
            raise ValueError("runaway detection needs 0 < runaway_count <= runaway_window and runaway_prob in (0, 1)")
        if past_key_values is None or past_key_values.key_cache[0] is None:
            raise ValueError("BatchTextDecoder needs a prefilled context")
        if past_key_values.key_cache[0].shape[0] != int(kv_len):
            raise ValueError("BatchTextDecoder needs the context cache to hold exactly kv_len positions")
        slot = self.free.pop(0)
        try:
            self.cache.load(slot, past_key_values, reserve=int(max_length))
        except BaseException:  # out of memory growing the buffers, say: the slot stays free
            self.free.insert(0, slot)
            raise
        self.device = self.cache.key_buffers[0].device
        runaway = (runaway_window, runaway_count, runaway_prob) if runaway_window > 0 and do_sample else None
        if not self.rows:
            self.graph_run.clear()  # a new run of steps checks the model in full again
        self.rows[key] = _DecodeRow(
            key, slot, rope, start_token, max_length, end_token_id, do_sample, temperature, top_p, top_k,
            forbidden_token_sequences, greedy_token_spans, valid_vocab_size, runaway, rng,
        )

    def remove(self, key):
        """Stop decoding a sequence without a result."""
        row = self.rows.pop(key)
        self.free.append(row.slot)

    def clear(self):
        for key in list(self.rows):
            self.remove(key)

    @torch.no_grad()
    def step(self):
        """Decode one token of every active sequence. Returns (key, token
        ids, stop) for each sequence that stopped, in join order: the ids
        and stop reason _generate_text_single returns and sets."""
        if not self.rows:
            return []
        rows = list(self.rows.values())
        for row in rows:
            row.history.append(row.token)
            row.greedy = _greedy_span_state(row.history, row.greedy, row.greedy_token_spans)
        if self.fast_decode is not None and self.device.type == "cuda":
            return self._step_fast(rows)
        self.cache.select([row.slot for row in rows])
        tokens = torch.tensor([row.token for row in rows], dtype=torch.long, device=self.device)
        positions = torch.tensor([row.position for row in rows], dtype=torch.long, device=self.device)
        language_model = self.model.language_model
        output = language_model.forward_inference(
            packed_query_sequence=language_model.model.embed_tokens(tokens),
            query_lens=torch.ones_like(tokens),
            packed_query_position_ids=positions,
            packed_query_indexes=positions,  # unused: the cache places every row
            past_key_values=self.cache,
            key_values_lens=positions,
            packed_key_value_indexes=None,
            update_past_key_values=True,
            is_causal=True,
            **({"mode": "und"} if self.model.use_moe else {}),
        )
        self.cache.advance()
        logits = language_model.lm_head(output.packed_query_sequence)

        picks = []
        draw_logps = []
        for index, row in enumerate(rows):
            pred_logits = logits[index:index + 1]
            if row.valid_vocab_size is not None:
                pred_logits = pred_logits[..., :row.valid_vocab_size]
            _mask_forbidden(pred_logits, [row.history], row.forbidden_token_sequences)
            if row.do_sample and not row.greedy:
                probs = _truncate(nn.functional.softmax(pred_logits / row.temperature, dim=-1), row.top_k, row.top_p)
                token = torch.multinomial(
                    probs, num_samples=1, generator=row.sampling_generator(probs.device),
                ).squeeze(1)
                low = (probs[0, token] < row.runaway[2]) if row.runaway else torch.zeros_like(token, dtype=torch.bool)
                if self.record:
                    if row.top_k == 0 and row.top_p >= 1.0:
                        logp = torch.log_softmax(pred_logits.float() / row.temperature, dim=-1)[0, token[0]]
                    else:  # multinomial renormalizes what _truncate kept
                        kept = probs.float()
                        logp = torch.log(kept[0, token[0]] / kept.sum())
                    draw_logps.append(logp)
            else:
                token = torch.argmax(pred_logits, dim=-1)
                low = torch.zeros_like(token, dtype=torch.bool)
                if self.record:
                    draw_logps.append(torch.zeros((), device=pred_logits.device))
            picks.append(torch.stack([token[0], low[0].long()]).to(self.device))
        picks = torch.stack(picks).tolist()  # the step's one host sync
        draw_logps = torch.stack(draw_logps).tolist() if self.record else [None] * len(rows)
        return self._finish(rows, picks, draw_logps)

    def _step_fast(self, rows):
        """step() with one host wait (fast_decode): the inputs go up in one
        pinned copy, the attention metadata is built once for every layer,
        no mask reads the device, and the tokens, runaway flags and
        log-probs come back in one read. "graphs" replays the dense
        per-layer work from CUDA graphs when the model allows it."""
        logits = self._fast_logits(rows)
        return self._fast_finish(rows, [self._fast_draw(row, logits[index:index + 1]) for index, row in enumerate(rows)])

    def _fast_logits(self, rows):
        """The logits of one fast_decode step's forward pass, a row per row."""
        cache = self.cache
        slots = [row.slot for row in rows]
        host = torch.tensor(
            [[row.token for row in rows], [row.position for row in rows], slots, [cache.lengths[slot] for slot in slots]],
            dtype=torch.long, pin_memory=True,
        )
        devices = dict.fromkeys([self.device] + [buffer.device for buffer in cache.key_buffers.values()])
        on = {device: host.to(device, non_blocking=True) for device in devices}
        if type(cache).select is BatchDecodeCache.select:
            cache.select(slots, row_tensors={device: (on[device][2].int(), on[device][3].int()) for device in devices})
        else:  # a subclass with its own select (UniRL's paged KV) builds its own attention metadata
            cache.select(slots)
        tokens, positions = on[self.device][0], on[self.device][1]
        language_model = self.model.language_model
        hidden = None
        if self.fast_decode == "graphs":
            hidden = _fast_decode.graph_forward(language_model, self.graph_run, cache, tokens, positions)
        if hidden is None:
            hidden = language_model.forward_inference(
                packed_query_sequence=language_model.model.embed_tokens(tokens),
                query_lens=torch.ones_like(tokens),
                packed_query_position_ids=positions,
                packed_query_indexes=positions,  # unused: the cache places every row
                past_key_values=cache,
                key_values_lens=positions,
                packed_key_value_indexes=None,
                update_past_key_values=True,
                is_causal=True,
                **({"mode": "und"} if self.model.use_moe else {}),
            ).packed_query_sequence
        cache.advance()
        return language_model.lm_head(hidden)

    def _fast_draw(self, row, pred_logits):
        """step()'s draw for one row from its [1, vocab] logits, with every
        index a [1] tensor (a 0-dim CUDA index waits on the device): the
        token, whether it was a low draw (None without runaway detection)
        and its log-prob (None without record), all [1] tensors."""
        if row.valid_vocab_size is not None:
            pred_logits = pred_logits[..., :row.valid_vocab_size]
        _mask_forbidden(pred_logits, [row.history], row.forbidden_token_sequences)
        low = logp = None
        if row.do_sample and not row.greedy:
            probs = _truncate(nn.functional.softmax(pred_logits / row.temperature, dim=-1), row.top_k, row.top_p)
            token = torch.multinomial(
                probs, num_samples=1, generator=row.sampling_generator(probs.device),
            ).squeeze(1)
            if row.runaway:
                low = probs[0, token] < row.runaway[2]
            if self.record:
                if row.top_k == 0 and row.top_p >= 1.0:
                    logp = torch.log_softmax(pred_logits.float() / row.temperature, dim=-1)[0, token]
                else:  # multinomial renormalizes what _truncate kept
                    kept = probs.float()
                    logp = torch.log(kept[0, token] / kept.sum())
        else:
            token = torch.argmax(pred_logits, dim=-1)
            if self.record:
                logp = torch.zeros(1, device=pred_logits.device)
        return token, low, logp

    def _fast_finish(self, rows, draws):
        """Read every row's _fast_draw in the step's one host wait and
        commit them as step() does."""
        lows = [(index, low) for index, (_, low, _) in enumerate(draws) if low is not None]
        parts = [torch.cat([token for token, _, _ in draws])] + ([torch.cat([low for _, low in lows])] if lows else [])
        if self.record:
            parts.append(torch.cat([logp for _, _, logp in draws]))
        values = torch.cat([part.double() for part in parts]).tolist()  # the step's one host sync
        count = len(rows)
        flags = [False] * count
        for offset, (index, _) in enumerate(lows):
            flags[index] = bool(values[count + offset])
        draw_logps = values[count + len(lows):] if self.record else [None] * count
        return self._finish(rows, [(int(token), low) for token, low in zip(values[:count], flags)], draw_logps)

    def _finish(self, rows, picks, draw_logps):
        """Commit every row's (token, low draw) pick and log-prob; returns the
        rows that stopped as step() does."""
        finished = []
        for row, (token, low), logp in zip(rows, picks, draw_logps):
            row.token = token
            row.position += 1
            row.steps += 1
            if self.record:
                row.sampled.append(token)
                row.logps.append(logp)
            stop = None
            if row.end_token_id is not None and token == row.end_token_id:
                stop = "eos"
            elif row.runaway and not row.greedy:
                row.low_draws.append(bool(low))
                if sum(row.low_draws) >= row.runaway[1]:
                    stop = "runaway"
            if stop is None and row.steps >= row.max_length:
                stop = "length"
            if stop is not None:
                if row.generator is not None:
                    row.rng.store(row.generator)
                self.remove(row.key)
                if self.record:
                    self.records[row.key] = {"tokens": row.sampled, "logps": row.logps, "stop": stop}
                finished.append((row.key, row.history, stop))
        return finished


def _combine_cfg(v_t, cfg_text_v_t, cfg_img_v_t, cfg_text_scale, cfg_img_scale, cfg_renorm_type, cfg_renorm_min):
    """_forward_flow's classifier-free guidance for one image: cfg_text_v_t
    and cfg_img_v_t are given when their scale applies (> 1)."""
    if cfg_text_scale > 1.0:
        if cfg_renorm_type == "text_channel":
            v_t_text_ = cfg_text_v_t + cfg_text_scale * (v_t - cfg_text_v_t)
            norm_v_t = torch.norm(v_t, dim=-1, keepdim=True)
            norm_v_t_text_ = torch.norm(v_t_text_, dim=-1, keepdim=True)
            scale = (norm_v_t / (norm_v_t_text_ + 1e-8)).clamp(min=cfg_renorm_min, max=1.0)
            v_t_text = v_t_text_ * scale
            if cfg_img_scale > 1.0:
                v_t = cfg_img_v_t + cfg_img_scale * (v_t_text - cfg_img_v_t)
            else:
                v_t = v_t_text
        else:
            v_t_text_ = cfg_text_v_t + cfg_text_scale * (v_t - cfg_text_v_t)
            
            if cfg_img_scale > 1.0:
                v_t_ = cfg_img_v_t + cfg_img_scale * (v_t_text_ - cfg_img_v_t)
            else:
                v_t_ = v_t_text_

            # NOTE norm is computed over all dimensions, thus currently only supports batch_size = 1 with navit
            if cfg_renorm_type == "global":
                norm_v_t = torch.norm(v_t)
                norm_v_t_ = torch.norm(v_t_)
            elif cfg_renorm_type == "channel":
                norm_v_t = torch.norm(v_t, dim=-1, keepdim=True)
                norm_v_t_ = torch.norm(v_t_, dim=-1, keepdim=True)
            else:
                raise NotImplementedError(f"{cfg_renorm_type} is not suppoprted")
            scale = (norm_v_t / (norm_v_t_ + 1e-8)).clamp(min=cfg_renorm_min, max=1.0)
            v_t = v_t_ * scale
    else:
        # No CFG
        pass

    return v_t


def _greedy_span_state(history, state, greedy_token_spans):
    """Sampling stays on except after a complete opening marker and through
    its complete closing marker."""
    for open_sequence, close_sequence in greedy_token_spans or []:
        if (
            not state
            and len(history) >= len(open_sequence)
            and history[-len(open_sequence):] == list(open_sequence)
        ):
            state = True
        elif (
            state
            and len(history) >= len(close_sequence)
            and history[-len(close_sequence):] == list(close_sequence)
        ):
            state = False
    return state


def _mask_forbidden(pred_logits, generated_token_ids, forbidden_token_sequences):
    # Final-answer decoding can forbid complete control sequences such
    # as ``<tool_call>`` without suppressing shared pieces like ``<``
    # that are also needed by ``<think>`` and ``<response>``.  Mask
    # only the token that would complete a forbidden sequence.
    # An entry with a mask method (inferencer.ForbiddenStrings) masks by the
    # text the token would complete instead of by token ids.
    if not forbidden_token_sequences:
        return
    for sample_index in range(pred_logits.shape[0]):
        history = generated_token_ids[sample_index]
        for sequence in forbidden_token_sequences:
            mask = getattr(sequence, "mask", None)
            if mask is not None:
                mask(pred_logits, sample_index, history)
                continue
            if not sequence:
                continue
            prefix = sequence[:-1]
            if not prefix or (
                len(history) >= len(prefix)
                and history[-len(prefix):] == list(prefix)
            ):
                # fill_, not item assignment, which waits on the device to copy the value up.
                pred_logits[sample_index, sequence[-1]].fill_(torch.finfo(pred_logits.dtype).min)


def _truncate(probs, top_k, top_p):
    """Zero every id outside the top_k most likely (top_k > 0), then every id
    outside the smallest remaining set, taken in order of probability, whose
    share of the remaining mass reaches top_p; multinomial renormalizes the
    rest. The most likely id always stays. top_k <= 0 and top_p >= 1 return
    probs unchanged."""
    if top_k <= 0 and top_p >= 1.0:
        return probs
    sorted_probs, order = torch.sort(probs, dim=-1, descending=True)
    if top_k > 0:
        sorted_probs[..., top_k:] = 0
    if top_p < 1.0:
        mass = sorted_probs.cumsum(dim=-1)
        # An id stays while the mass ranked above it is still short of top_p.
        sorted_probs = sorted_probs.masked_fill(mass - sorted_probs >= top_p * mass[..., -1:], 0)
    return probs.scatter(-1, order, sorted_probs)
