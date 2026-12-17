# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import List, Dict, Optional, Union, Any

from PIL import Image
import torch

from data.data_utils import pil_img2rgb
from modeling.bagel import lora_addmm
from modeling.bagel.bagel import BatchTextDecoder
from modeling.bagel.qwen2_navit import NaiveCache
from prompt_protocol import (
    THINKMORPH_GENERATION_SYSTEM_PROMPT,
    requests_image_generation,
)



VLM_THINK_SYSTEM_PROMPT = THINKMORPH_GENERATION_SYSTEM_PROMPT
GEN_THINK_SYSTEM_PROMPT = THINKMORPH_GENERATION_SYSTEM_PROMPT


def _device_ids(ids, device):
    """Token ids as a long tensor on `device`, through pinned memory (a device copy of a list waits on the device)."""
    return torch.tensor(ids, dtype=torch.long, pin_memory=device.type == "cuda").to(device, non_blocking=True)


class ForbiddenStrings:
    """Text a decoded segment may not contain, in whatever tokenization.

    A token-id ban misses other tokenizations of the same text: after
    '</think' the '>' of the tag and the '<' of the next one merge ('><'
    'image' '_start' '>'), so the ids of '<image_start>' on its own ('<'
    'image' '_start' '>') never match. mask() instead removes every token that
    would complete one of the strings: a token containing it, or one that
    starts with its rest while the text so far ends with its beginning. The
    text is that of the raw token strings (byte-level BPE), so a string names
    a space as 'Ġ' and a newline as 'Ċ' ('</think>Ċ'); plain whitespace is
    refused, since it never occurs in that text.
    """

    def __init__(self, tokenizer, strings):
        self.strings = tuple(strings)
        for text in self.strings:
            if not text or any(c.isspace() for c in text):
                raise ValueError(f"ForbiddenStrings takes non-empty raw token text without whitespace, got {text!r}")
        vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
        self.token_text = [token or "" for token in vocab]
        self.always = sorted({i for i, token in enumerate(self.token_text) for text in self.strings if text in token})
        # (beginning the text so far ends with, ids that complete the string after it)
        self.after = []
        for text in self.strings:
            for cut in range(1, len(text)):
                rest = text[cut:]
                ids = [i for i, token in enumerate(self.token_text) if token.startswith(rest)]
                if ids:
                    self.after.append((text[:cut], ids))
        self.window = max(len(text) for text in self.strings)
        self.tensors = {}

    def _ids(self, key, ids, device):
        cached = self.tensors.get((key, device))
        if cached is None:
            cached = self.tensors[(key, device)] = _device_ids(ids, device)
        return cached

    def banned(self, history):
        """Ids that may not follow `history` (token ids, start token included)."""
        tail = ""
        for token_id in reversed(history):
            tail = self.token_text[token_id] + tail if token_id < len(self.token_text) else tail
            if len(tail) >= self.window:
                break
        groups = [("always", self.always)]
        groups += [(index, ids) for index, (start, ids) in enumerate(self.after) if tail.endswith(start)]
        return groups

    def mask(self, pred_logits, sample_index, history):
        lowest = torch.finfo(pred_logits.dtype).min
        for key, ids in self.banned(history):
            if ids:
                # index_fill_, not item assignment, which waits on the device to copy the value up.
                pred_logits[sample_index].index_fill_(0, self._ids(key, ids, pred_logits.device), lowest)


class RequiredOpenings:
    """Text a decoded segment must open with: one of `strings`, in whatever
    tokenization.

    Until the text after the start token holds one of the strings, mask()
    leaves only the tokens that keep it the beginning of one or complete one
    (the token may run past its end); after that it holds nothing. The text is
    that of the raw token strings, as in ForbiddenStrings ('Ġ' a space).
    """

    def __init__(self, tokenizer, strings):
        self.strings = tuple(strings)
        for text in self.strings:
            if not text or any(c.isspace() for c in text):
                raise ValueError(f"RequiredOpenings takes non-empty raw token text without whitespace, got {text!r}")
        vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
        self.token_text = [token or "" for token in vocab]
        self.window = max(len(text) for text in self.strings)
        self.masks = {}

    def opening(self, history):
        """The text after the start token (history[0]), cut once it is as long as the longest string."""
        text = ""
        for token_id in history[1:]:
            text += self.token_text[token_id] if token_id < len(self.token_text) else ""
            if len(text) >= self.window:
                break
        return text

    def allowed(self, text):
        """Ids that may follow the opening `text`, or None when it already holds a string (or can hold none)."""
        rests = [s[len(text):] for s in self.strings if s.startswith(text) and len(s) > len(text)]
        if not rests or any(text.startswith(s) for s in self.strings):
            return None
        return [i for i, token in enumerate(self.token_text)
                if token and any(rest.startswith(token) or token.startswith(rest) for rest in rests)]

    def mask(self, pred_logits, sample_index, history):
        text = self.opening(history)
        key = (text, pred_logits.shape[-1], pred_logits.device)
        if key not in self.masks:
            allowed = self.allowed(text)
            banned = None
            if allowed is not None:
                banned = torch.ones(pred_logits.shape[-1], dtype=torch.bool, device=pred_logits.device)
                banned.index_fill_(0, _device_ids(allowed, pred_logits.device), False)
            self.masks[key] = banned
        banned = self.masks[key]
        if banned is not None:
            pred_logits[sample_index, banned] = torch.finfo(pred_logits.dtype).min


class InterleaveInferencer:
    def __init__(self, model, vae_model, tokenizer, vae_transform, vit_transform, new_token_ids):
        self.model = model
        self.vae_model = vae_model
        self.tokenizer = tokenizer
        self.vae_transform = vae_transform
        self.vit_transform = vit_transform
        self.new_token_ids = new_token_ids
        self.fast_decode = None  # BatchTextDecoder's fast_decode for text_decoder(): None, "lean" or "graphs"
        self.fast_draw = None  # gen_image(_batch)'s fast_draw (fast_draw.py): None, "nosync", "fused" or "graphs"
        self.lora_addmm = False  # text_decoder() steps add LoRA updates in one addmm_ (lora_addmm.py; may round apart)

    def init_gen_context(self): 
        gen_context = {
            'kv_lens': [0],
            'ropes': [0],
            'past_key_values': NaiveCache(self.model.config.llm_config.num_hidden_layers),
        }
        return gen_context

    @torch.no_grad()
    def update_context_text(self, text, gen_context):
        # used for interleave data, currently only support 1 data inference, 

        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        generation_input, kv_lens, ropes = self.model.prepare_prompts(
            curr_kvlens=kv_lens,
            curr_rope=ropes, 
            prompts=[text],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )

        past_key_values = self.model.forward_cache_update_text(past_key_values, **generation_input)
        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values

        return gen_context

    @torch.no_grad()
    def update_context_text_batch(self, texts, gen_contexts):
        """update_context_text of several one-sequence contexts as one packed forward (11-14, RL rollouts'
        batched_prefill): their caches are concatenated, prefilled together (prepare_prompts packs one prompt per
        context, the varlen attention keeps them apart) and split back. Each context's cache object is updated in
        place as update_context_text updates it (new tensors, the old ones untouched). The contexts must be all
        empty or all prefilled; nothing is changed if the forward or the split fails."""
        def run(cache, kv_lens, ropes):
            generation_input, kv_lens, ropes = self.model.prepare_prompts(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                prompts=list(texts),
                tokenizer=self.tokenizer,
                new_token_ids=self.new_token_ids,
            )
            return self.model.forward_cache_update_text(cache, **generation_input), kv_lens, ropes

        return self._update_contexts_batch("update_context_text_batch", gen_contexts, run)

    @torch.no_grad()
    def update_context_image_batch(self, images, gen_contexts):
        """update_context_image(vae=True, vit=True) of several one-sequence contexts, one image each, as one packed
        VAE forward and one packed ViT forward (11-14, batched_prefill), as update_context_text_batch. The VAE pads
        its images to the largest one, so a caller that wants each latent as a lone image's gives same-size images."""
        def run(cache, kv_lens, ropes):
            generation_input, kv_lens, ropes = self.model.prepare_vae_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=list(images),
                transforms=self.vae_transform,
                new_token_ids=self.new_token_ids,
            )
            cache = self.model.forward_cache_update_vae(self.vae_model, cache, **generation_input)
            generation_input, kv_lens, ropes = self.model.prepare_vit_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=list(images),
                transforms=self.vit_transform,
                new_token_ids=self.new_token_ids,
            )
            return self.model.forward_cache_update_vit(cache, **generation_input), kv_lens, ropes

        return self._update_contexts_batch("update_context_image_batch", gen_contexts, run)

    def _update_contexts_batch(self, name, gen_contexts, run):
        caches = [context['past_key_values'] for context in gen_contexts]
        if len({id(cache) for cache in caches}) != len(caches):
            raise ValueError(f"{name}: two contexts share a cache")
        if any(len(context['kv_lens']) != 1 for context in gen_contexts):
            raise ValueError(f"{name}: one sequence per context")
        num_layers = caches[0].num_layers
        filled = [cache.key_cache[0] is not None for cache in caches]
        if any(filled) and not all(filled):
            raise ValueError(f"{name}: empty and prefilled contexts in one batch")
        combined = NaiveCache(num_layers)
        if all(filled):
            for layer in range(num_layers):
                combined.key_cache[layer] = torch.cat([cache.key_cache[layer] for cache in caches])
                combined.value_cache[layer] = torch.cat([cache.value_cache[layer] for cache in caches])
        out, kv_lens, ropes = run(combined,
                                  [context['kv_lens'][0] for context in gen_contexts],
                                  [context['ropes'][0] for context in gen_contexts])
        del combined
        offsets = [0]
        for length in kv_lens:
            offsets.append(offsets[-1] + length)
        keys = [[None] * num_layers for _ in caches]
        values = [[None] * num_layers for _ in caches]
        for layer in range(num_layers):  # clones: a row's cache must not keep the whole batch's storage alive
            merged_keys, merged_values = out.key_cache[layer], out.value_cache[layer]
            for i in range(len(caches)):
                keys[i][layer] = merged_keys[offsets[i]:offsets[i + 1]].clone()
                values[i][layer] = merged_values[offsets[i]:offsets[i + 1]].clone()
            out.key_cache[layer] = out.value_cache[layer] = None
        for i, (cache, context) in enumerate(zip(caches, gen_contexts)):
            for layer in range(num_layers):
                cache.key_cache[layer], cache.value_cache[layer] = keys[i][layer], values[i][layer]
            context['kv_lens'], context['ropes'] = [kv_lens[i]], [ropes[i]]
        return gen_contexts

    @torch.no_grad()
    def update_context_image(self, image, gen_context, vae=True, vit=True):
        # used for interleave data, currently only support 1 data inference, 

        assert vae or vit
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes =  gen_context['ropes']

        if vae:
            ## update vae
            generation_input, kv_lens, ropes = self.model.prepare_vae_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes, 
                images=[image],
                transforms=self.vae_transform, 
                new_token_ids=self.new_token_ids,
            )
            past_key_values = self.model.forward_cache_update_vae(self.vae_model, past_key_values, **generation_input)
        
        if vit:
            ## update vit
            generation_input, kv_lens, ropes = self.model.prepare_vit_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes, 
                images=[image],
                transforms=self.vit_transform, 
                new_token_ids=self.new_token_ids,
            )
            past_key_values = self.model.forward_cache_update_vit(past_key_values, **generation_input)

        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values
        
        return gen_context

    @torch.no_grad()
    def gen_image(
        self, 
        image_shape, 
        gen_context, 
        cfg_text_scale=4.0,
        cfg_img_scale=1.5,

        cfg_text_precontext=None, 
        cfg_img_precontext=None, 
        cfg_interval=(0.4, 1.0),
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        
        num_timesteps=50, 
        timestep_shift=3.0,
        enable_taylorseer=False,
    ):
        # print(cfg_renorm_type)
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=kv_lens,
            curr_rope=ropes, 
            image_sizes=[image_shape], 
            new_token_ids=self.new_token_ids,
        ) 
        
        # text cfg
        cfg_text_past_key_values = cfg_text_precontext['past_key_values']
        kv_lens_cfg = cfg_text_precontext['kv_lens']
        ropes_cfg = cfg_text_precontext['ropes']
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg, 
            image_sizes=[image_shape], 
        )

        # img cfg
        cfg_img_past_key_values = cfg_img_precontext['past_key_values']
        kv_lens_cfg = cfg_img_precontext['kv_lens']
        ropes_cfg = cfg_img_precontext['ropes']
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg, 
            image_sizes=[image_shape], 
        )

        unpacked_latent = self.model.generate_image(
            past_key_values=past_key_values,
            cfg_text_past_key_values=cfg_text_past_key_values,
            cfg_img_past_key_values=cfg_img_past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            **generation_input,
            cfg_text_packed_position_ids=generation_input_cfg_text['cfg_packed_position_ids'],
            cfg_text_packed_query_indexes=generation_input_cfg_text['cfg_packed_query_indexes'],
            cfg_text_key_values_lens=generation_input_cfg_text['cfg_key_values_lens'],
            cfg_text_packed_key_value_indexes=generation_input_cfg_text['cfg_packed_key_value_indexes'],
            cfg_img_packed_position_ids=generation_input_cfg_img['cfg_packed_position_ids'],
            cfg_img_packed_query_indexes=generation_input_cfg_img['cfg_packed_query_indexes'],
            cfg_img_key_values_lens=generation_input_cfg_img['cfg_key_values_lens'],
            cfg_img_packed_key_value_indexes=generation_input_cfg_img['cfg_packed_key_value_indexes'],
            enable_taylorseer=enable_taylorseer,
            fast_draw=getattr(self, "fast_draw", None),
        )

        image = self.decode_image(unpacked_latent[0], image_shape)
        return image

        
    def decode_image(self, latent, image_shape):
        H, W = image_shape
        h, w = H // self.model.latent_downsample, W // self.model.latent_downsample

        latent = latent.reshape(1, h, w, self.model.latent_patch_size, self.model.latent_patch_size, self.model.latent_channel)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, self.model.latent_channel, h * self.model.latent_patch_size, w * self.model.latent_patch_size)
        vae_parameter = next(self.vae_model.parameters())
        latent = latent.to(
            device=vae_parameter.device,
            dtype=vae_parameter.dtype,
        )
        image = self.vae_model.decode(latent)
        image = (image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255
        image = Image.fromarray((image).to(torch.uint8).cpu().numpy())

        return image

    @torch.no_grad()
    def gen_text(
        self,
        gen_context,
        max_length: int = 500,
        do_sample: bool = True,
        temperature: float = 1.0,
        forbidden_text_sequences=None,
        greedy_text_spans=None,
        top_p: float = 1.0,
        top_k: int = 0,
        runaway=None,
    ):
        # generate_text leaves the context's cache unchanged (its packed path
        # decodes into a copy), so no copy here: one more full KV copy on top of
        # the caller's contexts ran a 12-round V* question out of memory.
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']

        generation_input = self.model.prepare_start_tokens(kv_lens, ropes, self.new_token_ids)
        unpacked_latent = self.model.generate_text(
            past_key_values=past_key_values,
            max_length=max_length,
            do_sample=do_sample,
            temperature=temperature,
            **self._text_decoding_inputs(forbidden_text_sequences, greedy_text_spans, runaway),
            top_p=top_p,
            top_k=top_k,
            **generation_input,
        )
        # Why the text stopped: it ran into max_length (capped) or drifted
        # into improbable tokens (runaway) instead of ending itself.
        stop = getattr(self.model, "last_text_stop", None)
        self.last_text_capped = stop == "length"
        self.last_text_runaway = stop == "runaway"
        return self._decoded_text(unpacked_latent[:,0])

    def _text_decoding_inputs(self, forbidden_text_sequences, greedy_text_spans, runaway):
        """The generate_text arguments gen_text derives from its own."""
        # A string is banned as its tokenization on its own, a list of ints as
        # those ids, a ForbiddenStrings as text in any tokenization; a
        # RequiredOpenings bans every opening but its own.
        forbidden_token_sequences = []
        for text in forbidden_text_sequences or []:
            if isinstance(text, (ForbiddenStrings, RequiredOpenings)):
                forbidden_token_sequences.append(text)
                continue
            token_ids = list(text) if isinstance(text, (list, tuple)) else self.tokenizer.encode(text, add_special_tokens=False)
            if token_ids:
                forbidden_token_sequences.append(token_ids)
        greedy_token_spans = []
        for open_text, close_text in greedy_text_spans or []:
            open_ids = self.tokenizer.encode(open_text, add_special_tokens=False)
            close_ids = self.tokenizer.encode(close_text, add_special_tokens=False)
            if open_ids and close_ids:
                greedy_token_spans.append((open_ids, close_ids))
        return dict(
            end_token_id=self.new_token_ids['eos_token_id'],
            forbidden_token_sequences=forbidden_token_sequences,
            greedy_token_spans=greedy_token_spans,
            # The LM head has 152,064 rows, the tokenizer 151,665 entries; the
            # 399 padded rows are one repeated vector that sampling at T=1
            # occasionally drew, which then failed to decode.
            valid_vocab_size=len(self.tokenizer),
            # (window, count, prob): stop once that many of the last window
            # sampled tokens were that unlikely; see Bagel.generate_text.
            **(dict(zip(("runaway_window", "runaway_count", "runaway_prob"), runaway)) if runaway else {}),
        )

    def _decoded_text(self, token_ids):
        output = self.tokenizer.decode(token_ids)
        return output.split('<|im_end|>')[0].split('<|im_start|>')[1]

    def text_decoder(self, slots, record=False):
        """A TextDecoder: gen_text for up to `slots` contexts at once (record: keep drawn tokens and log-probs)."""
        return TextDecoder(self, slots, record=record)

    def forbidden_strings(self, strings):
        """ForbiddenStrings of this tokenizer, built once per set of strings."""
        cache = self.__dict__.setdefault("_forbidden_strings", {})
        key = tuple(sorted(set(strings)))
        if key not in cache:
            cache[key] = ForbiddenStrings(self.tokenizer, key)
        return cache[key]

    def required_openings(self, strings):
        """RequiredOpenings of this tokenizer, built once per set of strings."""
        cache = self.__dict__.setdefault("_required_openings", {})
        key = tuple(sorted(set(strings)))
        if key not in cache:
            cache[key] = RequiredOpenings(self.tokenizer, key)
        return cache[key]

    def image_noise(self, image_shape):
        """The initial latent noise gen_image draws for image_shape from the
        global CPU generator; draw it under the seed gen_image would run under."""
        return self.model.latent_noise(image_shape)

    @torch.no_grad()
    def gen_image_batch(
        self,
        requests,
        cfg_text_scale=4.0,
        cfg_img_scale=1.5,
        cfg_interval=(0.4, 1.0),
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        num_timesteps=50,
        timestep_shift=3.0,
    ):
        """gen_image for several images in one denoising loop.

        requests: one dict per image with gen_image's image_shape,
        gen_context, cfg_text_precontext and cfg_img_precontext, and its
        initial "noise" (image_noise). Returns the images in request order.
        """
        images = [
            {
                "image_size": request["image_shape"],
                "noise": request["noise"],
                "contexts": [
                    (context['past_key_values'], context['kv_lens'][0], context['ropes'][0])
                    for context in (
                        request["gen_context"], request["cfg_text_precontext"], request["cfg_img_precontext"],
                    )
                ],
            }
            for request in requests
        ]
        latents = self.model.generate_image_batch(
            images,
            self.new_token_ids,
            num_timesteps=num_timesteps,
            timestep_shift=timestep_shift,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            cfg_interval=cfg_interval,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            fast_draw=getattr(self, "fast_draw", None),
        )
        return [
            self.decode_image(latent, request["image_shape"])
            for latent, request in zip(latents, requests)
        ]
        
    @torch.no_grad()
    def interleave_inference(
        self,
        input_lists: List[Union[str, Image.Image]],
        think=False,
        understanding_output=False,

        max_think_token_n=1000,
        do_sample=False,
        text_temperature=0.3,
        cfg_text_scale=3.0,
        cfg_img_scale=1.5,
        cfg_interval=[0.4, 1.0],
        timestep_shift=3.0,
        num_timesteps=50,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        image_shapes=(1024, 1024),
        enable_taylorseer=False,
        max_rounds:int=3,
        system_prompt: Optional[str] = None,
    ) -> List[Union[str, Image.Image]]:

        output_list = []
        gen_context = self.init_gen_context()
        cfg_text_context = deepcopy(gen_context)
        cfg_img_context = deepcopy(gen_context)

        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            if system_prompt is not None:
                gen_context = self.update_context_text(system_prompt, gen_context)
                cfg_img_context = self.update_context_text(
                    system_prompt, cfg_img_context
                )
            elif think:
                if understanding_output:
                    system_prompt = VLM_THINK_SYSTEM_PROMPT 
                else:
                    system_prompt = GEN_THINK_SYSTEM_PROMPT
                gen_context = self.update_context_text(system_prompt, gen_context)
                cfg_img_context = self.update_context_text(system_prompt, cfg_img_context)

            for input_term in input_lists:
                if isinstance(input_term, str):
                    cfg_text_context = deepcopy(gen_context)
                    gen_context = self.update_context_text(input_term, gen_context)
                    cfg_img_context = self.update_context_text(input_term, cfg_img_context)

                elif isinstance(input_term, Image.Image):
                    input_term = self.vae_transform.resize_transform(pil_img2rgb(input_term))
                    gen_context = self.update_context_image(input_term, gen_context, vae=not understanding_output)

                    image_shapes = input_term.size[::-1]
                    cfg_text_context = deepcopy(gen_context)

                else:
                    raise ValueError(f"Unsupported input type: {type(input_term)}")

            if understanding_output:
                gen_text = self.gen_text(gen_context, do_sample=do_sample, temperature=text_temperature, max_length=max_think_token_n)
                output_list.append(gen_text)

            else:
                rounds = 0
                while True:
                    gen_text = self.gen_text(gen_context, do_sample=do_sample, temperature=text_temperature, max_length=max_think_token_n)
                    output_list.append(gen_text)
                    gen_context = self.update_context_text(gen_text, gen_context)
                    
                    if requests_image_generation(gen_text):
                        if rounds >= max_rounds:
                            raise RuntimeError(
                                "ThinkMorph exceeded max_rounds while resolving "
                                "<image_start>"
                            )
                        img = self.gen_image(
                            image_shapes, 
                            gen_context, 
                            cfg_text_precontext=cfg_text_context, 
                            cfg_img_precontext=cfg_img_context,
                            cfg_text_scale=cfg_text_scale, 
                            cfg_img_scale=cfg_img_scale, 
                            cfg_interval=cfg_interval, 
                            timestep_shift=timestep_shift, 
                            num_timesteps=num_timesteps,
                            cfg_renorm_min=cfg_renorm_min,
                            cfg_renorm_type=cfg_renorm_type,
                        )
                        output_list.append(img)

                        img_input = self.vae_transform.resize_transform(pil_img2rgb(img))
                        gen_context = self.update_context_image(img_input, gen_context, vae=not understanding_output)
                        rounds += 1
                    else:
                        break

        return output_list
    
    def __call__(
        self, 
        image: Optional[Image.Image] = None, 
        text: Optional[str] = None, 
        input_list = None, 
        **kargs
    ) -> Dict[str, Any]:
    
        if input_list is None:
            output_dict = {'image': None, 'text': None}

            if image is None and text is None:
                print('Please provide at least one input: either an image or text.')
                return output_dict

            input_list = []
            if image is not None:
                input_list.append(image)
            if text is not None:
                input_list.append(text)

        output_list = self.interleave_inference(input_list, **kargs)

        return output_list


class TextDecoder:
    """InterleaveInferencer.gen_text for several contexts at once.

    add() starts a context with gen_text's arguments and a random stream
    (see Bagel's BatchTextDecoder); step() decodes one token of every active
    context and returns (key, text, stop) for each that finished, with the
    text gen_text returns and the stop reason it records ("eos", "length"
    or "runaway"). With record=True, pop_record(key) then gives the drawn
    tokens and their log-probs (Bagel's BatchTextDecoder).
    """

    def __init__(self, inferencer, slots, record=False):
        self.inferencer = inferencer
        self.decoder = BatchTextDecoder(inferencer.model, slots, record=record,
                                        fast_decode=getattr(inferencer, "fast_decode", None))

    def pop_record(self, key):
        return self.decoder.pop_record(key)

    @property
    def active(self):
        return self.decoder.active

    def add(
        self,
        key,
        gen_context,
        max_length: int = 500,
        do_sample: bool = True,
        temperature: float = 1.0,
        forbidden_text_sequences=None,
        greedy_text_spans=None,
        top_p: float = 1.0,
        top_k: int = 0,
        runaway=None,
        rng=None,
    ):
        self.decoder.add(
            key,
            gen_context['past_key_values'],
            kv_len=gen_context['kv_lens'][0],
            rope=gen_context['ropes'][0],
            start_token=self.inferencer.new_token_ids['bos_token_id'],
            max_length=max_length,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            rng=rng,
            **self.inferencer._text_decoding_inputs(forbidden_text_sequences, greedy_text_spans, runaway),
        )

    def remove(self, key):
        self.decoder.remove(key)

    def clear(self):
        self.decoder.clear()

    def step(self):
        with lora_addmm.scope(getattr(self.inferencer, "lora_addmm", False)):
            finished = self.decoder.step()
        return [
            (key, self.inferencer._decoded_text(token_ids), stop)
            for key, token_ids, stop in finished
        ]
