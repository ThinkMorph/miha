"""ThinkMorph/BAGEL backend for AdaReasoner's multi-round tool evaluator."""

import hashlib
import json
import os
import signal
import sys
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from pathlib import Path
from typing import List

import torch
from PIL import Image

from .abstract_model import tp_model
from ..analysis.visual_search_event_trace import stable_image_seed
from ..tool_inferencer.dynamic_batch_manager import DynamicBatchItem
from ..utils.log_utils import get_logger
from ..utils.route_prompts import (
    final_answer_only_prompt as build_final_answer_only_prompt,
    final_answer_only_prompt_free_form as build_free_form_final_answer_prompt,
)
from ..utils.route_retry import DEFAULT_MAX_ATTEMPTS, RouteRetry, check_routes
from ...visual_search_protocol import (
    CROP_COORDINATE_MODE_ABSOLUTE,
    CROP_COORDINATE_MODE_RELATIVE,
    CROP_COORDINATE_MODES,
    normalize_crop_tool_call,
)
from ...chart_protocol import chart_observation_payload, normalize_chart_tool_call
from ...counting_protocol import counting_observation_payload
from ...jigsaw_protocol import jigsaw_observation_payload
from ...utils.utils import load_image

logger = get_logger(__name__)


class GenerationTimeoutError(TimeoutError):
    """Raised when one BAGEL generation attempt exceeds its deadline."""


@contextmanager
def generation_deadline(timeout_seconds):
    if timeout_seconds <= 0:
        yield
        return

    def handle_timeout(signum, frame):
        del signum, frame
        raise GenerationTimeoutError(
            f"BAGEL generation exceeded {timeout_seconds} seconds"
        )

    previous_handler = signal.signal(signal.SIGALRM, handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


@contextmanager
def deterministic_image_rng(seed):
    """Seed image sampling without perturbing RNG state for other samples."""
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        torch.manual_seed(seed)
        if cuda_devices:
            torch.cuda.manual_seed_all(seed)
        yield


def stable_text_seed(sample_id, round_index, attempt, base_seed):
    """Seed one sampled text turn independently of shard, batch and job layout.

    Every (question, round, retry) draws from its own stream, so splitting a run
    across jobs, changing the shard count or resuming after a timeout yields the
    same samples, and runs with different base seeds are independent samples.
    """
    material = (
        f"text:{int(base_seed)}:{sample_id}:{int(round_index)}:{int(attempt)}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31)


class RandomStream:
    """The global CPU and CUDA generator states of one seeded stream.

    Drawing under active() segment after segment draws what one stretch
    under deterministic_image_rng(seed) draws, so the draws of one round need
    not run in one stretch: other rounds can draw from their own streams in
    between. generator() and store() let a batched decoder sample a row
    from the stream with an explicit torch.Generator.
    """

    def __init__(self, seed):
        self.devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=self.devices, enabled=True):
            torch.manual_seed(seed)
            if self.devices:
                torch.cuda.manual_seed_all(seed)
            self._save()

    def _save(self):
        self.cpu = torch.get_rng_state()
        self.cuda = {device: torch.cuda.get_rng_state(device) for device in self.devices}

    @contextmanager
    def active(self):
        """Run the global generators from this stream's state, keep the
        state they reach, and restore the global state afterwards."""
        with torch.random.fork_rng(devices=self.devices, enabled=True):
            torch.set_rng_state(self.cpu)
            for device, state in self.cuda.items():
                torch.cuda.set_rng_state(state, device)
            yield
            self._save()

    def generator(self, device):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device)
        generator.set_state(self.cpu if device.type == "cpu" else self.cuda[device.index])
        return generator

    def store(self, generator):
        """Keep the state a generator() reached."""
        if generator.device.type == "cpu":
            self.cpu = generator.get_state()
        else:
            self.cuda[generator.device.index] = generator.get_state()


@contextmanager
def attempt_deadline(item, timeout_seconds):
    """generation_deadline for rounds run together, where one alarm cannot
    tell them apart: ThinkMorphBagel._run_concurrently throws
    GenerationTimeoutError into the round once item.attempt_deadline passes."""
    item.attempt_deadline = time.monotonic() + timeout_seconds if timeout_seconds > 0 else None
    try:
        yield
    finally:
        item.attempt_deadline = None


class TextRequest:
    """A gen_text call a round coroutine waits on; it resumes with (text,
    stop), stop being why the text ended: "eos", "length" or "runaway"."""

    def __init__(self, context, kwargs, stream):
        self.context, self.kwargs, self.stream = context, kwargs, stream


class LazyCfgText:
    """lazy_cfg_contexts: the CFG text context as a point of the main context (which only ever grows): its KV length,
    kv_lens and ropes. Becomes a context, sharing the main one's tensors, when an image is asked for."""

    def __init__(self, context):
        self.length = context["past_key_values"].seq_lens
        self.kv_lens, self.ropes = list(context["kv_lens"]), list(context["ropes"])


class LazyCfgImg:
    """lazy_cfg_contexts: the CFG image context as the text it holds. Prefilled when an image is asked for."""

    def __init__(self, texts=()):
        self.texts = list(texts)


class PrefillTextRequest:
    """batched_prefill (11-14, RL pipeline rows): an update_context_text a round coroutine waits on while it builds
    its contexts; it resumes with the context, updated in place (the PipelineDriver prefills waiting rows together,
    one run_batch per group of requests with the same `group`)."""

    group = "text"

    def __init__(self, inferencer, text, context):
        self.inferencer, self.text, self.context = inferencer, text, context
        self.since = time.monotonic()
        # tokens the update adds (ids exactly, a string roughly), for the batch's token budget
        self.new_tokens = len(text) + 2 if isinstance(text, (list, tuple)) else len(text) // 3 + 2

    def run(self):
        return self.inferencer.update_context_text(self.text, self.context)

    @staticmethod
    def run_batch(requests):
        requests[0].inferencer.update_context_text_batch([r.text for r in requests], [r.context for r in requests])


class PrefillImageRequest:
    """batched_prefill: an update_context_image(vae=True, vit=True) as PrefillTextRequest. Images batch only with
    images of their size (the VAE pads a batch to its largest image), so each latent is the lone image's."""

    def __init__(self, inferencer, image, context):
        self.inferencer, self.image, self.context = inferencer, image, context
        self.since = time.monotonic()
        self.group = ("image", tuple(image.size))
        width, height = image.size
        self.new_tokens = (width // 16) * (height // 16) + (width // 14) * (height // 14) + 4

    def run(self):
        return self.inferencer.update_context_image(self.image, self.context, vae=True, vit=True)

    @staticmethod
    def run_batch(requests):
        requests[0].inferencer.update_context_image_batch([r.image for r in requests], [r.context for r in requests])


class ImageRequest:
    """A gen_image call a round coroutine waits on; it resumes with the image."""

    def __init__(self, image_shape, context, cfg_text_context, cfg_img_context, seed):
        self.image_shape, self.context, self.seed = image_shape, context, seed
        self.cfg_text_context, self.cfg_img_context = cfg_text_context, cfg_img_context


def shallow_context(context):
    """A copy of a BAGEL context that shares its K/V tensors. Updating either one leaves the other as it was:
    update_context_text and update_context_image put new tensors into the cache instead of writing into the old ones."""
    if context is None:
        return None
    cache = copy(context["past_key_values"])
    cache.key_cache, cache.value_cache = dict(cache.key_cache), dict(cache.value_cache)
    return dict(context, kv_lens=list(context["kv_lens"]), ropes=list(context["ropes"]), past_key_values=cache)


def context_nbytes(contexts):
    """The bytes of the distinct K/V storages of BAGEL contexts (None and LazyCfgImg, which holds no K/V, skipped)."""
    seen, total = set(), 0
    for context in contexts:
        if context is None or isinstance(context, LazyCfgImg):
            continue
        cache = context["past_key_values"]
        for tensor in (*cache.key_cache.values(), *cache.value_cache.values()):
            if isinstance(tensor, torch.Tensor):
                storage = tensor.untyped_storage()
                if storage.data_ptr() not in seen:
                    seen.add(storage.data_ptr())
                    total += storage.nbytes()
    return total


def _out_of_memory(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error)


class ContextCache:
    """The contexts each question's last round started from (11-05), so that its next round extends them by the
    segments added since (that round's texts and images, the tool's observation) instead of prefilling the whole
    conversation again.

    A round extends a question's entry only when the segments it was built from are, object for object, a strict
    prefix of the question's conversation; the contexts are then bit-identical to a rebuild's (the context updates
    are deterministic and never write into earlier tensors, and the first new segment sets the cfg_text context,
    which is therefore not kept). A redraw, a restart or a rolled-back round leaves no longer conversation and
    rebuilds. Entries hold for the weights they were built with: clear() when the weights change.

    An entry shares its tensors with the round running on it and costs memory only once that round's context moves
    past it (park: the round draws an image or ends). Parked entries are held up to max_bytes, the largest kept: a
    new one evicts smaller ones, smallest first, or is dropped when they would not make room. An out-of-memory error
    drops them all and halves the cap until the next clear(). One thread drives it.
    """

    class Entry:
        __slots__ = ("owner", "item", "segments", "contexts", "nbytes", "parked")

        def __init__(self, owner, item, contexts):
            self.owner, self.item, self.contexts = owner, item, contexts
            self.segments = list(item.conversation)
            self.nbytes = context_nbytes(contexts[:2])
            self.parked = False

    def __init__(self, max_gib):
        self.configured_bytes = int(float(max_gib) * 2**30)
        if self.configured_bytes <= 0:
            raise ValueError(f"the context cache needs a positive size, got {max_gib!r} GiB")
        self.max_bytes = self.configured_bytes  # halved by oom() until the next clear()
        self.entries = {}  # id(item) -> Entry
        self.stats = Counter()

    def parked_bytes(self):
        return sum(entry.nbytes for entry in self.entries.values() if entry.parked)

    def take(self, owner, item):
        """(segments kept, (context, cfg_img_context, image_shape)) for `owner` to extend for the item's round, or
        None to rebuild it. The item's entry is gone either way."""
        entry = self.entries.pop(id(item), None)
        if (entry is None or entry.owner is not owner or entry.item is not item
                or len(entry.segments) >= len(item.conversation)
                or any(kept is not segment for kept, segment in zip(entry.segments, item.conversation))):
            self.stats["context_rebuilds"] += 1
            return None
        self.stats["context_hits"] += 1
        self.stats["context_tokens_reused"] += entry.contexts[0]["kv_lens"][0]
        return len(entry.segments), entry.contexts

    def put(self, owner, item, contexts):
        """Keep the contexts (_build_context's four values) the item's round starts from. Under lazy_cfg_contexts
        the CFG image context is a LazyCfgImg: its texts are kept."""
        cfg_img = contexts[2]
        cfg_img = LazyCfgImg(cfg_img.texts) if isinstance(cfg_img, LazyCfgImg) else shallow_context(cfg_img)
        self.entries[id(item)] = self.Entry(owner, item, (shallow_context(contexts[0]), cfg_img, contexts[3]))

    def park(self, item):
        """The item's round has moved past its entry: hold the entry within max_bytes, or drop it."""
        entry = self.entries.get(id(item))
        if entry is None or entry.parked:
            return
        parked = sorted((other for other in self.entries.values() if other.parked), key=lambda other: other.nbytes)
        free = self.max_bytes - sum(other.nbytes for other in parked)
        smaller = [other for other in parked if other.nbytes < entry.nbytes]
        if entry.nbytes > free + sum(other.nbytes for other in smaller):
            del self.entries[id(item)]
            self.stats["context_cache_full"] += 1
            return
        for other in smaller:
            if entry.nbytes <= free:
                break
            del self.entries[id(other.item)]
            free += other.nbytes
            self.stats["context_cache_evicted"] += 1
        entry.parked = True

    def drop(self, item):
        self.entries.pop(id(item), None)

    def keep_only(self, items, owner=None):
        """Drop the entries (of `owner`, when given) of questions not in `items`."""
        keep = {id(item) for item in items}
        for key in [key for key, entry in self.entries.items()
                    if key not in keep and (owner is None or entry.owner is owner)]:
            del self.entries[key]

    def clear(self):
        """Drop every entry and restore the cap oom() halved (RL clears at each rollout's start and end, when the
        weights change)."""
        self.entries.clear()
        self.max_bytes = self.configured_bytes

    def oom(self, keep_fraction=0.0):
        """After an out-of-memory error: drop the parked entries and halve the cap until the next clear(). True if
        that freed anything."""
        held = self.parked_bytes()
        if not held:
            return False
        for key in [key for key, entry in self.entries.items() if entry.parked]:
            del self.entries[key]
        self.max_bytes = max(self.max_bytes // 2, int(self.configured_bytes * keep_fraction))
        self.stats["context_cache_oom"] += 1
        logger.warning("Out of GPU memory: dropped %.2f GiB of kept contexts; the context cache now holds at most "
                       "%.2f GiB until it is next cleared", held / 2**30, self.max_bytes / 2**30)
        return True

    def pop_stats(self):
        stats, self.stats = self.stats, Counter()
        return stats


class ThinkMorphBagel(tp_model):
    """Run an SFT BAGEL checkpoint through ThinkMorph's interleave inferencer.

    ThinkMorph's ``gen_text`` copies its KV cache and does not expose the cache
    containing generated assistant tokens. To preserve exact multi-turn
    semantics, this adapter stores the interleaved conversation and rebuilds
    the BAGEL context before every assistant turn; with a ContextCache
    (use_context_cache) a turn instead extends the context its question's last
    turn started from, which gives the same context.
    """

    def __init__(
        self,
        base_model_path: str,
        checkpoint: str,
        thinkmorph_root: str,
        max_memory_per_gpu: str = "34GiB",
        generation_timeout_seconds: int = 600,
        cpu_stage_single_gpu: bool = False,
        enable_image_generation: bool = False,
        max_internal_image_rounds: int = 3,
        image_num_timesteps: int = 50,
        image_timestep_shift: float = 3.0,
        image_cfg_text_scale: float = 3.0,
        image_cfg_img_scale: float = 1.5,
        image_cfg_interval=(0.4, 1.0),
        image_cfg_renorm_min: float = 0.0,
        image_cfg_renorm_type: str = "global",
        image_seed_base: int = 42,
        tool_prompt_protocol: str = "unified",
        route_policy: str = "default",
        accept_direct_option_answers: bool = False,
        crop_coordinate_mode: str = CROP_COORDINATE_MODE_ABSOLUTE,
        offload_folder: str = None,
        text_do_sample: bool = None,
        text_temperature: float = None,
        text_sampling_seed: int = None,
        text_top_p: float = None,
        text_top_k: int = None,
        text_max_new_tokens: int = None,
        restart_after_capped_rounds: int = 0,
        max_question_restarts: int = 2,
        max_round_redraws: int = 0,
        max_question_redraws: int = 0,
        runaway_stop=None,
        abandon_runaway: bool = False,
        batched_generation: bool = False,
        max_batched_images: int = 0,
        forced_route: str = None,
        forced_route_rule: str = "decision",
        retry_routes=None,
        retry_attempts: int = DEFAULT_MAX_ATTEMPTS,
        retry_fallback: bool = False,
        inferencer=None,
        rl_record: bool = False,
        lazy_cfg_contexts: bool = False,
        rl_context_budget: int = None,
        corpus_tool_observations: bool = False,
        fast_decode: str = None,
        context_cache_gib: float = None,
        fast_draw: str = None,
        **kwargs,
    ):
        del kwargs
        # RL rollouts (UniRL's AdaEval engine) pass the policy's own InterleaveInferencer, so nothing is
        # loaded here, and rl_record=True: every text keeps its drawn tokens and log-probs
        # (segment["rl_record"]), every round decodes in the batched decoder, and a round cut by its
        # token budget or the runaway stop ends the question (item.rl_truncated).
        self.rl_record = bool(rl_record)
        # 11-04, RL only: a round builds its two CFG contexts only when it asks for an image (most rounds do not), with
        # the same KV; the default deep-copies and prefills them every round.
        self.lazy_cfg_contexts = bool(lazy_cfg_contexts)
        # RL: the longest context (tokens, images included) a trajectory may reach. A round that could take it past
        # this (_exceeds_context_budget) is not drawn; the question ends there, truncated, so the trajectory's
        # training forward stays within what the GPU holds. None: no limit (evaluation).
        self.rl_context_budget = None if rl_context_budget is None else int(rl_context_budget)
        # Frozen Lake and V* tool observations in their SFT corpus layout (_corpus_layout): without the offline
        # workers' execution_time, V*'s Crop fields in the corpus order and no trailing newline. Off keeps the
        # layout every evaluation so far has used. The RL rollout engine turns it on.
        self.corpus_tool_observations = bool(corpus_tool_observations)
        # Decode every question along one route (_forced_route_bans); None
        # leaves the route to the model.
        if forced_route is not None and forced_route not in self.FORCED_ROUTES:
            raise ValueError(f"forced_route must be one of {self.FORCED_ROUTES}, got {forced_route!r}")
        if forced_route == "image_editing" and not enable_image_generation:
            raise ValueError("forced_route image_editing needs enable_image_generation")
        if forced_route_rule not in self.FORCED_ROUTE_RULES:
            raise ValueError(f"forced_route_rule must be one of {self.FORCED_ROUTE_RULES}, got {forced_route_rule!r}")
        self.forced_route = forced_route
        self.forced_route_rule = forced_route_rule
        self.retry_routes = check_routes(retry_routes) if retry_routes else None
        self.retry_attempts = int(retry_attempts)
        self.retry_fallback = bool(retry_fallback)
        if self.retry_fallback and not self.retry_routes:
            raise ValueError("retry_fallback needs retry_routes")
        if self.retry_routes:
            if forced_route is not None:
                raise ValueError("retry_routes and forced_route are mutually exclusive")
            if not text_do_sample:
                raise ValueError("retry_routes needs sampled text decoding")
            if "image_editing" in self.retry_routes and not enable_image_generation:
                raise ValueError("retry_routes image_editing needs enable_image_generation")
            if self.retry_attempts < 1:
                raise ValueError("retry_attempts must be positive")
        # Text decoding set by the evaluation launcher; it overrides the task
        # file's generation_config (see set_generation_config). None keeps the
        # task file's value.
        self.text_do_sample = None if text_do_sample is None else bool(text_do_sample)
        self.text_temperature = None if text_temperature is None else float(text_temperature)
        self.text_sampling_seed = None if text_sampling_seed is None else int(text_sampling_seed)
        if self.text_do_sample and self.text_sampling_seed is None:
            raise ValueError("sampled text decoding requires text_sampling_seed")
        if self.text_do_sample and not (self.text_temperature and self.text_temperature > 0):
            raise ValueError("sampled text decoding requires a positive text_temperature")
        # Top-k and nucleus sampling; None keeps the task file's value (whole
        # distribution by default).
        self.text_top_p = None if text_top_p is None else float(text_top_p)
        if self.text_top_p is not None and not (self.text_do_sample and 0 < self.text_top_p <= 1):
            raise ValueError("text_top_p needs sampled text decoding and a value in (0, 1]")
        self.text_top_k = None if text_top_k is None else int(text_top_k)
        if self.text_top_k is not None and not (self.text_do_sample and self.text_top_k > 0):
            raise ValueError("text_top_k needs sampled text decoding and a positive value")
        # Per-round token budget; None keeps the task file's max_new_tokens.
        self.text_max_new_tokens = None if text_max_new_tokens is None else int(text_max_new_tokens)
        if self.text_max_new_tokens is not None and self.text_max_new_tokens < 1:
            raise ValueError("text_max_new_tokens must be positive")
        # A question whose last restart_after_capped_rounds rounds all ran into
        # the token budget starts over from its first round (0: never), at most
        # max_question_restarts times; see _restart_question.
        self.restart_after_capped_rounds = int(restart_after_capped_rounds)
        self.max_question_restarts = int(max_question_restarts)
        if self.restart_after_capped_rounds < 0 or self.max_question_restarts < 0:
            raise ValueError("restart_after_capped_rounds and max_question_restarts must be non-negative")
        # A round that ran into the token budget, or whose tool call could not
        # be parsed or executed, or that took no action at all (the tool
        # inferencer asks through redraw_round), is discarded and drawn again
        # from new random streams, at most max_round_redraws times per round
        # (0: never; the round keeps its output and gets the error result or
        # continuation nudge, as before).
        self.max_round_redraws = int(max_round_redraws)
        if self.max_round_redraws < 0:
            raise ValueError("max_round_redraws must be non-negative")
        # At most this many redraws per question in all (0: no question limit).
        self.max_question_redraws = int(max_question_redraws)
        if self.max_question_redraws < 0:
            raise ValueError("max_question_redraws must be non-negative")
        # (window, count, prob): a text segment stops as soon as `count` of its
        # last `window` sampled tokens each had probability below `prob`, and
        # its round counts as run away (see Bagel.generate_text). None: off.
        self.runaway_stop = None if runaway_stop is None else (
            int(runaway_stop[0]), int(runaway_stop[1]), float(runaway_stop[2]))
        if self.runaway_stop is not None and not (
                self.text_do_sample and 0 < self.runaway_stop[1] <= self.runaway_stop[0]
                and 0 < self.runaway_stop[2] < 1):
            raise ValueError("runaway_stop needs sampled text decoding and 0 < count <= window, 0 < prob < 1")
        # A round that ran away or into the token budget and has no redraw left
        # ends its question unanswered instead of becoming context for more
        # rounds (which then run away too).
        self.abandon_runaway = bool(abandon_runaway)
        # The questions of one generate() call run together: every text step
        # and every image generation is one batched pass over the questions
        # waiting for it (_run_concurrently), each question keeping its own
        # random streams; at most max_batched_images images per pass (0: all).
        # Off, they run one after another, exactly as before.
        self.batched_generation = bool(batched_generation)
        self.max_batched_images = int(max_batched_images)
        if self.max_batched_images < 0:
            raise ValueError("max_batched_images must be non-negative")
        thinkmorph_root = str(Path(thinkmorph_root).resolve())
        if thinkmorph_root not in sys.path:
            sys.path.insert(0, thinkmorph_root)

        from eval_ada_toolcall import (
            load_visual_gen_inferencer,
            load_vit_only_inferencer,
            resolve_checkpoint,
        )
        if fast_decode is not None:  # imported only when asked for: older ThinkMorph roots have no fast_decode.py
            from modeling.bagel.fast_decode import check_level

            # The batched decoder's text steps (batched_generation, RL rollouts) with fewer waits on the GPU
            # (ThinkMorph's fast_decode.py): "lean", or "graphs" with CUDA graphs on a single-GPU model. Both draw
            # the same tokens, stops and log-probs as the plain step; None keeps the inferencer's setting (plain).
            fast_decode = check_level(fast_decode)
        if fast_draw is not None:  # imported only when asked for: older ThinkMorph roots have no fast_draw.py
            from modeling.bagel.fast_draw import check_level as check_draw_level

            # Image denoising without the per-layer waits on the GPU (ThinkMorph's fast_draw.py): "nosync", "fused"
            # (+ Triton kernels) or "graphs" (+ CUDA graphs), the eager loop's latents; a level the model cannot keep
            # (e.g. split across GPUs) steps down. None keeps the inferencer's setting.
            fast_draw = check_draw_level(fast_draw)

        self.enable_image_generation = bool(enable_image_generation)
        if tool_prompt_protocol not in {
            "unified",
            "four_mode_0917",
            "ada_native_crop",
            "ada_native_tools",
            "joint_sft_crop",
            "frozen_lake_1001",
            "jigsaw_1006",
            "chart_1006",
            "aurora_depth_1013",
            "counting_1012",
        }:
            raise ValueError(
                "tool_prompt_protocol must be 'unified', 'four_mode_0917', "
                "'ada_native_crop', 'ada_native_tools', 'joint_sft_crop', "
                "'frozen_lake_1001', 'jigsaw_1006', 'chart_1006', 'aurora_depth_1013', or 'counting_1012'"
            )
        if tool_prompt_protocol in {"ada_native_crop", "ada_native_tools"} and self.enable_image_generation:
            raise ValueError(
                f"{tool_prompt_protocol} is a tool-only protocol and cannot enable image generation"
            )
        if (
            tool_prompt_protocol in {"four_mode_0917", "frozen_lake_1001", "jigsaw_1006", "chart_1006",
                                     "aurora_depth_1013", "counting_1012"}
            and not self.enable_image_generation
        ):
            # Mode 4 of that prompt tells the model it may emit <image_start>,
            # but with generation off the runtime neither inserts an image nor
            # treats the tag as an action: the text becomes a dead end that the
            # continuation nudge then has to clean up. Fail here instead.
            raise ValueError(
                f"{tool_prompt_protocol} advertises the image-generation mode, "
                "so it requires enable_image_generation=True; use a tool-only "
                "protocol to evaluate without generation"
            )
        self.tool_prompt_protocol = tool_prompt_protocol
        from prompt_protocol import UNIFIED_ROUTE_POLICIES
        if route_policy not in UNIFIED_ROUTE_POLICIES:
            raise ValueError(f"unsupported route policy: {route_policy!r}")
        if route_policy != "default" and (
            tool_prompt_protocol != "unified" or not self.enable_image_generation
        ):
            raise ValueError("visual_explore_v1 requires the generation-enabled unified protocol")
        self.route_policy = route_policy
        if crop_coordinate_mode not in CROP_COORDINATE_MODES:
            raise ValueError(
                f"crop_coordinate_mode must be one of {CROP_COORDINATE_MODES}, "
                f"got {crop_coordinate_mode!r}"
            )
        self.crop_coordinate_mode = crop_coordinate_mode
        # V* explicitly asks for a single option letter, so a bare option reads
        # like an already-complete answer.  Accepting it as terminal is off by
        # default because it also ends the sample before any other route can
        # run: this model emits a bare letter first on most V* samples and only
        # then explores.  With the shortcut on, 73 of 74 such samples stopped at
        # round 0; with it off, 56 of 120 went on to take the generation route.
        # It silently cut tool_gen_visual_search_sft_v1/best from 33.5% to ~2%
        # generation.  Enable it only to measure first-response accuracy.
        self.accept_direct_option_answers = bool(accept_direct_option_answers)
        if self.accept_direct_option_answers and route_policy != "default":
            raise ValueError(
                "accept_direct_option_answers terminates a sample before "
                f"{route_policy} can steer any route; the two are incompatible"
            )
        if inferencer is not None:
            self.inferencer = inferencer
        else:
            loader = (
                load_visual_gen_inferencer
                if self.enable_image_generation
                else load_vit_only_inferencer
            )
            resolved_checkpoint = resolve_checkpoint(checkpoint)
            logger.info(f"Resolved BAGEL evaluation checkpoint: {resolved_checkpoint}")
            self.inferencer = loader(
                base_model_path=base_model_path,
                checkpoint=resolved_checkpoint,
                max_memory_per_gpu=max_memory_per_gpu,
                offload_folder=offload_folder,
                cpu_stage_single_gpu=cpu_stage_single_gpu,
            )
            if os.environ.get("ADAEVAL_LORA_CHECKPOINT"):
                from eval_ada_toolcall import attach_rl_lora

                attach_rl_lora(self.inferencer.model, os.environ["ADAEVAL_LORA_CHECKPOINT"])
        if fast_decode is not None:
            self.inferencer.fast_decode = fast_decode
        if fast_draw is not None:
            self.inferencer.fast_draw = fast_draw
        self.model = self.inferencer.model
        # Extend each question's context from the one its last round started from (ContextCache, 11-05; the same
        # contexts as a rebuild), holding up to context_cache_gib GiB of GPU memory between rounds. None rebuilds the
        # whole conversation every round, as before.
        self.use_context_cache(ContextCache(context_cache_gib) if context_cache_gib else None)
        self.system_prompt = None
        self.generation_config = {}
        self.generation_timeout_seconds = int(generation_timeout_seconds)
        self.max_internal_image_rounds = int(max_internal_image_rounds)
        self.image_seed_base = int(image_seed_base)
        if self.max_internal_image_rounds < 1:
            raise ValueError("max_internal_image_rounds must be at least 1")
        self.image_generation_config = {
            "num_timesteps": int(image_num_timesteps),
            "timestep_shift": float(image_timestep_shift),
            "cfg_text_scale": float(image_cfg_text_scale),
            "cfg_img_scale": float(image_cfg_img_scale),
            "cfg_interval": tuple(image_cfg_interval),
            "cfg_renorm_min": float(image_cfg_renorm_min),
            "cfg_renorm_type": str(image_cfg_renorm_type),
        }

    def set_system_prompt(self, system_prompt: str = None) -> None:
        self.system_prompt = system_prompt

    def set_tool_system_prompt(self, tool_definitions=None, tool_names=None) -> None:
        """Select the prompt surface that matches the evaluated checkpoint."""
        if self.tool_prompt_protocol == "ada_native_crop":
            from prompt_protocol import build_ada_native_crop_system_prompt

            names = list(tool_names or [])
            if names != ["Crop"]:
                raise ValueError(
                    "ada_native_crop requires exactly the training-time Crop tool; "
                    f"got {names!r}"
                )
            self.system_prompt = build_ada_native_crop_system_prompt(
                self.crop_coordinate_mode
            )
            return

        if self.tool_prompt_protocol == "ada_native_tools":
            from prompt_protocol import build_ada_native_tools_system_prompt

            names = list(tool_names or [])
            if not names:
                raise ValueError("ada_native_tools requires at least one tool")
            self.system_prompt = build_ada_native_tools_system_prompt(
                tool_definitions,
                crop_coordinate_mode=self.crop_coordinate_mode,
            )
            return

        if self.tool_prompt_protocol == "joint_sft_crop":
            from prompt_protocol import build_joint_visual_search_sft_prompt

            names = list(tool_names or [])
            if names != ["Crop"]:
                raise ValueError(
                    "joint_sft_crop requires exactly the training-time Crop tool; "
                    f"got {names!r}"
                )
            self.system_prompt = build_joint_visual_search_sft_prompt(
                self.crop_coordinate_mode
            )
            return

        if self.tool_prompt_protocol == "four_mode_0917":
            from prompt_protocol import build_four_mode_visual_search_prompt

            names = list(tool_names or [])
            if names != ["Crop"]:
                raise ValueError(
                    "four_mode_0917 has the training-time Crop definition "
                    f"frozen into its text; got tool selection {names!r}"
                )
            if self.crop_coordinate_mode != CROP_COORDINATE_MODE_RELATIVE:
                raise ValueError(
                    "four_mode_0917 states normalized [0,1] Crop coordinates, "
                    f"so it requires {CROP_COORDINATE_MODE_RELATIVE!r}, not "
                    f"{self.crop_coordinate_mode!r}"
                )
            self.system_prompt = build_four_mode_visual_search_prompt()
            return

        if self.tool_prompt_protocol == "frozen_lake_1001":
            from prompt_protocol import (
                FROZEN_LAKE_1001_TOOLS,
                build_frozen_lake_1001_prompt,
            )

            names = list(tool_names or [])
            if names != list(FROZEN_LAKE_1001_TOOLS):
                raise ValueError(
                    "frozen_lake_1001 has the training-time Point and Draw2DPath "
                    "definitions frozen into its text; got tool selection "
                    f"{names!r}"
                )
            self.system_prompt = build_frozen_lake_1001_prompt()
            return

        if self.tool_prompt_protocol == "jigsaw_1006":
            from prompt_protocol import JIGSAW_1006_TOOLS, build_jigsaw_1006_prompt

            # The definitions are frozen in the text. No tool at all is served
            # when evaluating an image-editing checkpoint (--tool-selection none).
            names = list(tool_names or [])
            if names not in ([], list(JIGSAW_1006_TOOLS)):
                raise ValueError(
                    "jigsaw_1006 has the training-time DetectBlackArea, InsertImage "
                    "and RearrangeTiles definitions frozen into its text; got tool "
                    f"selection {names!r}"
                )
            self.system_prompt = build_jigsaw_1006_prompt()
            return

        if self.tool_prompt_protocol == "chart_1006":
            from prompt_protocol import CHART_1006_TOOLS, build_chart_1006_prompt

            # HighlightBox and DrawShape are frozen in the text; none at all is
            # served when evaluating an image-editing checkpoint.
            names = list(tool_names or [])
            if names not in ([], list(CHART_1006_TOOLS)):
                raise ValueError(
                    "chart_1006 has the training-time HighlightBox and DrawShape "
                    f"definitions frozen into its text; got tool selection {names!r}"
                )
            self.system_prompt = build_chart_1006_prompt()
            return

        if self.tool_prompt_protocol == "aurora_depth_1013":
            from prompt_protocol import AURORA_DEPTH_1013_TOOLS, build_aurora_depth_1013_prompt

            # EstimateDepth is frozen in the text; none at all is served when
            # evaluating an image-editing checkpoint.
            names = list(tool_names or [])
            if names not in ([], list(AURORA_DEPTH_1013_TOOLS)):
                raise ValueError(
                    "aurora_depth_1013 has the training-time EstimateDepth definition "
                    f"frozen into its text; got tool selection {names!r}"
                )
            self.system_prompt = build_aurora_depth_1013_prompt()
            return

        if self.tool_prompt_protocol == "counting_1012":
            from prompt_protocol import COUNTING_1012_TOOLS, build_counting_1012_prompt

            # MarkPoints is frozen in the text; none at all is served when
            # evaluating an image-editing checkpoint.
            names = list(tool_names or [])
            if names not in ([], list(COUNTING_1012_TOOLS)):
                raise ValueError(
                    "counting_1012 has the training-time MarkPoints definition "
                    f"frozen into its text; got tool selection {names!r}"
                )
            self.system_prompt = build_counting_1012_prompt()
            # The corpus rendered MarkPoints from the original pixels: hand the worker a lossless copy
            # (base_inferencer), not the default JPEG re-encode.
            self.lossless_tool_images = True
            return

        from prompt_protocol import build_unified_system_prompt

        self.system_prompt = build_unified_system_prompt(
            tool_definitions=tool_definitions,
            tool_names=tool_names,
            enable_tools=bool(tool_definitions or tool_names),
            enable_image_generation=self.enable_image_generation,
            crop_coordinate_mode=self.crop_coordinate_mode,
            route_policy=getattr(self, "route_policy", "default"),
        )

    def normalize_tool_call(self, tool_call, image_history):
        """Normalize model-facing coordinates for Ada's absolute Crop worker.

        Absolute mode preserves canonical Crop calls exactly. Relative mode
        converts canonical ``Crop`` coordinates against the actual referenced
        ``img_n``. Legacy Mini-o3 ``grounding`` remains supported in both modes.
        """
        image_sizes = {
            image_key: load_image(image).size
            for image_key, image in image_history.items()
        }
        if self.tool_prompt_protocol == "chart_1006":
            # [0,1] HighlightBox / DrawShape boxes -> the absolute-pixel worker
            # structures (tool_server/chart_protocol.py).
            return normalize_chart_tool_call(tool_call, image_sizes=image_sizes)
        normalized = normalize_crop_tool_call(
            tool_call,
            image_sizes=image_sizes,
            coordinate_mode=self.crop_coordinate_mode,
        )
        if normalized is not tool_call:
            logger.info(
                "Normalized visual-search tool %s in %s mode to Crop on %s",
                tool_call.get("name"),
                self.crop_coordinate_mode,
                normalized["parameters"]["image"],
            )
        return normalized

    def format_tool_observation(self, tool_cfg, tool_response, image_key=None):
        """Render a tool observation in the checkpoint's training protocol."""
        del image_key
        call = tool_cfg[0] if tool_cfg else {}
        if self.tool_prompt_protocol == "chart_1006":
            # The corpus layout field by field, no trailing newline; worker
            # bookkeeping such as execution_time never reaches the model.
            return (
                "<tool_result>"
                + json.dumps(chart_observation_payload(call, tool_response),
                             ensure_ascii=False, separators=(",", ":"))
                + "</tool_result>"
            )
        if self.tool_prompt_protocol == "counting_1012":
            # The Counting corpus layout: id, name, status, message, error_code
            # (counting_protocol.py), no trailing newline.
            return (
                "<tool_result>"
                + json.dumps(counting_observation_payload(call, tool_response),
                             ensure_ascii=False, separators=(",", ":"))
                + "</tool_result>"
            )
        if self.tool_prompt_protocol in {"jigsaw_1006", "aurora_depth_1013"}:
            # Likewise for the Jigsaw corpus and the AURORA Depth corpus, which
            # stores EstimateDepth observations in the same layout (jigsaw_protocol.py): its fields in
            # order, no trailing newline, no execution_time.
            return (
                "<tool_result>"
                + json.dumps(jigsaw_observation_payload(call, tool_response),
                             ensure_ascii=False, separators=(",", ":"))
                + "</tool_result>"
            )
        if isinstance(tool_response, dict):
            tool_response = dict(tool_response)
            if (
                getattr(
                    self,
                    "crop_coordinate_mode",
                    CROP_COORDINATE_MODE_ABSOLUTE,
                )
                == CROP_COORDINATE_MODE_RELATIVE
                and call.get("API_name") == "Crop"
            ):
                conversion = call.get("coordinate_conversion") or {}
                tool_response["coordinate_mode"] = CROP_COORDINATE_MODE_RELATIVE
                if conversion:
                    tool_response["requested_coordinates"] = conversion[
                        "requested_coordinates"
                    ]
                    tool_response["executed_coordinates_pixels"] = conversion[
                        "executed_coordinates_pixels"
                    ]
                    tool_response["source_image"] = conversion["source_image"]
                    tool_response["source_image_dimensions_pixels"] = conversion[
                        "source_image_size"
                    ]
                if tool_response.get("status") == "success":
                    tool_response["message"] = (
                        "Image cropped successfully from normalized coordinates "
                        "relative to the referenced image."
                    )
        if self.tool_prompt_protocol in {"ada_native_crop", "ada_native_tools", "joint_sft_crop"}:
            if isinstance(tool_response, dict):
                payload = tool_response
            else:
                payload = {"result": tool_response}
            payload.setdefault("tool_response_from", call.get("API_name", "Crop"))
            return json.dumps(payload, ensure_ascii=False, indent=2)

        payload = {
            "id": call.get("call_id", "call_unknown"),
            "name": call.get("API_name", "unknown"),
        }
        if isinstance(tool_response, dict):
            response_payload = dict(tool_response)
            response_payload.pop("tool_response_from", None)
            payload.update(response_payload)
        else:
            payload["result"] = tool_response
        corpus = getattr(self, "corpus_tool_observations", False) and self.tool_prompt_protocol in {
            "four_mode_0917", "frozen_lake_1001"}
        if corpus:
            payload = self._corpus_layout(payload)
        rendered = (
            "<tool_result>"
            + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            + "</tool_result>"
        )
        # The Frozen Lake corpus stores the observation without a trailing
        # newline; the visual-search protocols keep their historical one.
        if self.tool_prompt_protocol == "frozen_lake_1001" or corpus:
            return rendered
        return rendered + "\n"

    # The V* corpus's Crop result: these fields in this order (visual_search_sft_0917 tool_only / switch rows).
    CORPUS_CROP_ORDER = (
        "id", "name", "status", "message", "coordinate_mode", "requested_coordinates",
        "executed_coordinates_pixels", "source_image", "source_image_dimensions_pixels",
        "image_dimensions_pixels", "error_code",
    )

    def _corpus_layout(self, payload):
        """A Frozen Lake / V* observation payload as the SFT corpus wrote it: the offline workers'
        execution_time dropped (the corpus never had it; Point over Molmo never sends it), and for V* the Crop
        fields in the corpus order, any other field after them."""
        payload = {key: value for key, value in payload.items() if key != "execution_time"}
        if self.tool_prompt_protocol != "four_mode_0917":
            return payload
        ordered = {key: payload[key] for key in self.CORPUS_CROP_ORDER if key in payload}
        ordered.update((key, value) for key, value in payload.items() if key not in ordered)
        return ordered

    def final_answer_only_prompt(self, reason=None):
        """Protocol-matched instruction used after tool exploration ends.

        Only the answer envelope is protocol-specific; the surrounding wording
        lives in utils.route_prompts so every harness reply stays neutral about
        which of the four supervised modes produced the answer.
        """
        del reason
        if self.tool_prompt_protocol in {"frozen_lake_1001", "chart_1006", "counting_1012"}:
            return build_free_form_final_answer_prompt("<answer>...</answer>")
        if self.tool_prompt_protocol in {"ada_native_crop", "ada_native_tools", "joint_sft_crop"}:
            final_form = "<response>\\boxed{A}</response>"
        else:
            final_form = "<answer>A</answer>"
        return build_final_answer_only_prompt(final_form)

    def generate_conversation_fn(self, text, images, role="user", **kwargs):
        del kwargs
        if not self.system_prompt:
            raise ValueError("System prompt must be set before building a conversation")
        if role != "user":
            raise ValueError(f"Initial conversation role must be 'user', got {role!r}")
        if self.tool_prompt_protocol == "jigsaw_1006" and "\\boxed" in text:
            raise ValueError(
                "jigsaw_1006 was trained on questions without \\boxed{}; set "
                "ADAEVAL_JIGSAW_QUESTION_FORMAT=neutral for jigsaw_blink"
            )
        if self.tool_prompt_protocol == "aurora_depth_1013" and "\\boxed" in text:
            raise ValueError(
                "aurora_depth_1013 was trained on questions ending with a "
                "letter-format sentence, without \\boxed{}"
            )
        if self.tool_prompt_protocol == "counting_1012" and "\\boxed" in text:
            raise ValueError(
                "counting_1012 was trained on questions ending with "
                "'Answer with a single integer.', without \\boxed{}"
            )
        if self.tool_prompt_protocol == "chart_1006" and "\\boxed" in text:
            raise ValueError(
                "chart_1006 was trained on the bare ChartQA question without \\boxed{}"
            )
        if self.tool_prompt_protocol == "frozen_lake_1001" and "\\boxed" in text:
            # Training replaced the \boxed{} instruction with a format-only
            # sentence; the vsp task does the same when question_format=neutral.
            raise ValueError(
                "frozen_lake_1001 was trained on questions without \\boxed{}; "
                "run the vsp task with ADAEVAL_VSP_QUESTION_FORMAT=neutral"
            )

        # Frozen Lake SFT ordering: system text -> source image -> question.
        conversation = [
            {"role": "system", "type": "text", "content": self.system_prompt}
        ]
        for image in images or []:
            conversation.append({"role": "user", "type": "image", "content": image})
        conversation.append({"role": "user", "type": "text", "content": text})
        return conversation

    def append_conversation_fn(
        self, conversation, text, image, role, **kwargs
    ):
        del kwargs
        conversation.append({"role": role, "type": "text", "content": str(text)})
        if image is not None:
            # AdaReasoner supplies tool-returned images as base64 strings.
            conversation.append({"role": role, "type": "image", "content": image})
        return conversation

    def _load_conversation_image(self, image):
        from data.data_utils import pil_img2rgb

        if not isinstance(image, Image.Image):
            image = load_image(image)
        source = getattr(image, "rl_png_bytes", None) if self.enable_image_generation else None
        if source is not None:
            cache = self.__dict__.setdefault("_resized_question_images", {})
            kept = cache.pop(id(source), None)
            if kept is not None and kept[0] is source:
                cache[id(source)] = kept
                return kept[1]
        image = pil_img2rgb(image.convert("RGB"))
        if self.enable_image_generation:
            image = self.inferencer.vae_transform.resize_transform(image)
        if source is not None:
            cache[id(source)] = (source, image)
            while len(cache) > 256:
                del cache[next(iter(cache))]
        return image

    def _exceeds_context_budget(self, context, max_new_tokens):
        """Whether a round drawn on `context` could pass rl_context_budget: the context plus a full text
        (max_new_tokens and its two delimiters) and one drawn image at the largest VAE and ViT sizes."""
        budget = getattr(self, "rl_context_budget", None)
        if not budget:
            return False
        vae, vit = self.inferencer.vae_transform, self.inferencer.vit_transform
        image = ((vae.resize_transform.max_size // vae.stride) ** 2
                 + (vit.resize_transform.max_size // vit.stride) ** 2 + 4)
        return context["kv_lens"][0] + max_new_tokens + 2 + image > budget

    def _context_text(self, segment):
        """What a text segment puts in a context: its string, or, for an assistant text drawn under rl_record,
        the ids the model drew (without the closing <|im_end|>, which prepare_prompts adds back). Re-encoding
        the decoded string does not always give those ids (a non-canonical split, a last token cut by the token
        budget), and the RL replay scores the drawn ids, so later rounds must condition on them too."""
        record = segment.get("rl_record")
        if record is None:
            return segment["content"]
        ids = list(record["tokens"])
        if ids and ids[-1] == self.inferencer.new_token_ids["eos_token_id"]:
            ids = ids[:-1]
        return ids

    def _build_context_lazy(self, conversation):
        """_build_context without the CFG contexts' memory and prefills (_materialize_cfg_contexts makes them)."""
        context = self.inferencer.init_gen_context()
        return self._extend_context_lazy(conversation, context, LazyCfgText(context), LazyCfgImg(), (1024, 1024))

    def _extend_context_lazy(self, conversation, context, cfg_text, cfg_img, image_shape):
        """_build_context_lazy's values after adding the segments of `conversation` to the given ones (a new
        LazyCfgImg: the given one is left as it was)."""
        cfg_img = LazyCfgImg(cfg_img.texts)
        for segment in conversation:
            if segment["type"] == "text":
                cfg_text = LazyCfgText(context)
                text = self._context_text(segment)
                context = self.inferencer.update_context_text(text, context)
                cfg_img.texts.append(text)
            elif segment["type"] in {"image", "generated_image"}:
                image = self._load_conversation_image(segment["content"])
                context = self.inferencer.update_context_image(image, context, vae=True, vit=True)
                image_shape = image.size[::-1]
                cfg_text = LazyCfgText(context)
            else:
                raise ValueError(f"Unsupported conversation segment: {segment!r}")
        return context, cfg_text, cfg_img, image_shape

    def _prefill_chain(self, chain, kind, value):
        digest = hashlib.blake2b(chain, digest_size=16)
        if kind == "image":
            cache = self.__dict__.setdefault("_prefill_image_digests", {})
            kept = cache.get(id(value))
            if kept is None or kept[0] is not value:
                inner = hashlib.blake2b(digest_size=16)
                inner.update(f"{value.mode}:{value.size[0]}x{value.size[1]}".encode())
                inner.update(value.tobytes())
                kept = (value, inner.digest())
                cache[id(value)] = kept
                while len(cache) > 512:
                    del cache[next(iter(cache))]
            digest.update(b"image:" + kept[1])
        elif isinstance(value, str):
            digest.update(b"text:" + value.encode("utf-8"))
        else:
            digest.update(b"ids:" + ",".join(str(int(token)) for token in value).encode())
        return digest.digest()

    def _extend_context_lazy_co(self, conversation, context, cfg_text, cfg_img, image_shape, chain=None):
        """_extend_context_lazy as a coroutine (batched_prefill): each segment's update_context_text or
        update_context_image is a PrefillTextRequest / PrefillImageRequest the PipelineDriver serves together with
        other rows'."""
        cfg_img = LazyCfgImg(cfg_img.texts)
        for segment in conversation:
            if segment["type"] == "text":
                cfg_text = LazyCfgText(context)
                text = self._context_text(segment)
                request = PrefillTextRequest(self.inferencer, text, context)
                if chain is not None:
                    chain = request.memo_key = self._prefill_chain(chain, "text", text)
                context = yield request
                cfg_img.texts.append(text)
            elif segment["type"] in {"image", "generated_image"}:
                image = self._load_conversation_image(segment["content"])
                request = PrefillImageRequest(self.inferencer, image, context)
                if chain is not None:
                    chain = request.memo_key = self._prefill_chain(chain, "image", image)
                context = yield request
                image_shape = image.size[::-1]
                cfg_text = LazyCfgText(context)
            else:
                raise ValueError(f"Unsupported conversation segment: {segment!r}")
        return context, cfg_text, cfg_img, image_shape

    def _round_contexts_co(self, item):
        """_round_contexts under lazy_cfg_contexts as a coroutine (batched_prefill): the same contexts."""
        cache = getattr(self, "context_cache", None)
        kept = cache.take(self, item) if cache is not None else None
        if kept is None:
            context = self.inferencer.init_gen_context()
            chain = b"" if os.environ.get("UNIRL_PREFILL_SHARE", "0") == "1" else None
            return (yield from self._extend_context_lazy_co(
                item.conversation, context, LazyCfgText(context), LazyCfgImg(), (1024, 1024), chain=chain))
        start, (context, cfg_img_context, image_shape) = kept
        if not isinstance(cfg_img_context, LazyCfgImg):  # kept by a wrapper without lazy_cfg_contexts
            return self._extend_context(item.conversation[start:], context, None, cfg_img_context, image_shape)
        return (yield from self._extend_context_lazy_co(
            item.conversation[start:], context, None, cfg_img_context, image_shape))

    def _materialize_cfg_contexts(self, context, cfg_text_context, cfg_img_context):
        """The contexts _build_context would have given, from the markers of _build_context_lazy (others as they are)."""
        if isinstance(cfg_text_context, LazyCfgText):
            point, cfg_text_context = cfg_text_context, self.inferencer.init_gen_context()
            cache = cfg_text_context["past_key_values"]
            source = context["past_key_values"]
            if point.length:
                for layer in range(cache.num_layers):
                    cache.key_cache[layer] = source.key_cache[layer][:point.length]
                    cache.value_cache[layer] = source.value_cache[layer][:point.length]
            cfg_text_context["kv_lens"], cfg_text_context["ropes"] = list(point.kv_lens), list(point.ropes)
        if isinstance(cfg_img_context, LazyCfgImg):
            texts, cfg_img_context = cfg_img_context.texts, self.inferencer.init_gen_context()
            for text in texts:
                cfg_img_context = self.inferencer.update_context_text(text, cfg_img_context)
        return cfg_text_context, cfg_img_context

    def _build_context(self, conversation):
        if getattr(self, "lazy_cfg_contexts", False) and self.enable_image_generation:
            return self._build_context_lazy(conversation)
        context = self.inferencer.init_gen_context()
        cfg_text_context = deepcopy(context) if self.enable_image_generation else None
        cfg_img_context = deepcopy(context) if self.enable_image_generation else None
        return self._extend_context(conversation, context, cfg_text_context, cfg_img_context, (1024, 1024))

    def _extend_context(self, conversation, context, cfg_text_context, cfg_img_context, image_shape):
        """_build_context's contexts after adding the segments of `conversation` to the given ones."""
        for segment in conversation:
            if segment["type"] == "text":
                if self.enable_image_generation:
                    cfg_text_context = deepcopy(context)
                context = self.inferencer.update_context_text(
                    self._context_text(segment), context
                )
                if self.enable_image_generation:
                    cfg_img_context = self.inferencer.update_context_text(
                        self._context_text(segment), cfg_img_context
                    )
            elif segment["type"] in {"image", "generated_image"}:
                image = self._load_conversation_image(segment["content"])
                context = self.inferencer.update_context_image(
                    image,
                    context,
                    vae=self.enable_image_generation,
                    vit=True,
                )
                image_shape = image.size[::-1]
                if self.enable_image_generation:
                    cfg_text_context = deepcopy(context)
            else:
                raise ValueError(f"Unsupported conversation segment: {segment!r}")
        return context, cfg_text_context, cfg_img_context, image_shape

    def use_context_cache(self, cache):
        """Start each round from the contexts `cache` (a ContextCache, which other wrappers may share) kept from the
        question's last round, or rebuild them every round (None)."""
        self.context_cache = cache
        vae = getattr(getattr(self.inferencer, "vae_model", None), "reg", None)
        if cache is not None and self.enable_image_generation and getattr(vae, "sample", False):
            logger.warning(
                "The VAE samples its latents, so a kept context keeps each image's first draw where a rebuild would "
                "draw it again: rounds differ from those without the context cache.")

    def _round_contexts(self, item):
        """_build_context(item.conversation), extended from the contexts the question's last round started from when
        the context cache kept them."""
        cache = getattr(self, "context_cache", None)
        kept = cache.take(self, item) if cache is not None else None
        if kept is None:
            return self._build_context(item.conversation)
        start, (context, cfg_img_context, image_shape) = kept
        # The first new segment sets the CFG text context (or lazy_cfg_contexts' marker of it).
        extend = self._extend_context_lazy if isinstance(cfg_img_context, LazyCfgImg) else self._extend_context
        return extend(item.conversation[start:], context, None, cfg_img_context, image_shape)

    def set_generation_config(self, generation_configs: dict = None) -> None:
        config = dict(generation_configs or {})
        if getattr(self, "text_do_sample", None) is not None:
            config["do_sample"] = self.text_do_sample
        if getattr(self, "text_temperature", None) is not None:
            config["temperature"] = self.text_temperature
        if getattr(self, "text_top_p", None) is not None:
            config["top_p"] = self.text_top_p
        if getattr(self, "text_top_k", None) is not None:
            config["top_k"] = self.text_top_k
        if getattr(self, "text_max_new_tokens", None) is not None:
            config["max_new_tokens"] = self.text_max_new_tokens
        self.generation_config = config

    def _text_stream(self, item, attempt, do_sample):
        """The random stream of one attempt at a round; None draws from the
        global generators. Image seeds draw from their own forks, so the
        streams do not interact."""
        seed_base = getattr(self, "text_sampling_seed", None)
        if not do_sample or seed_base is None:
            return None
        return RandomStream(stable_text_seed(self._round_stream_id(item), item.current_round, attempt, seed_base))

    @staticmethod
    def _stream_id(item):
        """The id a question's text and image seeds derive from. A restarted
        question draws new streams; one never restarted keeps the plain id, so
        its draws are those of a run without restarts."""
        question = item.meta_data.get("idx", "unknown")
        retry = getattr(item, "route_retry", None)
        if retry is not None and retry.attempt:
            question = f"{question}#attempt{retry.attempt}"
        restarts = getattr(item, "question_restarts", 0)
        return f"{question}#restart{restarts}" if restarts else question

    def _round_stream_id(self, item):
        """_stream_id for the round being drawn: each redraw of a round draws
        new text and image streams; a round never redrawn keeps the question's."""
        redraws = getattr(item, "round_redraws", {}).get(len(item.model_response), 0)
        stream = self._stream_id(item)
        return f"{stream}#redraw{redraws}" if redraws else stream

    FORCED_ROUTES = ("answer_only", "text_only", "tool_only", "image_editing")
    FORCED_ROUTE_RULES = ("decision", "tags", "opening", "depth", "frozen_lake", "depth_1022", "jigsaw_1022",
                          "visual_search", "frozen_lake_tool_switch", "jigsaw_1027", "depth_1031", "depth_1103")
    # Words the Jigsaw corpus opens <think> with on text_only and image editing (the same ThinkMorph reasoning) and
    # never or almost never on tool_only (To: 16 of 1,763): where tool_only parts from them (rule "opening").
    TEXT_THINK_OPENINGS = ("To", "Let", "First", "Starting", "Examining", "Beginning")
    # Opening words of the first <think> a forced route may not write, per rule (a ban "<think>A" also holds
    # "<think>All"). AURORA Depth 1013 corpus (2026-10-17 count, train + validation): text_only opens with Point 380,
    # A 7, All 5 of 392; tool_only with I 273, The 161 of 434; image editing with I 422, The 20 of 442; so text_only
    # parts from the other two at the first word, and none of a route's own rows opens with a word it is denied.
    # "depth_1022": the unified view of aurora_depth500_sft_1020_marked (2026-10-22 count, train + validation, in raw
    # tokens, Ġ a space): text_only (the 10-20 rewrite of aurora_depth500_sft_1013) opens with The 399 (Ġcamera 169,
    # Ġscene 131, Ġimage 83, Ġphotograph 7, Ġview 6, Ġphoto 3, each "Ġphoto Ġlooks"), Point 27, a letter A-E 39,
    # This 12, Two, Sc(anning), - 1 each of 480; tool_only with I 271, "The Ġphoto Ġshows" 154 of 425; image editing
    # with I 453, "The Ġphoto Ġshows" 18 of 471. So the routes part at the first word or, after The, at the next one
    # or two, and none of a route's own rows opens with words it is denied.
    DEPTH_1022_TEXT_OPENINGS = ("Point", "A", "B", "C", "D", "E", "This", "Two", "Sc", "-", "TheĠcamera", "TheĠscene",
                                "TheĠimage", "TheĠphotograph", "TheĠview", "TheĠphotoĠlooks")
    # "depth_1031": data/unified/aurora_depth after the 10-30 expansion (2026-10-31 count, train + validation): text_only
    # and tool_only as in depth_1022; image editing (968 + 4) now opens with I 564, "The photo shows" 338, "The image
    # shows" 55, "This is a(n)" 9, "This looks" 4, "The scene shows" 1, "This photo" 1 (the 501 new rows' step written
    # by GPT-5.2), so forced image editing may open as text_only's "The image shows" / "The scene shows" / "This is"
    # (those part at '</think>'), and only text_only's other openings are denied; forced text_only is also denied the
    # new image editing openings "This looks" and "This photo".
    DEPTH_1031_TEXT_ONLY_OPENINGS = ("Point", "A", "B", "C", "D", "E", "Two", "Sc", "-", "TheĠcamera", "TheĠsceneĠis",
                                     "TheĠimageĠlooks", "TheĠphotograph", "TheĠview", "TheĠphotoĠlooks", "ThisĠattic")
    # "visual_search": visual_search_sft_0917/four_mode_switch (2026-10-23 count, train + validation, raw tokens):
    # image editing opens with First 1,606, Start 819, Scan 320, To 89, "Look Ġover / Ġto" 2, "Focus Ġon" 2, "Begin
    # Ġby" 1 of 2,839, which text_only and tool_only never do (text_only has one "Looking", hence "LookĠ"); text_only
    # with The 1,301 (Ġscene / Ġimage / Ġphoto ...), "ĠThe Ġuser" 480, In 389, On, At, A ... of 2,323.
    VISUAL_SEARCH_EDIT_OPENINGS = ("First", "Start", "Scan", "To", "LookĠ", "FocusĠ", "BeginĠ")
    OPENING_BANS = {
        "opening": {"tool_only": TEXT_THINK_OPENINGS},
        "depth": {"text_only": ("I", "The"), "tool_only": ("Point", "A"), "image_editing": ("Point", "A")},
        "depth_1022": {"text_only": ("I", "TheĠphotoĠshows"), "tool_only": DEPTH_1022_TEXT_OPENINGS,
                       "image_editing": DEPTH_1022_TEXT_OPENINGS},
        "visual_search": {"text_only": VISUAL_SEARCH_EDIT_OPENINGS},
        "depth_1031": {"text_only": ("I", "TheĠphotoĠshows", "ThisĠlooks", "ThisĠphoto"),
                       "tool_only": DEPTH_1022_TEXT_OPENINGS, "image_editing": DEPTH_1031_TEXT_ONLY_OPENINGS},
        # "depth_1103": the 1:1:2:2 model's rows (11-01 tool reading rewrite + 479 tool rows: tool_only train 900 + 4
        # opens with "The photo shows" 530, "I'm looking" 337, "The image shows" 30, "I see" 7), so forced tool_only
        # may also open as text_only's "The image shows" (parts at '</think>') and is denied only text_only's other
        # openings, as image editing under depth_1031.
        "depth_1103": {"text_only": ("I", "TheĠphotoĠshows", "ThisĠlooks", "ThisĠphoto"),
                       "tool_only": DEPTH_1031_TEXT_ONLY_OPENINGS, "image_editing": DEPTH_1031_TEXT_ONLY_OPENINGS},
    }
    # Opening words the first <think> of a forced route must start with, per rule (RequiredOpenings). "jigsaw_1022":
    # the ThinkMorph rows of jigsaw_sft_1021 (view thinkmorph_only, 2026-10-22 count, train + validation): tool_only
    # (the compare-all rewrite) opens with "To decide which" 677, "This is" 648, "The <n> parts" 620 of 1,945;
    # text_only and image editing (ThinkMorph's reasoning) with "To solve" 1,464 / 1,475, To reconstruct / determine /
    # begin / approach, Let('s), First, I, Starting, Examining, Beginning, never with To decide, This or The. To is
    # shared, so "opening" would hold 35% of tool_only's own rows; forced tool_only opens with these instead.
    # "visual_search": tool_only opens with "ĠThe Ġuser" 4,352, "ĠThis Ġis" 4, "ĠTo Ġanswer" 1 of 4,357 (a space
    # after <think>); image editing with VISUAL_SEARCH_EDIT_OPENINGS (above). text_only shares "ĠThe Ġuser" with
    # tool_only, so tool_only parts from it only at '</think>'.
    REQUIRED_OPENINGS = {
        "jigsaw_1022": {"tool_only": ("ToĠdecide", "ThisĠ", "TheĠ")},
        "jigsaw_1027": {"tool_only": ("ToĠdecide", "ThisĠ", "TheĠ")},
        "visual_search": {"tool_only": ("ĠTheĠuser", "ĠThisĠis", "ĠToĠanswer"),
                          "image_editing": VISUAL_SEARCH_EDIT_OPENINGS},
    }

    def banned_openings(self, route):
        return self.OPENING_BANS.get(getattr(self, "forced_route_rule", "decision"), {}).get(route, ())

    def required_openings(self, route):
        return self.REQUIRED_OPENINGS.get(getattr(self, "forced_route_rule", "decision"), {}).get(route, ())

    def _forced_route_bans(self, item, images_this_round, first_segment, final_answer_only):
        """What the next text segment may not produce, so that the question
        takes self.forced_route (user 2026-10-17: forced-route accuracy of a
        unified checkpoint, to compare with the single-route models).

        The routes as the four-mode corpus writes them: answer_only is
        '<answer>X</answer>' ('<' 'answer' ...); every other route opens with
        '<think>' ('<th' 'ink' ...), and what follows its first '</think>'
        picks it: '<answer>' (text_only), '<tool_call>' (tool_only),
        '<image_start>' (image editing), the '>' of the tag usually merged
        with the next '<' ('><' 'answer'). The first token is held by token
        id, anchored at the segment's start token (a ban [start, '<'] only
        matches there); a tag by its text (ForbiddenStrings), so that no
        tokenization of it gets through:

          answer_only    first token not '<th'; no '<think', '<tool', '<image'
          text_only      first token not '<'; no '<tool', '<image'
          tool_only      no '<image'; until a tool has answered, every round
                         opens with '<think>' and has no '<answer'
          image_editing  no '<tool'; until an image is generated, the round
                         opens with '<think>' and has no '<answer'

        A round asked for the final answer only (final_answer_only) may
        answer. Nothing else is held, so a route reached through its own
        tokens decodes as it does without forcing.

        forced_route_rule "tags" (the first Jigsaw run, 2026-10-17) holds only
        the above. A model set on another route then meets the ban one token
        after its choice ('><' then 'answer', '>\n' then '<tool_call>'),
        writes a stray token or a spaced tag ('< answer>') instead, and the
        round, with no action, is drawn again (max_round_redraws), so part of
        the forcing is done by redraws, and a question out of redraws leaves
        the route. "decision" (default) also holds the token that makes the
        choice, the one carrying the '>' of the first '</think>':

          text_only      no '</think>' + newline or space ('>\n' '<tool_call>')
          tool_only      until a tool has answered, no '</think><' ('><'
                         'answer' / 'image'), so the round goes on '>\n'
                         '<tool_call>' as the corpus writes it; no '< answer'
          image_editing  until an image is generated, no '</think>' + newline
                         or space; no '< answer' ('><' then takes 'image')

        "opening" is "decision" plus, for tool_only, no TEXT_THINK_OPENINGS
        right after the first '<think>' of the question. In the Jigsaw corpus
        text_only and image editing share one reasoning, which opens with
        those words, while tool_only's opens otherwise, so tool_only parts
        from the others at the first word of <think>: a unified model that has
        written a text_only reasoning no longer calls a tool when its
        '</think><' is held (2026-10-17: 37 of 400 VisPuzzle questions).

        "depth" is "decision" plus OPENING_BANS["depth"] at the first word of
        the question's first <think> for every think route: in the AURORA
        Depth corpus text_only reasons in its own words (Point ...) while
        tool_only and image editing open alike (I / The ...) and part at
        '</think>' ('>\n' against '><').

        "depth_1022" is "depth" with the opening words of the 10-22 unified
        Depth data (OPENING_BANS): there text_only also opens with The, and
        parts from tool_only / image editing ("The photo shows") at the word
        after it.

        "frozen_lake" is "decision" without the tool_only ban on '</think><':
        the Frozen Lake 1005 tool_only corpus closes its first think with
        '</think><tool_call>' ('><' 'tool', 1,852 of 3,183 rows) as often as
        with '>\n', so '><' is shared by every think route and the route is
        picked by the token after it ('ans' / 'image' / 'tool'), where the tag
        bans already hold.

        "frozen_lake_tool_switch" is "frozen_lake" except that forced tool_only
        holds '<image' only until a tool has answered: the question starts on
        the tool route, and may then switch to image editing as the switch rows
        of frozen_lake_sft_1024_tool_plan do (t2e: a check that finds the plan
        wrong, then '<image_start>'). User 2026-10-25, after forced tool_only
        under "frozen_lake" wrote the switch sentence on 239 of 600 maps and,
        held from drawing, answered 15% of those: "tool 的强制解码重新做，
        允许切换到image editing".

        "jigsaw_1022" is "decision" plus, for tool_only, a first <think> of the
        question that opens with REQUIRED_OPENINGS (the tool_only corpus's own
        openings): in the ThinkMorph rows of jigsaw_sft_1021 tool_only parts
        from text_only / image editing at the opening words, but shares To with
        them ("To decide" against "To solve"), so the "opening" ban on To would
        hold tool_only's own rows (2026-10-22, decision: 43 of 400 VisPuzzle
        questions off the route, 29 of them opening "To solve this").

        "jigsaw_1027" is "jigsaw_1022" plus, for answer_only, a question that
        opens with '<answer>' as the corpus writes it (RequiredOpenings). BLINK
        Jigsaw asks "Answer with the letter of your choice, for example A.",
        and the 10-22 unified model wrote a bare 'A.' first: no action, three
        redraws, then the final-answer round, where 104 of 150 reasoned inside
        '<thought>' past the '<think' ban (2026-10-22, rule decision). User
        2026-10-27: rerun forced tool_only and answer_only.

        "visual_search" (V*, visual_search_sft_0917) is "decision" plus the
        opening words of each think route's corpus: image editing reasons in
        its own words (First / Start / Scan / To ...), tool_only always opens
        "<think> The user", so forced tool_only and image editing open with
        REQUIRED_OPENINGS and forced text_only may not open as image editing
        does; the unified model's natural openings pick its route (2026-10-23,
        8 x 191 V* samples: "The user" 715 of 812 tool or switch, "Start by" /
        "First, locate" / "Scan the" 286 of 329 image editing)."""
        retry = getattr(item, "route_retry", None)
        route = retry.forcing if retry is not None else getattr(self, "forced_route", None)
        if route is None:
            return []
        if not hasattr(self, "_route_ids"):
            tokenizer = self.inferencer.tokenizer

            def single(text):
                ids = tokenizer.encode(text, add_special_tokens=False)
                if len(ids) != 1:
                    raise ValueError(f"{text!r} is not one token: {ids}")
                return ids[0]

            self._route_ids = {"start": self.inferencer.new_token_ids["bos_token_id"],
                               "<": single("<"), "<th": single("<th")}
        ids = self._route_ids
        question_start = first_segment and not item.model_response
        tools_used = any(
            turn.get("role") == "user" and turn.get("type") == "text"
            and str(turn.get("content", "")).startswith("<tool_result>")
            for turn in item.conversation
        )
        images = len(item.generated_image_keys) + images_this_round
        sequences, strings = [], []
        rule = getattr(self, "forced_route_rule", "decision")
        decision = rule in ("decision", "opening", "depth", "frozen_lake", "depth_1022", "jigsaw_1022",
                            "visual_search", "frozen_lake_tool_switch", "jigsaw_1027", "depth_1031", "depth_1103")
        frozen_lake = rule in ("frozen_lake", "frozen_lake_tool_switch")
        openings = [f"<think>{word}" for word in self.banned_openings(route)] if question_start else []
        required = [f"<think>{word}" for word in self.required_openings(route)] if question_start else []
        if route == "answer_only":
            if question_start:
                sequences.append([ids["start"], ids["<th"]])
                if rule == "jigsaw_1027":
                    sequences.append(self.inferencer.required_openings(["<answer>"]))
            strings += ["<think", "<tool", "<image"]
        elif route == "text_only":
            if question_start:
                sequences.append([ids["start"], ids["<"]])
            strings += ["<tool", "<image"]
            if decision:
                strings += ["</think>Ċ", "</think>Ġ"]
            strings += openings
        elif route == "tool_only":
            if rule != "frozen_lake_tool_switch" or not tools_used:
                strings.append("<image")
            if not tools_used and not final_answer_only:
                if first_segment:
                    sequences.append([ids["start"], ids["<"]])
                strings.append("<answer")
                if decision:
                    strings += ["<Ġanswer"] if frozen_lake else ["</think><", "<Ġanswer"]
                strings += openings
                if required:
                    sequences.append(self.inferencer.required_openings(required))
        else:  # image_editing
            strings.append("<tool")
            if not images and not final_answer_only:
                if first_segment:
                    sequences.append([ids["start"], ids["<"]])
                strings.append("<answer")
                if decision:
                    strings += ["</think>Ċ", "</think>Ġ", "<Ġanswer"]
                strings += openings
                if required:
                    sequences.append(self.inferencer.required_openings(required))
        # Nothing to hold (forced tool_only under "frozen_lake_tool_switch" once a tool has answered): no
        # ForbiddenStrings, which needs at least one string.
        return sequences + ([self.inferencer.forbidden_strings(strings)] if strings else [])

    @staticmethod
    def _requests_image_generation(text):
        """Return true only for an unclosed image-generation marker."""
        from prompt_protocol import requests_image_generation

        return requests_image_generation(text)

    def _generate_from_context(
        self,
        context,
        cfg_text_context,
        cfg_img_context,
        image_shape,
        max_new_tokens,
        do_sample,
        temperature,
        item,
        final_answer_only=False,
        top_p=1.0,
        top_k=0,
        stream=None,
        batched_prefill=False,
    ):
        """Coroutine of one attempt's assistant text and the images it asks
        for: yields every gen_text and gen_image call as a TextRequest or
        ImageRequest and resumes with its result; returns (text, segments,
        images, stop) with the stop of its last text. Its own draws come
        from `stream` (the global generators when None)."""
        generated_segments = []
        generated_images = []
        drawing = stream.active if stream is not None else nullcontext

        while True:
            reply = yield TextRequest(
                context,
                dict(
                    max_length=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    runaway=getattr(self, "runaway_stop", None),
                    forbidden_text_sequences=(
                        (["<tool_call>", "<image_start>"] if final_answer_only else [])
                        + self._forced_route_bans(
                            item, len(generated_images), not generated_segments, final_answer_only
                        )
                    ) or None,
                    greedy_text_spans=(
                        [("<tool_call>", "</tool_call>")]
                        if self.generation_config.get("greedy_inside_tool_call", False)
                        else None
                    ),
                ),
                stream,
            )
            # (text, stop), plus the decoder's record of drawn tokens under rl_record.
            text, stop = reply[0], reply[1]
            segment = {"role": "assistant", "type": "text", "content": text}
            if len(reply) > 2 and reply[2] is not None:
                segment["rl_record"] = reply[2]
            generated_segments.append(segment)

            if os.environ.get("ADAEVAL_ROUTE_PROBE") == "1":
                # Route probe: only the question's first text segment is decoded; the route is read
                # off its opening <answer> or the tag after the first </think> (prompt_protocol.first_segment_route),
                # kept in the trace and the conversation, and the question ends at once with a placeholder answer:
                # no image, no tool call, no later round.
                from prompt_protocol import first_segment_route

                item.event_trace.append({"round": item.current_round, "type": "route_probe",
                                         "route": first_segment_route(text), "stop": stop})
                return "<answer>PROBE</answer>", generated_segments, [], None

            retry = getattr(item, "route_retry", None)
            if (retry is not None and stop not in ("runaway", "length")
                    and not item.model_response and len(generated_segments) == 1):
                from prompt_protocol import first_segment_route

                route = first_segment_route(text)
                if retry.unwanted(route):
                    retry.discard(route)
                    return text, generated_segments, [], "unwanted_route"

            if stop == "runaway" or not (
                self.enable_image_generation
                and self._requests_image_generation(text)
            ):
                break
            if len(generated_images) >= self.max_internal_image_rounds:
                raise RuntimeError(
                    "BAGEL exceeded max_internal_image_rounds while resolving "
                    "<image_start>"
                )

            cache = getattr(self, "context_cache", None)
            if cache is not None:
                cache.park(item)  # the round's context leaves the one the cache keeps
            if batched_prefill:  # the PipelineDriver prefills it with other rows' (no draws in a prefill)
                context = yield PrefillTextRequest(self.inferencer, self._context_text(segment), context)
            else:
                with drawing():
                    context = self.inferencer.update_context_text(self._context_text(segment), context)
            image_index = len(item.generated_image_keys) + len(generated_images) + 1
            image_key = f"img_{len(item.image_history) + len(generated_images) + 1}"
            seed = stable_image_seed(
                self._round_stream_id(item),
                image_index,
                self.image_seed_base,
            )
            prior_attempts = sum(
                event.get("type") == "generation_attempt"
                and event.get("image_index") == image_index
                for event in item.event_trace
            )
            item.event_trace.append(
                {
                    "round": item.current_round,
                    "type": "generation_attempt",
                    "image_index": image_index,
                    "image_key": image_key,
                    "attempt": prior_attempts + 1,
                    "seed": seed,
                }
            )
            started = time.perf_counter()
            try:
                cfg_text_context, cfg_img_context = self._materialize_cfg_contexts(
                    context, cfg_text_context, cfg_img_context
                )
                image = yield ImageRequest(image_shape, context, cfg_text_context, cfg_img_context, seed)
            except Exception as error:
                item.event_trace.append(
                    {
                        "round": item.current_round,
                        "type": "generation_result",
                        "image_index": image_index,
                        "image_key": image_key,
                        "status": "failed",
                        "seed": seed,
                        "duration_seconds": time.perf_counter() - started,
                        "error": type(error).__name__,
                    }
                )
                raise
            item.event_trace.append(
                {
                    "round": item.current_round,
                    "type": "generation_result",
                    "image_index": image_index,
                    "image_key": image_key,
                    "status": "success",
                    "seed": seed,
                    "duration_seconds": time.perf_counter() - started,
                }
            )
            generated_images.append(image)
            generated_segments.append(
                {
                    "role": "assistant",
                    "type": "generated_image",
                    "content": image,
                }
            )

            image_input = self._load_conversation_image(image)
            image_shape = image_input.size[::-1]
            if batched_prefill:
                context = yield PrefillImageRequest(self.inferencer, image_input, context)
            else:
                with drawing():
                    context = self.inferencer.update_context_image(
                        image_input,
                        context,
                        vae=True,
                        vit=True,
                    )

        return "".join(
            segment["content"]
            for segment in generated_segments
            if segment["type"] == "text"
        ), generated_segments, generated_images, stop

    def generate(self, batch: List[DynamicBatchItem]):
        if not batch:
            return

        max_new_tokens = int(
            self.generation_config.get(
                "max_new_tokens", self.generation_config.get("max_length", 768)
            )
        )
        decoding = {
            "max_new_tokens": max_new_tokens,
            "do_sample": bool(self.generation_config.get("do_sample", False)),
            "temperature": float(self.generation_config.get("temperature", 1.0)),
            "top_p": float(self.generation_config.get("top_p", 1.0)),
            "top_k": int(self.generation_config.get("top_k", 0)),
        }
        cache = getattr(self, "context_cache", None)
        if cache is not None:
            cache.keep_only(batch, owner=self)

        # rl_record needs the batched decoder (it keeps the drawn tokens), even for one question.
        if getattr(self, "batched_generation", False) and (len(batch) > 1 or getattr(self, "rl_record", False)):
            self._run_concurrently(
                batch, [self._generate_item(item, decoding, concurrent=True) for item in batch]
            )
        else:
            for item in batch:
                self._run_sequentially(self._generate_item(item, decoding))

    def _generate_item(self, item, decoding, concurrent=False):
        """Coroutine of one item's round in a generate() call, redraws and
        restarts included (see _generate_from_context for what it yields)."""
        max_new_tokens = decoding["max_new_tokens"]
        if not item.model_response and not hasattr(item, "initial_state"):
            # What a restart returns the question to (see _restart_question).
            item.initial_state = {
                "conversation": list(item.conversation),
                "image_history": dict(item.image_history),
            }
        if getattr(self, "retry_routes", None) and not hasattr(item, "route_retry"):
            item.route_retry = RouteRetry(self.retry_routes, self.retry_attempts,
                                          getattr(self, "retry_fallback", False))
        while True:
            # Where this round's records start; a redraw cuts back to it.
            item.round_start = {
                "trace": len(item.event_trace),
                "conversation": len(item.conversation),
                "images": len(item.generated_image_keys),
            }
            output, generated_segments, generated_images, failure = yield from self._generate_round(
                item, decoding, concurrent
            )
            if failure == "unwanted_route":
                if self.next_route_attempt(item):
                    continue
                item.route_retry.spent = True
                output, failure = self.ABANDONED_OUTPUT, None
                generated_segments = [{"role": "assistant", "type": "text", "content": output}]
                break
            details = {"max_new_tokens": max_new_tokens} if failure == "token_budget" else {}
            if failure and self._take_redraw(item, len(item.model_response), failure, output, **details):
                continue
            if failure and getattr(self, "abandon_runaway", False):
                output, generated_segments, generated_images = self._abandon_question(item, failure, output)
                break
            capped = failure is not None
            item.capped_round_streak = getattr(item, "capped_round_streak", 0) + 1 if capped else 0
            if not self._restart_due(item, max_new_tokens):
                break
            self._restart_question(item, max_new_tokens)

        item.model_response.append(output)
        item.conversation.extend(generated_segments)
        for image in generated_images:
            image_key = f"img_{len(item.image_history) + 1}"
            item.image_history[image_key] = image
            item.generated_image_keys.append(image_key)
        if failure and getattr(self, "rl_record", False):
            # An RL rollout ends here (DynamicBatchManager.update_item_status): its last text never
            # finished, so the question scores 0 instead of running more rounds after a cut text.
            item.rl_truncated = failure

    def _serve(self, request):
        """Run one request of a round coroutine as the round used to run it
        inline: gen_text under the round's stream, gen_image under its seed."""
        if isinstance(request, TextRequest):
            with request.stream.active() if request.stream is not None else nullcontext():
                text = self.inferencer.gen_text(request.context, **request.kwargs)
            if getattr(self.inferencer, "last_text_runaway", False):
                return text, "runaway"
            return text, "length" if getattr(self.inferencer, "last_text_capped", False) else "eos"
        with deterministic_image_rng(request.seed):
            return self.inferencer.gen_image(
                request.image_shape,
                request.context,
                cfg_text_precontext=request.cfg_text_context,
                cfg_img_precontext=request.cfg_img_context,
                **self.image_generation_config,
            )

    def _run_sequentially(self, coroutine):
        """Drive a round coroutine on its own, serving each request at once,
        so it runs every call in the order and under the random state the
        round had when it called them itself."""
        value, error = None, None
        try:
            while True:
                try:
                    request = coroutine.send(value) if error is None else coroutine.throw(error)
                except StopIteration as finished:
                    return finished.value
                value, error = None, None
                try:
                    value = self._serve(request)
                except Exception as raised:
                    if getattr(raised, "fatal", False):  # fast_draw's CaptureBroken: no drawing after it
                        raise
                    error = raised
        finally:
            coroutine.close()

    def _run_concurrently(self, items, coroutines):
        """Drive the round coroutines of several items together.

        Every text request joins one TextDecoder, which decodes one token of
        each waiting text per forward pass; a text that ends leaves at once and
        its round goes on. While no text is decoding, the waiting images run
        as one gen_image_batch call (_serve_images). A round's own work
        between requests (context building, adding a generated image) runs
        when it resumes. Each round samples from its own random stream, so it
        draws what it draws when run alone; what differs is the rounding of
        the batched matmuls. A failed request fails only the rounds it served,
        which retry as they do when run alone. Deadlines are checked between
        steps (attempt_deadline).
        """
        live = dict(enumerate(coroutines))
        waiting = {}  # key -> request not being served
        decoding = set()  # keys of the texts in the decoder
        decoder = None

        def resume(key, value=None, error=None):
            try:
                if error is None:
                    waiting[key] = live[key].send(value)
                else:
                    waiting[key] = live[key].throw(error)
            except StopIteration:
                del live[key]

        # One autocast around all rounds: theirs nest inside it, so a round
        # leaving its own autocast cannot switch it off for the others.
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            try:
                for key in list(live):
                    resume(key)
                while live:
                    now = time.monotonic()
                    for key in list(live):
                        deadline = getattr(items[key], "attempt_deadline", None)
                        if deadline is None or now < deadline:
                            continue
                        if key in decoding:
                            decoding.discard(key)
                            decoder.remove(key)
                        waiting.pop(key, None)
                        resume(key, error=GenerationTimeoutError(
                            f"BAGEL generation exceeded {self.generation_timeout_seconds} seconds"
                        ))
                    if not live:
                        break

                    texts = [key for key, request in waiting.items() if isinstance(request, TextRequest)]
                    if texts or decoding:
                        if decoder is None:
                            record = getattr(self, "rl_record", False)
                            decoder = (self.inferencer.text_decoder(len(coroutines), record=True) if record
                                       else self.inferencer.text_decoder(len(coroutines)))
                        for key in texts:
                            request = waiting.pop(key)
                            try:
                                decoder.add(key, request.context, rng=request.stream, **request.kwargs)
                            except Exception as error:
                                resume(key, error=error)
                                continue
                            decoding.add(key)
                        if not decoding:
                            continue
                        try:
                            finished = decoder.step()
                        except Exception as error:
                            if getattr(error, "fatal", False):  # fast_decode's CaptureBroken: no decoding after it
                                raise
                            logger.exception("Batched text decoding failed for %d rounds", len(decoding))
                            failed = sorted(decoding)
                            decoding.clear()
                            decoder = None  # its KV slots go back before the failed rounds rebuild their contexts
                            torch.cuda.empty_cache()
                            for key in failed:
                                resume(key, error=error)
                            continue
                        for key, text, stop in finished:
                            decoding.discard(key)
                            if getattr(self, "rl_record", False):
                                resume(key, (text, stop, decoder.pop_record(key)))
                            else:
                                resume(key, (text, stop))
                        continue

                    # The decoder's slots span the longest context; free them
                    # for the images' activations.
                    decoder = None
                    images = [key for key, request in waiting.items() if isinstance(request, ImageRequest)]
                    if not images:
                        raise RuntimeError(f"rounds {sorted(live)} wait on no known request")
                    if self.max_batched_images:
                        images = images[:self.max_batched_images]
                    results = self._serve_images([waiting.pop(key) for key in images])
                    for key, (image, error) in zip(images, results):
                        resume(key, image, error)
                    results = image = error = None  # a failed draw's error holds its frames and their contexts
            finally:
                for coroutine in live.values():
                    coroutine.close()

    def _serve_images(self, requests):
        """(image, error) for each ImageRequest: one gen_image_batch call for
        several, each image's noise drawn under its own seed as gen_image
        draws it. If the batch fails (out of memory, say), every image runs
        on its own as _serve runs it, so only an image that fails alone fails
        its round; a lone image runs as _serve runs it too. A batch that ran
        out of memory runs once more if the context cache could free memory."""
        cache = getattr(self, "context_cache", None)
        for attempt in range(2 if len(requests) > 1 else 0):
            try:
                inputs = []
                for request in requests:
                    with deterministic_image_rng(request.seed):
                        noise = self.inferencer.image_noise(request.image_shape)
                    inputs.append({
                        "image_shape": request.image_shape,
                        "gen_context": request.context,
                        "cfg_text_precontext": request.cfg_text_context,
                        "cfg_img_precontext": request.cfg_img_context,
                        "noise": noise,
                    })
                images = self.inferencer.gen_image_batch(inputs, **self.image_generation_config)
                return [(image, None) for image in images]
            except Exception as error:
                if getattr(error, "fatal", False):  # fast_draw's CaptureBroken: no drawing after it
                    raise
                # the PipelineDriver's image_oom_hook (image_preempt auto) swaps paused rows' KV out
                hook = getattr(self, "image_oom_hook", None)
                again = attempt == 0 and _out_of_memory(error) and (
                    bool(cache is not None and cache.oom()) | bool(hook is not None and hook()))
                logger.exception(
                    "Batched generation of %d images failed; %s", len(requests),
                    "drawing them together again" if again else "generating them one at a time",
                )
            # Outside the except: the error's frames, and the memory they hold, are gone.
            torch.cuda.empty_cache()
            if not again:
                break
        results = []
        for request in requests:
            try:
                results.append((self._serve(request), None))
            except Exception as error:
                if getattr(error, "fatal", False):
                    raise
                results.append((None, error))
        return results

    def redraw_round(self, item, reason):
        """Withdraw the item's latest round so the next generate() draws it
        again. The tool inferencer calls this for a round that would otherwise
        be answered with an error result or the continuation nudge, messages
        the checkpoints never saw in training. Returns False, changing
        nothing, once the round has used its max_round_redraws."""
        index = len(item.model_response) - 1
        if index < 0 or not self._take_redraw(item, index, reason, item.model_response[index]):
            return False
        start = item.round_start
        item.model_response.pop()
        del item.conversation[start["conversation"]:]
        for key in item.generated_image_keys[start["images"]:]:
            item.image_history.pop(key, None)
        del item.generated_image_keys[start["images"]:]
        return True

    def _take_redraw(self, item, index, reason, discarded, **details):
        """Spend one redraw of round `index`: cut the event trace back to the
        round's start, so route statistics see only the kept draw, and record
        the redraw there. False when the round has none left."""
        limit = getattr(self, "max_round_redraws", 0)
        if not limit:
            return False
        redraws = getattr(item, "round_redraws", None)
        if redraws is None:
            redraws = item.round_redraws = {}
        count = redraws.get(index, 0)
        question_limit = getattr(self, "max_question_redraws", 0)
        scope = "round" if count >= limit else (
            "question" if question_limit and sum(redraws.values()) >= question_limit else None)
        if scope:
            if not any(
                event.get("action") == "redraw_limit_reached" and event.get("round") == index
                for event in item.event_trace
            ):
                item.event_trace.append({
                    "round": index, "type": "controller", "action": "redraw_limit_reached",
                    "scope": scope, "reason": reason, "redraws": count,
                })
            return False
        redraws[index] = count + 1
        logger.warning(
            "Redrawing round %d of %s (redraw %d): %s",
            index, item.meta_data.get("idx", "unknown"), count + 1, reason,
        )
        del item.event_trace[item.round_start["trace"]:]
        item.event_trace.append({
            "round": index, "type": "controller", "action": "redraw_round", "redraw": count + 1,
            "reason": reason, **details,
            "discarded_chars": len(discarded), "discarded_tail": discarded[-500:],
        })
        return True

    ABANDONED_OUTPUT = "<answer></answer>"

    def _abandon_question(self, item, reason, discarded):
        """End the question with an empty answer, scored as wrong (and not a
        GENERATION_ERROR, which the pool would run again), in place of a round
        that ran away with no redraw left."""
        index = len(item.model_response)
        logger.warning("Abandoning %s at round %d: %s", item.meta_data.get("idx", "unknown"), index, reason)
        del item.event_trace[item.round_start["trace"]:]
        item.event_trace.append({
            "round": index, "type": "controller", "action": "abandon_question", "reason": reason,
            "discarded_chars": len(discarded), "discarded_tail": discarded[-500:],
        })
        output = self.ABANDONED_OUTPUT
        return output, [{"role": "assistant", "type": "text", "content": output}], []

    def _restart_due(self, item, max_new_tokens):
        limit = getattr(self, "restart_after_capped_rounds", 0)
        if not limit or item.capped_round_streak < limit or not hasattr(item, "initial_state"):
            return False
        if getattr(item, "question_restarts", 0) < getattr(self, "max_question_restarts", 2):
            return True
        if item.capped_round_streak == limit:
            item.event_trace.append({
                "round": item.current_round, "type": "controller", "action": "restart_limit_reached",
                "reason": f"{limit} consecutive rounds hit the {max_new_tokens}-token budget",
                "restarts": getattr(item, "question_restarts", 0),
            })
        return False

    def _restart_question(self, item, max_new_tokens):
        """Discard the question's trajectory and start it over from its first
        round with new random streams (_stream_id). Only the restart records
        of the event trace survive, so route statistics see one trajectory."""
        restarts = getattr(item, "question_restarts", 0) + 1
        logger.warning(
            "Restarting %s (restart %d): %d consecutive rounds hit the %d-token budget",
            item.meta_data.get("idx", "unknown"), restarts, item.capped_round_streak, max_new_tokens,
        )
        kept = [event for event in item.event_trace if event.get("action") == "restart_question"]
        item.event_trace = kept + [{
            "round": 0, "type": "controller", "action": "restart_question", "restart": restarts,
            "reason": f"{item.capped_round_streak} consecutive rounds hit the {max_new_tokens}-token budget",
            "discarded_rounds": len(item.model_response) + 1,
        }]
        item.question_restarts = restarts
        self._reset_question(item)

    def next_route_attempt(self, item):
        if not item.route_retry.advance():
            return False
        item.question_restarts = 0
        item.event_trace = []
        self._reset_question(item)
        return True

    @staticmethod
    def _reset_question(item):
        item.capped_round_streak = 0
        item.round_redraws = {}
        item.conversation = list(item.initial_state["conversation"])
        item.image_history = dict(item.initial_state["image_history"])
        item.model_response, item.tool_cfg, item.tool_response = [], [], []
        item.new_round_input, item.generated_image_keys = [], []
        item.final_answer_prompted_after_response_count = None
        item.final_answer_prompt_reason = None
        item.current_round = 0
        item.status = "pending"

    def _generate_round(self, item, decoding, concurrent=False):
        """Coroutine of one assistant round: (text, segments, images, failure).
        failure is "runaway" when its last text segment was stopped for
        drifting into improbable tokens, "token_budget" when it ran into
        max_new_tokens, and None when it ended itself; a GENERATION_ERROR round
        has none. `concurrent`: _run_concurrently drives it."""
        item_id = item.meta_data.get("idx", "unknown")
        output = None
        generated_segments = None
        generated_images = None
        failure = None
        final_answer_only = (
            item.final_answer_prompted_after_response_count is not None
            and len(item.model_response)
            >= item.final_answer_prompted_after_response_count
        )
        if final_answer_only:
            item.event_trace.append(
                {
                    "round": item.current_round,
                    "type": "controller",
                    "action": "constrain_final_decoding",
                    "forbidden_sequences": ["<tool_call>", "<image_start>"],
                }
            )
        cache = getattr(self, "context_cache", None)
        for attempt in range(2):
            contexts = None
            trace_start = len(item.event_trace)
            try:
                deadline = (
                    attempt_deadline(item, self.generation_timeout_seconds) if concurrent
                    else generation_deadline(self.generation_timeout_seconds)
                )
                with deadline:
                    with torch.autocast(
                        device_type="cuda", enabled=True, dtype=torch.bfloat16
                    ):
                        # A context built from scratch, or the same context extended from the one the question's
                        # last round started from (context cache). A failed attempt drops the latter, so a failed
                        # KV cache cannot contaminate the retry or the following sample.
                        batched_prefill = bool(concurrent and getattr(self, "batched_prefill", False)
                                               and getattr(self, "lazy_cfg_contexts", False)
                                               and self.enable_image_generation)
                        if batched_prefill:
                            # 11-14: the prefills wait for the PipelineDriver, which runs waiting rows' together
                            contexts = yield from self._round_contexts_co(item)
                        else:
                            contexts = self._round_contexts(item)
                        if self._exceeds_context_budget(contexts[0], decoding["max_new_tokens"]):
                            output, generated_segments, generated_images = "", [], []
                            failure = "context_budget"
                            break
                        if cache is not None:
                            cache.put(self, item, contexts)
                        output, generated_segments, generated_images, stop = (
                            yield from self._generate_from_context(
                                *contexts,
                                max_new_tokens=decoding["max_new_tokens"],
                                do_sample=decoding["do_sample"],
                                temperature=decoding["temperature"],
                                item=item,
                                final_answer_only=final_answer_only,
                                top_p=decoding["top_p"],
                                top_k=decoding["top_k"],
                                stream=self._text_stream(item, attempt, decoding["do_sample"]),
                                batched_prefill=batched_prefill,
                            )
                        )
                        if stop == "runaway":
                            failure = "runaway"
                        elif stop == "length":
                            failure = "token_budget"
                        elif stop == "unwanted_route":
                            failure = stop
                break
            except Exception as error:
                if getattr(error, "fatal", False):  # a CaptureBroken from fast_decode or fast_draw: no retry after it
                    if cache is not None:
                        cache.drop(item)
                    raise
                # Images produced before a later failure in the same internal
                # sequence were never committed to image_history.
                for event in item.event_trace[trace_start:]:
                    if (
                        event.get("type") == "generation_result"
                        and event.get("status") == "success"
                    ):
                        event["status"] = "rolled_back"
                logger.exception(
                    "ThinkMorph BAGEL generation attempt %d/2 failed for %s",
                    attempt + 1,
                    item_id,
                )
                # One error can fail several rounds (a decoding step); its traceback would keep their frames alive.
                error.__traceback__ = None
                if cache is not None:
                    cache.drop(item)
                    if _out_of_memory(error):
                        cache.oom()
                if contexts is not None:
                    del contexts
                torch.cuda.empty_cache()
            except BaseException:
                # A round abandoned from outside (the rollout pipeline's RoundAborted, a closed coroutine) keeps
                # no context either.
                if cache is not None:
                    cache.drop(item)
                raise

        if cache is not None:
            cache.park(item)
        if output is None:
            # A response tag makes the batch manager finish and checkpoint
            # this sample as incorrect while allowing the shard to continue.
            output = "<response>GENERATION_ERROR</response>"
            logger.error(
                "Marking %s as GENERATION_ERROR after both attempts failed",
                item_id,
            )
            generated_segments = [
                {"role": "assistant", "type": "text", "content": output}
            ]
            generated_images = []
            failure = None
        return output, generated_segments, generated_images, failure

    def to(self, *args, **kwargs):
        # The loader already dispatched BAGEL over the visible GPU pair.
        return self

    def eval(self):
        self.model.eval()
        return self
