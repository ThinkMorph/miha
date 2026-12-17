"""Rounds extend the contexts their question's last round started from (ContextCache, 11-05).

Runs without a model: a fake inferencer keeps BAGEL's context layout (it
updates a context's dict and puts new tensors into its cache's dicts, never
writing into old ones) and answers every text and image from a digest of the
contexts it is given. Through tool results, generated images, redraws,
restarts and failures, every question must end exactly as it ends without the
cache, alone and run together, while adding fewer segments to contexts.
"""

import hashlib
import json
import unittest
from types import SimpleNamespace

import torch
from PIL import Image

from tool_server.tf_eval.models import thinkmorph_bagel
from tool_server.tf_eval.models.thinkmorph_bagel import (
    ContextCache,
    ThinkMorphBagel,
    context_nbytes,
    shallow_context,
)
from tool_server.tf_eval.tool_inferencer.base_inferencer import BaseToolInferencer
from tool_server.tf_eval.tool_inferencer.dynamic_batch_manager.dynamic_batch_manager import (
    DynamicBatchItem,
    DynamicBatchManager,
)
from tool_server.tf_eval.utils.utils import pil_to_base64
from tool_server.visual_search_protocol import CROP_COORDINATE_MODE_RELATIVE

EOS = 151645
SOURCE_SIZE = (40, 32)
GENERATED_SIZE = (32, 24)
CACHE_GIB = 8
SCRIPT = {
    "q0": ["tool", "image", "tool", "answer"],
    "q1": ["image", "answer"],
    "q2": ["tool", "tool", "tool", "answer"],
    "q3": ["image", "answer"],
}


class _Resize:
    max_size = 64

    def __call__(self, image):
        return image


class _Transform:
    stride = 16
    resize_transform = _Resize()


class _NaiveCache:
    def __init__(self, layers=2):
        self.key_cache = {layer: None for layer in range(layers)}
        self.value_cache = {layer: None for layer in range(layers)}

    @property
    def num_layers(self):
        return len(self.key_cache)

    @property
    def seq_lens(self):
        return 0 if self.key_cache[0] is None else self.key_cache[0].shape[0]


def _digest(*contexts):
    """What the model would see of the contexts: positions, texts and every K/V row."""
    digest = hashlib.sha256()
    for context in contexts:
        if context is None:
            digest.update(b"none")
            continue
        digest.update(repr((context["kv_lens"], context["ropes"], context["texts"])).encode())
        cache = context["past_key_values"]
        for tensors in (cache.key_cache, cache.value_cache):
            for layer in sorted(tensors):
                digest.update(b"empty" if tensors[layer] is None else tensors[layer].numpy().tobytes())
    return digest.hexdigest()[:12]


def _view(context):
    return context["texts"][1], _digest(context), len(context["texts"])


class _CaptureBroken(RuntimeError):
    """ThinkMorph's fast_decode.CaptureBroken: after it the process can neither decode nor draw."""

    fatal = True


class _KVInferencer:
    """Replies to question q with the next entry of script[q]: "tool" calls
    Crop, "image" asks for an image, "answer" answers, "capped" runs into the
    token budget and "oom" fails out of memory. Every reply carries a draw
    from the round's stream and the digest of the context it was drawn on; a
    generated image's colour digests its three contexts, shape and noise. A
    context update adds one K/V row per token to every layer as new tensors
    and moves the context's position lists in place."""

    vae_transform = vit_transform = _Transform()
    new_token_ids = {"eos_token_id": EOS}

    def __init__(self, script):
        self.script = {question: list(replies) for question, replies in script.items()}
        self.vae_model = SimpleNamespace(reg=SimpleNamespace(sample=False))
        self.updates = 0
        self.image_batches = []
        self.batch_ooms = 0  # the next gen_image_batch calls to fail out of memory
        self.broken = False  # every image then fails as fast_draw's graphs fail after a broken capture
        self.images_alone = 0  # gen_image calls

    @staticmethod
    def init_gen_context():
        return {"kv_lens": [0], "ropes": [0], "past_key_values": _NaiveCache(), "texts": ()}

    def _extend(self, context, values, sign):
        self.updates += 1
        start = context["kv_lens"][0]
        cache = context["past_key_values"]
        for layer in cache.key_cache:
            rows = torch.tensor([[value * sign, start + index, layer] for index, value in enumerate(values)],
                                dtype=torch.float64)
            old = cache.key_cache[layer]
            cache.key_cache[layer] = rows if old is None else torch.cat([old, rows])
            old = cache.value_cache[layer]
            cache.value_cache[layer] = -rows if old is None else torch.cat([old, -rows])
        context["kv_lens"][0] += len(values)
        context["ropes"][0] += len(values)
        return context

    def update_context_text(self, text, gen_context):
        ids = [ord(char) for char in text] if isinstance(text, str) else list(text)
        gen_context["texts"] += (text if isinstance(text, str) else tuple(text),)
        return self._extend(gen_context, [-1, *ids, -2], 1)

    def update_context_image(self, image, gen_context, vae=True, vit=True):
        values = [*image.size, int(vae), int(vit), *image.convert("RGB").resize((2, 2)).tobytes()]
        return self._extend(gen_context, values, -1)

    def reply(self, view, generator=None):
        question, digest, texts = view
        kind = self.script[question].pop(0)
        if kind == "oom":
            raise RuntimeError("CUDA out of memory (fake)")
        draw = round(torch.rand(1, generator=generator).item(), 6)
        note = f"{question} {draw} {digest}"
        if kind == "tool":
            # A box that moves with the context, so no call repeats an earlier one.
            box = [0, 0, round(0.1 + 0.05 * min(texts, 18), 2), 0.5]
            call = json.dumps({"name": "Crop", "arguments": {"image": "img_1", "coordinates": box}})
            return f"<think>{note}</think><tool_call>{call}</tool_call>", "eos"
        if kind == "image":
            return f"<think>{note}</think><image_start>", "eos"
        if kind == "answer":
            return f"<answer>{'ABCD'[int(draw * 4)]}</answer><!--{note}-->", "eos"
        return f"<think>{note} on and on", "length"

    def gen_text(self, gen_context, **kwargs):
        del kwargs
        text, stop = self.reply(_view(gen_context))
        self.last_text_capped, self.last_text_runaway = stop == "length", False
        return text

    def text_decoder(self, slots, record=False):
        return _FakeDecoder(self, slots, record)

    @staticmethod
    def image_noise(image_shape):
        del image_shape
        return torch.randn(3)

    @staticmethod
    def _image(image_shape, context, cfg_text_context, cfg_img_context, noise):
        key = repr((_digest(context, cfg_text_context, cfg_img_context), tuple(image_shape), noise.tolist()))
        return Image.new("RGB", GENERATED_SIZE, tuple(hashlib.sha256(key.encode()).digest()[:3]))

    def gen_image(self, image_shape, gen_context, cfg_text_precontext=None, cfg_img_precontext=None, **kwargs):
        del kwargs
        self.images_alone += 1
        if self.broken:
            raise _CaptureBroken("a CUDA graph capture could not end (fake)")
        return self._image(image_shape, gen_context, cfg_text_precontext, cfg_img_precontext,
                           self.image_noise(image_shape))

    def gen_image_batch(self, requests, **kwargs):
        del kwargs
        self.image_batches.append(len(requests))
        if self.batch_ooms:
            self.batch_ooms -= 1
            raise RuntimeError("CUDA out of memory (fake batch)")
        if self.broken:
            raise _CaptureBroken("a CUDA graph capture could not end (fake batch)")
        return [self._image(request["image_shape"], request["gen_context"], request["cfg_text_precontext"],
                            request["cfg_img_precontext"], request["noise"]) for request in requests]


class _FakeDecoder:
    """BatchTextDecoder ending every text in one step. It reads a row's
    context when the row joins, as the real decoder copies it then."""

    def __init__(self, inferencer, slots, record):
        self.inferencer, self.slots, self.record = inferencer, slots, record
        self.rows, self.records = {}, {}

    def add(self, key, gen_context, rng=None, **kwargs):
        del kwargs
        if key in self.rows or len(self.rows) >= self.slots:
            raise AssertionError("a row joined twice or past the slots")
        self.rows[key] = (_view(gen_context), rng)

    def remove(self, key):
        del self.rows[key]

    def clear(self):
        self.rows.clear()

    def pop_record(self, key):
        return self.records.pop(key)

    def step(self):
        finished = []
        for key in sorted(self.rows):
            view, rng = self.rows.pop(key)
            generator = rng.generator("cpu") if rng is not None else None
            text, stop = self.inferencer.reply(view, generator)
            if generator is not None:
                rng.store(generator)
            if self.record:
                self.records[key] = {"tokens": [ord(char) for char in text] + ([EOS] if stop == "eos" else [])}
            finished.append((key, text, stop))
        return finished


def _adapter(script, batched, cached, redraws=0, restart_after=0, rl_record=False, batch_ooms=0, lazy=False):
    adapter = object.__new__(ThinkMorphBagel)
    adapter.enable_image_generation = True
    adapter.lazy_cfg_contexts = lazy
    adapter.tool_prompt_protocol = "four_mode_0917"
    adapter.corpus_tool_observations = True
    adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_RELATIVE
    adapter.inferencer = _KVInferencer(script)
    adapter.inferencer.batch_ooms = batch_ooms
    adapter.generation_timeout_seconds = 0
    adapter.max_internal_image_rounds = 3
    adapter.image_seed_base = 20260924
    adapter.image_generation_config = {"num_timesteps": 50}
    adapter.text_do_sample, adapter.text_temperature, adapter.text_sampling_seed = True, 1.0, 20260924
    adapter.text_max_new_tokens = 2048
    adapter.restart_after_capped_rounds = restart_after
    adapter.max_question_restarts = 2
    adapter.max_round_redraws = redraws
    adapter.max_question_redraws = 0
    adapter.runaway_stop = (32, 12, 0.01)
    adapter.abandon_runaway = False
    adapter.batched_generation = batched
    adapter.max_batched_images = 0
    adapter.rl_record = rl_record
    adapter.set_generation_config({"max_new_tokens": 4096, "temperature": 0, "do_sample": False})
    adapter.use_context_cache(ContextCache(CACHE_GIB) if cached else None)
    return adapter


def _items(questions):
    items = []
    for question in questions:
        image = Image.new("RGB", SOURCE_SIZE, "black")
        items.append(DynamicBatchItem(
            max_rounds=12, current_round=0, meta_data={"idx": question, "text": question},
            conversation=[
                {"role": "system", "type": "text", "content": "system"},
                {"role": "user", "type": "image", "content": image},
                {"role": "user", "type": "text", "content": question},
            ],
            image_history={"img_1": image},
        ))
    return items


def _harness(adapter, items):
    harness = object.__new__(BaseToolInferencer)
    harness.tp_model = adapter
    harness.model_mode = "general"
    harness.min_image_size, harness.max_image_size, harness.max_ratio = 30, 9000, 150
    harness.append_conversation_fn = adapter.append_conversation_fn
    harness.available_models = ["Crop"]
    harness.manager = DynamicBatchManager(batch_size=len(items), max_rounds=12)
    harness.manager.dynamic_batch = list(items)
    return harness


def _responder(failures=()):
    """The Crop worker: a success with an edited image, or, once for each
    (question, round) in `failures`, an error result."""
    failing = set(failures)

    def respond(item):
        key = (item.meta_data["idx"], item.current_round)
        if key in failing:
            failing.discard(key)
            return {"text": "worker unreachable", "error_code": 1}
        colour = tuple(hashlib.sha256(repr(key).encode()).digest()[:3])
        return {"status": "success", "text": "cropped",
                "edited_image": pil_to_base64(Image.new("RGB", (40, 40), colour))}

    return respond


def _rounds(adapter, items, respond, rounds=12):
    """The batch loop of BaseToolInferencer with `respond` for the tool worker."""
    harness = _harness(adapter, items)
    manager = harness.manager
    for _ in range(rounds):
        if not manager.dynamic_batch:
            break
        adapter.generate(manager.dynamic_batch)
        manager.update_item_status()
        manager.dynamic_batch = [item for item in manager.dynamic_batch if item.status != "finished"]
        harness.batch_parse_tool_config()
        for item in manager.dynamic_batch:
            item.tool_response.append(respond(item) if item.tool_cfg[-1] else None)
        harness.batch_tool_response_to_next_round_input()
    return harness


def _outcome(item):
    """Everything a question's checkpoint row keeps, minus timings, and the drawn tokens of its texts."""
    trace = [{key: value for key, value in event.items() if key != "duration_seconds"}
             for event in item.event_trace]
    images = {key: image.tobytes() if isinstance(image, Image.Image) else image
              for key, image in item.image_history.items()}
    texts = [(segment["role"], segment["content"], segment.get("rl_record"))
             for segment in item.conversation if segment["type"] == "text"]
    return item.model_response, trace, images, texts


def _run(script, batched, cached, failures=(), **options):
    adapter = _adapter(script, batched, cached, **options)
    items = _items(list(script))
    torch.manual_seed(5)
    _rounds(adapter, items, _responder(failures))
    return {item.meta_data["idx"]: _outcome(item) for item in items}, adapter


def _actions(outcome):
    return [event.get("action") for event in outcome[1]]


class ContextCacheRoundTests(unittest.TestCase):
    def test_rounds_end_as_they_end_without_the_cache(self):
        expected, _ = _run(SCRIPT, batched=False, cached=False)
        for batched in (False, True):
            with self.subTest(batched=batched):
                plain, plain_adapter = _run(SCRIPT, batched, cached=False)
                cached, adapter = _run(SCRIPT, batched, cached=True)
                self.assertEqual(plain, expected)
                self.assertEqual(cached, expected)
                self.assertEqual(adapter.inferencer.script, {question: [] for question in SCRIPT})
                for question, (responses, _, _, texts) in cached.items():
                    self.assertNotIn("GENERATION_ERROR", "".join(responses))
                    # After the question, the user turns are the tool's results (no fallback to the question).
                    observations = [content for role, content, _ in texts[2:] if role != "assistant"]
                    self.assertEqual(len(observations), {"q0": 2, "q2": 3}.get(question, 0))
                    for observation in observations:
                        self.assertIn('"status":"success"', observation)
                self.assertLess(adapter.inferencer.updates, plain_adapter.inferencer.updates)
                stats = adapter.context_cache.pop_stats()
                self.assertEqual((stats["context_hits"], stats["context_rebuilds"]), (5, 4))
                self.assertGreater(stats["context_tokens_reused"], 0)
                self.assertEqual(adapter.inferencer.image_batches, [2] if batched else [])

    def test_drawn_tokens_extend_as_they_rebuild(self):
        plain, _ = _run(SCRIPT, batched=True, cached=False, rl_record=True)
        cached, adapter = _run(SCRIPT, batched=True, cached=True, rl_record=True)
        self.assertEqual(cached, plain)
        self.assertIsNotNone(cached["q0"][3][2][2])
        self.assertEqual(adapter.context_cache.pop_stats()["context_hits"], 5)

    def test_lazy_cfg_contexts_extend_as_they_rebuild(self):
        # lazy_cfg_contexts: an entry keeps the CFG image context's texts, and the rounds that draw images make
        # both CFG contexts from the extended context as from a rebuilt one.
        for batched in (False, True):
            with self.subTest(batched=batched):
                plain, plain_adapter = _run(SCRIPT, batched, cached=False, lazy=True)
                cached, adapter = _run(SCRIPT, batched, cached=True, lazy=True)
                self.assertEqual(cached, plain)
                for responses, _, _, _ in cached.values():
                    self.assertNotIn("GENERATION_ERROR", "".join(responses))
                drawn = [event for _, trace, _, _ in cached.values() for event in trace
                         if event.get("type") == "generation_result" and event.get("status") == "success"]
                self.assertEqual(len(drawn), 3)  # q0's second round, q1's and q3's first
                self.assertLess(adapter.inferencer.updates, plain_adapter.inferencer.updates)
                stats = adapter.context_cache.pop_stats()
                self.assertEqual((stats["context_hits"], stats["context_rebuilds"]), (5, 4))

    def assertCachedLikePlain(self, script, hits_rebuilds, failures=(), **options):
        for batched in (False, True):
            with self.subTest(batched=batched):
                plain, _ = _run(script, batched, cached=False, failures=failures, **options)
                cached, adapter = _run(script, batched, cached=True, failures=failures, **options)
                self.assertEqual(cached, plain)
                stats = adapter.context_cache.pop_stats()
                self.assertEqual((stats["context_hits"], stats["context_rebuilds"]), hits_rebuilds)
        return cached

    def test_a_redrawn_round_rebuilds(self):
        outcomes = self.assertCachedLikePlain(
            {"q0": ["tool", "capped", "answer"], "q1": ["tool", "answer"]}, (2, 3), redraws=1)
        self.assertIn("redraw_round", _actions(outcomes["q0"]))

    def test_a_round_redrawn_after_its_tool_failed_rebuilds(self):
        outcomes = self.assertCachedLikePlain(
            {"q0": ["tool", "tool", "answer"], "q1": ["tool", "answer"]}, (2, 3),
            failures={("q0", 2)}, redraws=1)
        self.assertEqual([event["reason"] for event in outcomes["q0"][1] if event.get("action") == "redraw_round"],
                         ["tool_failed"])

    def test_a_restarted_question_rebuilds(self):
        outcomes = self.assertCachedLikePlain(
            {"q0": ["tool", "capped", "tool", "answer"], "q1": ["tool", "answer"]}, (3, 3), restart_after=1)
        self.assertIn("restart_question", _actions(outcomes["q0"]))

    def test_out_of_memory_drops_the_kept_contexts(self):
        script = {"q0": ["tool", "oom", "tool", "answer"], "q1": ["tool", "tool", "answer"]}
        with self.assertLogs(thinkmorph_bagel.logger, "WARNING"):
            plain, _ = _run(script, batched=False, cached=False)
        with self.assertLogs(thinkmorph_bagel.logger, "WARNING") as logs:
            cached, adapter = _run(script, batched=False, cached=True)
        self.assertEqual(cached, plain)
        self.assertTrue(any("Out of GPU memory" in line for line in logs.output))
        self.assertEqual(adapter.context_cache.stats["context_cache_oom"], 1)
        self.assertLess(adapter.context_cache.max_bytes, CACHE_GIB * 2**30)
        # Run together, the error fails both rounds before either has parked its entry: nothing to drop.
        with self.assertLogs(thinkmorph_bagel.logger, "WARNING"):
            plain, _ = _run(script, batched=True, cached=False)
        with self.assertLogs(thinkmorph_bagel.logger, "WARNING"):
            cached, adapter = _run(script, batched=True, cached=True)
        self.assertEqual(cached, plain)
        self.assertEqual(adapter.context_cache.max_bytes, CACHE_GIB * 2**30)

    def test_an_image_batch_out_of_memory_frees_the_kept_contexts_and_draws_again(self):
        expected, _ = _run(SCRIPT, batched=True, cached=False)
        with self.assertLogs(thinkmorph_bagel.logger, "WARNING") as logs:
            plain, plain_adapter = _run(SCRIPT, batched=True, cached=False, batch_ooms=1)
        self.assertTrue(any("one at a time" in line for line in logs.output))
        with self.assertLogs(thinkmorph_bagel.logger, "WARNING") as logs:
            cached, adapter = _run(SCRIPT, batched=True, cached=True, batch_ooms=1)
        self.assertTrue(any("drawing them together again" in line for line in logs.output))
        self.assertEqual(plain, expected)
        self.assertEqual(cached, expected)
        # Without the cache nothing frees memory, so the images run one at a time.
        self.assertEqual(plain_adapter.inferencer.image_batches, [2])
        self.assertEqual(adapter.inferencer.image_batches, [2, 2])
        self.assertEqual(adapter.context_cache.stats["context_cache_oom"], 1)
        self.assertEqual(adapter.context_cache.max_bytes, CACHE_GIB * 2**30 // 2)

    def test_a_broken_capture_ends_the_run_instead_of_failing_its_round(self):
        # Nothing is drawn after the error: not the round again, not the other image of a batch that ran out of memory
        # and went one at a time, and not the images one at a time of a batch drawn again after freeing kept contexts.
        adapter = _adapter(SCRIPT, batched=False, cached=True)
        adapter.inferencer.broken = True
        with self.assertRaises(_CaptureBroken):
            _rounds(adapter, _items(list(SCRIPT)), _responder())
        self.assertEqual(adapter.inferencer.images_alone, 1)
        for cached in (False, True):
            with self.subTest(cached=cached):
                adapter = _adapter(SCRIPT, batched=True, cached=cached, batch_ooms=1)
                adapter.inferencer.broken = True
                with self.assertLogs(thinkmorph_bagel.logger, "WARNING"), self.assertRaises(_CaptureBroken):
                    _rounds(adapter, _items(list(SCRIPT)), _responder())
                self.assertEqual(adapter.inferencer.image_batches, [2, 2] if cached else [2])
                self.assertEqual(adapter.inferencer.images_alone, 0 if cached else 1)

    def test_a_round_past_the_context_budget_keeps_nothing(self):
        adapter = _adapter({"q0": ["tool"]}, batched=False, cached=True)
        items = _items(["q0"])
        torch.manual_seed(5)
        _rounds(adapter, items, _responder(), rounds=1)
        cache = adapter.context_cache
        kept = cache.entries[id(items[0])].contexts[0]["kv_lens"][0]
        # Room for the kept context's round (2048 tokens, two delimiters, one 36-token image), not for this one.
        adapter.rl_context_budget = kept + 2048 + 2 + 36
        adapter.generate(items)
        self.assertEqual(items[0].model_response[-1], "")
        self.assertEqual(cache.entries, {})
        self.assertEqual(cache.stats["context_hits"], 1)

    def test_a_round_closed_from_outside_keeps_nothing(self):
        adapter = _adapter({"q0": ["tool"]}, batched=True, cached=True)
        item = _items(["q0"])[0]
        decoding = {"max_new_tokens": 2048, "do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0}
        round_ = adapter._generate_item(item, decoding, concurrent=True)
        self.assertIsInstance(round_.send(None), thinkmorph_bagel.TextRequest)
        self.assertIn(id(item), adapter.context_cache.entries)
        round_.close()
        self.assertEqual(adapter.context_cache.entries, {})


A, B = object(), object()


def _context(nbytes):
    cache = _NaiveCache(layers=1)
    cache.key_cache[0] = torch.zeros(nbytes, dtype=torch.uint8)
    return {"kv_lens": [10], "ropes": [10], "past_key_values": cache, "texts": ()}


def _question():
    return SimpleNamespace(conversation=[{"type": "text", "content": str(index)} for index in range(3)])


class ContextCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = ContextCache(4096 / 2**30)

    def put(self, item, nbytes, owner=A):
        self.cache.put(owner, item, (_context(nbytes), None, None, (16, 16)))

    def test_parked_entries_keep_the_largest_within_the_cap(self):
        items = [_question() for _ in range(5)]
        for item, nbytes in zip(items, (1000, 2000, 2000, 1500, 5000)):
            self.put(item, nbytes)
            self.cache.park(item)
        # The third evicts the first; the fourth and fifth do not fit.
        self.assertEqual(set(self.cache.entries), {id(items[1]), id(items[2])})
        self.assertEqual(self.cache.parked_bytes(), 4000)
        stats = self.cache.pop_stats()
        self.assertEqual((stats["context_cache_evicted"], stats["context_cache_full"]), (1, 2))

    def test_take_extends_only_a_strict_prefix_of_the_same_question(self):
        item = _question()
        self.put(item, 100, owner=B)
        self.assertIsNone(self.cache.take(A, item))
        self.assertEqual(self.cache.entries, {})
        self.put(item, 100)
        item.conversation[0] = dict(item.conversation[0])  # an equal segment, not the same one
        item.conversation.append({"type": "text", "content": "3"})
        self.assertIsNone(self.cache.take(A, item))
        self.put(item, 100)
        self.assertIsNone(self.cache.take(A, item))  # nothing added since
        context = _context(100)
        self.cache.put(A, item, (context, None, None, (16, 16)))
        item.conversation.append({"type": "text", "content": "4"})
        start, (kept, cfg_img_context, image_shape) = self.cache.take(A, item)
        self.assertEqual((start, cfg_img_context, image_shape), (len(item.conversation) - 1, None, (16, 16)))
        self.assertIsNot(kept, context)
        self.assertIs(kept["past_key_values"].key_cache[0], context["past_key_values"].key_cache[0])
        self.assertEqual(dict(self.cache.pop_stats()),
                         {"context_rebuilds": 3, "context_hits": 1, "context_tokens_reused": 10})

    def test_keep_only_drops_the_owners_other_questions(self):
        x, y, z = _question(), _question(), _question()
        self.put(x, 10)
        self.put(y, 10, owner=B)
        self.put(z, 10)
        self.cache.keep_only([x], owner=A)
        self.assertEqual(set(self.cache.entries), {id(x), id(y)})
        self.cache.keep_only([])
        self.assertEqual(self.cache.entries, {})

    def test_out_of_memory_drops_the_parked_entries_and_halves_the_cap(self):
        running, parked = _question(), _question()
        self.put(running, 1000)
        self.assertFalse(self.cache.oom())  # nothing parked, nothing to free
        self.assertEqual((self.cache.max_bytes, self.cache.stats["context_cache_oom"]), (4096, 0))
        self.put(parked, 3000)
        self.cache.park(parked)
        with self.assertLogs(thinkmorph_bagel.logger, "WARNING") as logs:
            self.assertTrue(self.cache.oom())
        self.assertEqual(set(self.cache.entries), {id(running)})
        self.assertEqual((self.cache.max_bytes, self.cache.stats["context_cache_oom"]), (2048, 1))
        self.assertIn("Out of GPU memory", logs.output[0])

    def test_clear_restores_the_cap_out_of_memory_halved(self):
        for halved in (2048, 1024):  # each error halves it again until the next clear()
            item = _question()
            self.put(item, 1000)
            self.cache.park(item)
            with self.assertLogs(thinkmorph_bagel.logger, "WARNING"):
                self.assertTrue(self.cache.oom())
            self.assertEqual(self.cache.max_bytes, halved)
        self.put(_question(), 10)
        self.cache.clear()
        self.assertEqual((self.cache.entries, self.cache.max_bytes, self.cache.configured_bytes), ({}, 4096, 4096))

    def test_needs_a_positive_size(self):
        with self.assertRaises(ValueError):
            ContextCache(0)

    def test_a_lazy_cfg_image_context_keeps_its_texts(self):
        item = _question()
        cfg_img = thinkmorph_bagel.LazyCfgImg(["system"])
        self.cache.put(A, item, (_context(100), None, cfg_img, (16, 16)))
        cfg_img.texts.append("later")
        self.assertEqual(self.cache.entries[id(item)].nbytes, 100)  # the texts hold no K/V
        item.conversation.append({"type": "text", "content": "3"})
        _, (_, kept, _) = self.cache.take(A, item)
        self.assertIsNot(kept, cfg_img)
        self.assertEqual(kept.texts, ["system"])


class SharedContextTests(unittest.TestCase):
    def test_a_shallow_copy_and_its_original_update_apart(self):
        inferencer = _KVInferencer({})
        context = inferencer.update_context_text("system", inferencer.init_gen_context())
        copied = shallow_context(context)
        before = _digest(context)
        inferencer.update_context_text("more", copied)
        self.assertEqual(_digest(context), before)
        after = _digest(copied)
        inferencer.update_context_image(Image.new("RGB", (4, 4)), context)
        self.assertEqual(_digest(copied), after)
        self.assertIsNone(shallow_context(None))

    def test_shared_storages_count_once(self):
        inferencer = _KVInferencer({})
        context = inferencer.update_context_text("system", inferencer.init_gen_context())
        self.assertGreater(context_nbytes([context]), 0)
        self.assertEqual(context_nbytes([context, shallow_context(context), None]), context_nbytes([context]))

    def test_a_sampling_vae_warns(self):
        adapter = _adapter({}, batched=False, cached=False)
        adapter.inferencer.vae_model.reg.sample = True
        with self.assertLogs(thinkmorph_bagel.logger, "WARNING"):
            adapter.use_context_cache(ContextCache(1))


if __name__ == "__main__":
    unittest.main()
