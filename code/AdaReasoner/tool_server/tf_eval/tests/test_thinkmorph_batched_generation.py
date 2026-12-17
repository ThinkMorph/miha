"""The questions of one generate() call run together (batched_generation).

Runs without a model: a fake inferencer answers every text and image from the
random draws it makes, the way sampling and BAGEL's VAE draw, both through
gen_text / gen_image (one question at a time) and through text_decoder /
gen_image_batch (several at once). Run together, every question must end
exactly as it ends when the questions run one after another.
"""

import unittest
from unittest import mock

import torch
from PIL import Image

from tool_server.tf_eval.models import thinkmorph_bagel
from tool_server.tf_eval.models.thinkmorph_bagel import (
    RandomStream,
    ThinkMorphBagel,
    deterministic_image_rng,
)
from tool_server.tf_eval.tool_inferencer.dynamic_batch_manager.dynamic_batch_manager import (
    DynamicBatchItem,
)
from tool_server.visual_search_protocol import CROP_COORDINATE_MODE_RELATIVE

SOURCE_SIZE = (16, 16)
GENERATED_SIZE = (32, 24)


class _IdentityVaeTransform:
    @staticmethod
    def resize_transform(image):
        return image


def _question(context):
    return [event[1] for event in context["events"] if event[0] == "text"][1]


class _StochasticInferencer:
    """Replies to question q with the next entry of script[q]:
    "image" asks for an image, "answer" answers, "capped" runs into the token
    budget and "runaway" drifts. Every reply carries a draw from the text
    stream and the draws the generated images were added with, so a draw
    from the wrong stream changes the reply. Adding an image draws like the
    VAE does; a generated image's colour is its initial noise."""

    vae_transform = _IdentityVaeTransform()

    def __init__(self, script, decode_steps=None):
        self.script = {question: list(replies) for question, replies in script.items()}
        self.decode_steps = decode_steps or {}
        self.failing_images = set()
        self.fail_image_batches = False
        self.image_batches = []
        self.max_decoding = 0
        self.decoder_steps = 0
        self.clock = None

    @staticmethod
    def init_gen_context():
        return {"events": []}

    @staticmethod
    def update_context_text(text, context):
        return {"events": context["events"] + [("text", text)]}

    @staticmethod
    def update_context_image(image, context, vae=True, vit=True):
        return {"events": context["events"] + [("image", image.size, round(torch.rand(1).item(), 6))]}

    def reply(self, context, generator=None):
        question = _question(context)
        kind = self.script[question].pop(0)
        draw = round(torch.rand(1, generator=generator).item(), 6)
        seen = [event[2] for event in context["events"] if event[0] == "image" and event[1] == GENERATED_SIZE]
        text = {
            "image": f"<think>{question} {draw}</think><image_start>",
            "answer": f"<image_end><answer>{'ABCD'[int(draw * 4)]}</answer><!--{draw} {seen}-->",
            "capped": f"<think>{question} {draw} on and on",
            "runaway": f"<think>{question} {draw} drifting",
        }[kind]
        return text, {"capped": "length", "runaway": "runaway"}.get(kind, "eos")

    def gen_text(self, context, **kwargs):
        del kwargs
        text, stop = self.reply(context)
        self.last_text_capped = stop == "length"
        self.last_text_runaway = stop == "runaway"
        return text

    def text_decoder(self, slots):
        return _FakeDecoder(self, slots)

    @staticmethod
    def image_noise(image_shape):
        del image_shape
        return torch.randn(3)

    @staticmethod
    def _image(noise):
        return Image.new("RGB", GENERATED_SIZE, tuple(int(abs(value) * 60) % 256 for value in noise.tolist()))

    def gen_image(self, image_shape, context, **kwargs):
        del kwargs
        if _question(context) in self.failing_images:
            raise RuntimeError("CUDA out of memory")
        return self._image(self.image_noise(image_shape))

    def gen_image_batch(self, requests, **kwargs):
        del kwargs
        self.image_batches.append(len(requests))
        if self.fail_image_batches:
            raise RuntimeError("CUDA out of memory")
        return [self._image(request["noise"]) for request in requests]


class _FakeDecoder:
    """TextDecoder with a reply after decode_steps[q] steps (default 1)."""

    def __init__(self, inferencer, slots):
        self.inferencer, self.slots = inferencer, slots
        self.rows = {}

    @property
    def active(self):
        return len(self.rows)

    def add(self, key, gen_context, rng=None, **kwargs):
        del kwargs
        if len(self.rows) >= self.slots:
            raise AssertionError("more texts than slots")
        steps = self.inferencer.decode_steps.get(_question(gen_context), 1)
        self.rows[key] = [gen_context, rng, steps]
        self.inferencer.max_decoding = max(self.inferencer.max_decoding, len(self.rows))

    def remove(self, key):
        del self.rows[key]

    def clear(self):
        self.rows.clear()

    def step(self):
        self.inferencer.decoder_steps += 1
        if self.inferencer.clock is not None:
            self.inferencer.clock[0] += 1.0
        finished = []
        for key, row in list(self.rows.items()):
            row[2] -= 1
            if row[2]:
                continue
            context, rng, _ = self.rows.pop(key)
            generator = rng.generator("cpu") if rng is not None else None
            text, stop = self.inferencer.reply(context, generator)
            if generator is not None:
                rng.store(generator)
            finished.append((key, text, stop))
        return finished


def _adapter(script, batched, redraws=0, abandon=False, decode_steps=None, timeout=0):
    adapter = object.__new__(ThinkMorphBagel)
    adapter.enable_image_generation = True
    adapter.tool_prompt_protocol = "frozen_lake_1001"
    adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_RELATIVE
    adapter.inferencer = _StochasticInferencer(script, decode_steps)
    adapter.generation_timeout_seconds = timeout
    adapter.max_internal_image_rounds = 3
    adapter.image_seed_base = 20260924
    adapter.image_generation_config = {"num_timesteps": 50}
    adapter.text_do_sample, adapter.text_temperature, adapter.text_sampling_seed = True, 1.0, 20260924
    adapter.text_max_new_tokens = 2048
    adapter.restart_after_capped_rounds = 0
    adapter.max_question_restarts = 2
    adapter.max_round_redraws = redraws
    adapter.max_question_redraws = 0
    adapter.runaway_stop = (32, 12, 0.01)
    adapter.abandon_runaway = abandon
    adapter.batched_generation = batched
    adapter.max_batched_images = 0
    adapter.set_generation_config({"max_new_tokens": 4096, "temperature": 0, "do_sample": False})
    return adapter


def _items(questions):
    items = []
    for question in questions:
        image = Image.new("RGB", SOURCE_SIZE, "black")
        items.append(DynamicBatchItem(
            max_rounds=12, current_round=0, meta_data={"idx": question},
            conversation=[
                {"role": "system", "type": "text", "content": "system"},
                {"role": "user", "type": "image", "content": image},
                {"role": "user", "type": "text", "content": question},
            ],
            image_history={"img_1": image},
        ))
    return items


def _outcome(item):
    """Everything a question's checkpoint row keeps, minus timings."""
    trace = [{key: value for key, value in event.items() if key != "duration_seconds"}
             for event in item.event_trace]
    images = {key: image.tobytes() for key, image in item.image_history.items()}
    texts = [segment["content"] for segment in item.conversation if segment["type"] == "text"]
    return item.model_response, trace, images, texts


def _run(script, batched, **options):
    adapter = _adapter(script, batched, **options)
    items = _items(list(script))
    torch.manual_seed(5)  # the global state the source images are added with
    adapter.generate(items)
    return {item.meta_data["idx"]: _outcome(item) for item in items}, adapter.inferencer


class BatchedGenerationTests(unittest.TestCase):
    def assertSameOutcomes(self, script, **options):
        alone, _ = _run(script, batched=False, **options)
        together, inferencer = _run(script, batched=True, **options)
        self.assertEqual(together, alone)
        return together, inferencer

    def test_questions_run_together_end_as_they_end_alone(self):
        script = {
            "vsp_0": ["image", "answer"],
            "vsp_1": ["answer"],
            "vsp_2": ["image", "image", "answer"],
            "vsp_3": ["image", "answer"],
        }
        outcomes, inferencer = self.assertSameOutcomes(script, decode_steps={"vsp_1": 3, "vsp_3": 2})
        self.assertEqual(inferencer.max_decoding, 4)
        self.assertEqual(inferencer.image_batches, [3])  # vsp_2's second image runs alone
        self.assertEqual(len(outcomes["vsp_2"][2]), 3)

    def test_redrawn_and_abandoned_rounds_end_as_they_end_alone(self):
        script = {
            "vsp_0": ["capped", "image", "answer"],
            "vsp_1": ["runaway", "runaway"],
            "vsp_2": ["image", "answer"],
        }
        outcomes, _ = self.assertSameOutcomes(script, redraws=1, abandon=True)
        self.assertEqual(outcomes["vsp_1"][0], [ThinkMorphBagel.ABANDONED_OUTPUT])
        self.assertIn("redraw_round", [event.get("action") for event in outcomes["vsp_0"][1]])

    def test_failed_image_batch_runs_its_images_one_at_a_time(self):
        script = {"vsp_0": ["image", "answer"], "vsp_1": ["image", "answer"], "vsp_2": ["image", "answer"]}
        alone, _ = _run(script, batched=False)
        adapter = _adapter(script, batched=True)
        adapter.inferencer.fail_image_batches = True
        items = _items(list(script))
        torch.manual_seed(5)
        adapter.generate(items)
        self.assertEqual({item.meta_data["idx"]: _outcome(item) for item in items}, alone)

    def test_an_image_that_fails_alone_fails_only_its_round(self):
        script = {"vsp_0": ["image", "answer"], "vsp_1": ["image", "image"], "vsp_2": ["image", "answer"]}
        alone_adapter = _adapter(script, batched=False)
        alone_adapter.inferencer.failing_images = {"vsp_1"}
        alone_items = _items(list(script))
        torch.manual_seed(5)
        alone_adapter.generate(alone_items)
        adapter = _adapter(script, batched=True)
        adapter.inferencer.failing_images = {"vsp_1"}
        adapter.inferencer.fail_image_batches = True
        items = _items(list(script))
        torch.manual_seed(5)
        adapter.generate(items)
        self.assertEqual([_outcome(item) for item in items], [_outcome(item) for item in alone_items])
        self.assertEqual(items[1].model_response, ["<response>GENERATION_ERROR</response>"])
        self.assertIn("<answer>", items[0].model_response[0])

    def test_a_round_past_its_deadline_fails_without_holding_up_the_others(self):
        script = {"vsp_0": ["image", "answer"], "vsp_slow": ["answer", "answer"], "vsp_2": ["answer"]}
        alone, _ = _run({"vsp_0": ["image", "answer"], "vsp_2": ["answer"]}, batched=False)
        adapter = _adapter(script, batched=True, decode_steps={"vsp_slow": 1000}, timeout=50)
        clock = adapter.inferencer.clock = [0.0]
        fake_time = mock.Mock(monotonic=lambda: clock[0], perf_counter=lambda: clock[0])
        items = _items(list(script))
        torch.manual_seed(5)
        with mock.patch.object(thinkmorph_bagel, "time", fake_time):
            adapter.generate(items)
        self.assertEqual(items[1].model_response, ["<response>GENERATION_ERROR</response>"])
        self.assertLess(adapter.inferencer.decoder_steps, 150)
        self.assertEqual(_outcome(items[2])[0], alone["vsp_2"][0])

    def test_a_single_question_runs_as_before(self):
        script = {"vsp_0": ["image", "answer"]}
        alone, _ = _run(script, batched=False)
        together, inferencer = _run(script, batched=True)
        self.assertEqual(together, alone)
        self.assertEqual((inferencer.max_decoding, inferencer.image_batches), (0, []))


class RandomStreamTests(unittest.TestCase):
    def test_segments_draw_what_one_stretch_draws(self):
        with deterministic_image_rng(123):
            expected = torch.rand(6).tolist()
        torch.rand(10)
        stream = RandomStream(123)
        with stream.active():
            first = torch.rand(2).tolist()
        torch.rand(7)  # draws in between belong to the global stream
        generator = stream.generator("cpu")
        second = torch.rand(2, generator=generator).tolist()
        stream.store(generator)
        with stream.active():
            third = torch.rand(2).tolist()
        self.assertEqual(first + second + third, expected)

    def test_global_state_is_left_alone(self):
        torch.manual_seed(9)
        expected = torch.rand(3).tolist()
        torch.manual_seed(9)
        stream = RandomStream(1)
        with stream.active():
            torch.rand(4)
        self.assertEqual(torch.rand(3).tolist(), expected)


if __name__ == "__main__":
    unittest.main()
