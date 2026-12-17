"""Sampled text decoding in the ThinkMorph backend.

Runs without a model: a fake inferencer draws from the global torch RNG the way
BAGEL's ``torch.multinomial`` does, so the tests check which stream each
question sees.
"""

import unittest

import torch
from PIL import Image

from tool_server.tf_eval.models.thinkmorph_bagel import ThinkMorphBagel, stable_text_seed
from tool_server.tf_eval.tool_inferencer.dynamic_batch_manager.dynamic_batch_manager import (
    DynamicBatchItem,
)
from tool_server.visual_search_protocol import CROP_COORDINATE_MODE_RELATIVE


class _IdentityVaeTransform:
    @staticmethod
    def resize_transform(image):
        return image


class _RandomAnswerInferencer:
    """Answers with a letter drawn from the global RNG, like multinomial sampling."""

    vae_transform = _IdentityVaeTransform()

    def __init__(self):
        self.calls = []

    @staticmethod
    def init_gen_context():
        return {"events": []}

    @staticmethod
    def update_context_text(text, context):
        context["events"].append(("text", text))
        return context

    @staticmethod
    def update_context_image(image, context, vae=True, vit=True):
        context["events"].append(("image", image.size, vae, vit))
        return context

    def gen_text(self, context, **kwargs):
        del context
        self.calls.append(kwargs)
        draw = torch.rand(8).tolist()
        letter = "ABCD"[int(draw[0] * 4)]
        return f"<answer>{letter}</answer><!--{draw}-->"


def _make_adapter(**text_decoding):
    adapter = object.__new__(ThinkMorphBagel)
    adapter.enable_image_generation = False
    adapter.tool_prompt_protocol = "four_mode_0917"
    adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_RELATIVE
    adapter.inferencer = _RandomAnswerInferencer()
    adapter.generation_timeout_seconds = 0
    adapter.max_internal_image_rounds = 2
    adapter.image_seed_base = 42
    adapter.image_generation_config = {}
    for name, value in text_decoding.items():
        setattr(adapter, name, value)
    adapter.set_generation_config(
        {"max_new_tokens": 64, "temperature": 0, "do_sample": False, "num_beams": 1}
    )
    return adapter


def _item(sample_id, current_round=0):
    image = Image.new("RGB", (16, 16), "black")
    return DynamicBatchItem(
        max_rounds=6,
        current_round=current_round,
        meta_data={"idx": sample_id},
        conversation=[
            {"role": "system", "type": "text", "content": "system"},
            {"role": "user", "type": "image", "content": image},
            {"role": "user", "type": "text", "content": f"question {sample_id}"},
        ],
        image_history={"img_1": image},
    )


def _sampled(seed):
    return dict(text_do_sample=True, text_temperature=1.0, text_sampling_seed=seed)


def _responses(adapter, sample_ids, current_round=0):
    items = [_item(sample_id, current_round) for sample_id in sample_ids]
    adapter.generate(items)
    return {item.meta_data["idx"]: item.model_response[-1] for item in items}


class TextDecodingOverrideTests(unittest.TestCase):
    def test_launcher_overrides_task_decoding_without_mutating_it(self):
        task_config = {"max_new_tokens": 64, "temperature": 0, "do_sample": False}
        adapter = _make_adapter(**_sampled(7))
        adapter.set_generation_config(task_config)
        self.assertEqual(adapter.generation_config["do_sample"], True)
        self.assertEqual(adapter.generation_config["temperature"], 1.0)
        self.assertEqual(adapter.generation_config["max_new_tokens"], 64)
        self.assertEqual(task_config["do_sample"], False)

    def test_adapter_without_overrides_keeps_task_decoding(self):
        adapter = _make_adapter()
        self.assertEqual(adapter.generation_config["do_sample"], False)
        self.assertEqual(adapter.generation_config["temperature"], 0)
        adapter.generate([_item("vstar_0")])
        self.assertEqual(adapter.inferencer.calls[-1]["do_sample"], False)

    def test_sampling_is_passed_to_the_inferencer(self):
        adapter = _make_adapter(**_sampled(7))
        adapter.generate([_item("vstar_0")])
        self.assertEqual(adapter.inferencer.calls[-1]["do_sample"], True)
        self.assertEqual(adapter.inferencer.calls[-1]["temperature"], 1.0)
        self.assertEqual(adapter.inferencer.calls[-1]["top_p"], 1.0)
        self.assertEqual(adapter.inferencer.calls[-1]["top_k"], 0)

    def test_top_p_and_top_k_are_passed_to_the_inferencer(self):
        adapter = _make_adapter(**_sampled(7), text_top_p=0.95, text_top_k=50)
        adapter.generate([_item("vstar_0")])
        self.assertEqual((adapter.generation_config["top_p"], adapter.generation_config["top_k"]), (0.95, 50))
        self.assertEqual((adapter.inferencer.calls[-1]["top_p"], adapter.inferencer.calls[-1]["top_k"]), (0.95, 50))


class TextSamplingSeedTests(unittest.TestCase):
    def test_same_seed_is_independent_of_batch_order_and_prior_draws(self):
        first = _responses(_make_adapter(**_sampled(11)), ["vstar_0", "vstar_1", "vstar_2"])
        torch.rand(1000)  # a different global RNG position must not matter
        second = _responses(_make_adapter(**_sampled(11)), ["vstar_2", "vstar_0"])
        self.assertEqual(first["vstar_0"], second["vstar_0"])
        self.assertEqual(first["vstar_2"], second["vstar_2"])

    def test_different_seeds_questions_and_rounds_draw_different_streams(self):
        base = _responses(_make_adapter(**_sampled(11)), ["vstar_0", "vstar_1"])
        other_seed = _responses(_make_adapter(**_sampled(12)), ["vstar_0"])
        later_round = _responses(_make_adapter(**_sampled(11)), ["vstar_0"], current_round=1)
        self.assertNotEqual(base["vstar_0"], base["vstar_1"])
        self.assertNotEqual(base["vstar_0"], other_seed["vstar_0"])
        self.assertNotEqual(base["vstar_0"], later_round["vstar_0"])

    def test_global_rng_state_is_restored(self):
        adapter = _make_adapter(**_sampled(11))
        torch.manual_seed(123)
        expected = torch.rand(4)
        torch.manual_seed(123)
        adapter.generate([_item("vstar_0")])
        self.assertTrue(torch.equal(torch.rand(4), expected))

    def test_seed_derivation_is_stable(self):
        self.assertEqual(
            stable_text_seed("vstar_1", 0, 0, 20260924),
            stable_text_seed("vstar_1", 0, 0, 20260924),
        )
        self.assertNotEqual(
            stable_text_seed("vstar_1", 0, 0, 20260924),
            stable_text_seed("vstar_1", 0, 1, 20260924),
        )


if __name__ == "__main__":
    unittest.main()
