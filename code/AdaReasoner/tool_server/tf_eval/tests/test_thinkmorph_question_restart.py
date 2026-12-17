"""Questions that keep running into the token budget start over.

Runs without a model: a fake inferencer reports whether each text segment ran
into max_new_tokens, the way InterleaveInferencer.gen_text sets
last_text_capped, and draws from the global RNG like sampling does.
"""

import unittest

import torch
from PIL import Image

from tool_server.tf_eval.models.thinkmorph_bagel import ThinkMorphBagel
from tool_server.tf_eval.tool_inferencer.dynamic_batch_manager.dynamic_batch_manager import (
    DynamicBatchItem,
)
from tool_server.visual_search_protocol import CROP_COORDINATE_MODE_RELATIVE


class _IdentityVaeTransform:
    @staticmethod
    def resize_transform(image):
        return image


class _CappedThenAnswerInferencer:
    """The first `capped` calls run into the budget; later ones answer."""

    vae_transform = _IdentityVaeTransform()

    def __init__(self, capped):
        self.capped = capped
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
        context["events"].append(("image", image.size))
        return context

    def gen_text(self, context, **kwargs):
        self.calls.append({"draw": torch.rand(1).item(), "texts": [e[1] for e in context["events"] if e[0] == "text"],
                           **kwargs})
        self.last_text_capped = len(self.calls) <= self.capped
        return "<think> on and on" if self.last_text_capped else "<answer>A</answer>"


def _adapter(capped, restart_after, max_restarts=2):
    adapter = object.__new__(ThinkMorphBagel)
    adapter.enable_image_generation = False
    adapter.tool_prompt_protocol = "four_mode_0917"
    adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_RELATIVE
    adapter.inferencer = _CappedThenAnswerInferencer(capped)
    adapter.generation_timeout_seconds = 0
    adapter.max_internal_image_rounds = 2
    adapter.image_seed_base = 42
    adapter.image_generation_config = {}
    adapter.text_do_sample, adapter.text_temperature, adapter.text_sampling_seed = True, 1.0, 7
    adapter.text_max_new_tokens = 2048
    adapter.restart_after_capped_rounds = restart_after
    adapter.max_question_restarts = max_restarts
    adapter.set_generation_config({"max_new_tokens": 4096, "temperature": 0, "do_sample": False})
    return adapter


def _item():
    image = Image.new("RGB", (16, 16), "black")
    return DynamicBatchItem(
        max_rounds=12, current_round=0, meta_data={"idx": "vstar_0"},
        conversation=[
            {"role": "system", "type": "text", "content": "system"},
            {"role": "user", "type": "image", "content": image},
            {"role": "user", "type": "text", "content": "question"},
        ],
        image_history={"img_1": image},
    )


def _run(adapter, item, rounds=12):
    """The rounds of DynamicBatchManager and the inferencer, reduced to what
    the adapter sees: a reply and a nudge after every unfinished round."""
    for _ in range(rounds):
        adapter.generate([item])
        if "<answer>" in item.model_response[-1]:
            return
        item.current_round += 1
        item.tool_cfg.append(None)
        item.tool_response.append(None)
        item.conversation.append({"role": "user", "type": "text", "content": "nudge"})


class QuestionRestartTests(unittest.TestCase):
    def test_budget_override_reaches_decoding(self):
        adapter = _adapter(capped=0, restart_after=3)
        _run(adapter, _item())
        self.assertEqual(adapter.inferencer.calls[0]["max_length"], 2048)

    def test_three_capped_rounds_start_the_question_over(self):
        adapter, item = _adapter(capped=3, restart_after=3), _item()
        _run(adapter, item)
        self.assertEqual(item.model_response, ["<answer>A</answer>"])
        self.assertEqual(item.current_round, 0)
        self.assertEqual(item.status, "pending")
        self.assertEqual([s.get("content") for s in item.conversation][-2:], ["question", "<answer>A</answer>"])
        self.assertEqual(len(item.conversation), 4)
        self.assertEqual((item.tool_cfg, item.tool_response), ([], []))
        self.assertEqual(list(item.image_history), ["img_1"])
        restarts = [e for e in item.event_trace if e.get("action") == "restart_question"]
        self.assertEqual(len(restarts), 1)
        self.assertEqual(restarts[0]["discarded_rounds"], 3)
        # The restarted round 0 saw only the original question and drew a new stream.
        calls = adapter.inferencer.calls
        self.assertEqual(calls[3]["texts"], ["system", "question"])
        self.assertNotEqual(calls[3]["draw"], calls[0]["draw"])

    def test_interrupted_streak_does_not_restart(self):
        adapter, item = _adapter(capped=2, restart_after=3), _item()
        _run(adapter, item)
        self.assertEqual(len(item.model_response), 3)
        self.assertFalse(any(e.get("action") == "restart_question" for e in item.event_trace))

    def test_restarts_stop_at_the_limit(self):
        adapter, item = _adapter(capped=100, restart_after=2, max_restarts=1), _item()
        _run(adapter, item, rounds=6)
        actions = [e.get("action") for e in item.event_trace]
        self.assertEqual(actions.count("restart_question"), 1)
        self.assertEqual(actions.count("restart_limit_reached"), 1)
        # Six calls, the second of which restarted: one discarded round.
        self.assertEqual(len(item.model_response), 5)

    def test_disabled_by_default(self):
        adapter, item = _adapter(capped=5, restart_after=0), _item()
        _run(adapter, item)
        self.assertEqual(len(item.model_response), 6)
        self.assertFalse(any(e.get("type") == "controller" and "restart" in e.get("action", "") for e in item.event_trace))

    def test_unrestarted_question_keeps_its_streams(self):
        first, second = _adapter(capped=0, restart_after=3), _adapter(capped=0, restart_after=0)
        _run(first, _item())
        _run(second, _item())
        self.assertEqual(first.inferencer.calls[0]["draw"], second.inferencer.calls[0]["draw"])


if __name__ == "__main__":
    unittest.main()
