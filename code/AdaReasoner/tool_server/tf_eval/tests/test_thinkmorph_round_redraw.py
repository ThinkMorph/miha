"""A round that ran into the token budget, or that the tool inferencer would
answer with an error result or the continuation nudge, is drawn again.

Runs without a model: a fake inferencer replies from a script, reports whether
each reply ran into max_new_tokens the way InterleaveInferencer.gen_text sets
last_text_capped, and draws from the global RNG like sampling does.
"""

import unittest

import torch
from PIL import Image

from tool_server.tf_eval.models.thinkmorph_bagel import ThinkMorphBagel
from tool_server.tf_eval.tool_inferencer.base_inferencer import BaseToolInferencer
from tool_server.tf_eval.tool_inferencer.dynamic_batch_manager.dynamic_batch_manager import (
    DynamicBatchItem,
    DynamicBatchManager,
)
from tool_server.visual_search_protocol import CROP_COORDINATE_MODE_RELATIVE

CAPPED = "<think> on and on"
ANSWER = "<answer>A</answer>"
BROKEN_CALL = '<tool_call>{"name": "Crop", "arguments": {</tool_call>'
NO_ACTION = "<think>the bird is small</think>"
RUNAWAY = "<think> drifting 乱码 ⠇ategor"
RUNAWAY_IMAGE = "<think> drifting 乱码 <image_start>"


class _IdentityVaeTransform:
    @staticmethod
    def resize_transform(image):
        return image


class _ScriptedInferencer:
    """Replies with the next scripted text; CAPPED replies ran into the budget."""

    vae_transform = _IdentityVaeTransform()

    def __init__(self, replies):
        self.replies = list(replies)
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
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        self.last_text_capped = reply == CAPPED
        self.last_text_runaway = reply.startswith("<think> drifting")
        return reply


def _adapter(replies, redraws, question_redraws=0, runaway_stop=None, abandon=False):
    adapter = object.__new__(ThinkMorphBagel)
    adapter.enable_image_generation = False
    adapter.tool_prompt_protocol = "four_mode_0917"
    adapter.crop_coordinate_mode = CROP_COORDINATE_MODE_RELATIVE
    adapter.inferencer = _ScriptedInferencer(replies)
    adapter.generation_timeout_seconds = 0
    adapter.max_internal_image_rounds = 2
    adapter.image_seed_base = 42
    adapter.image_generation_config = {}
    adapter.text_do_sample, adapter.text_temperature, adapter.text_sampling_seed = True, 1.0, 7
    adapter.text_max_new_tokens = 2048
    adapter.restart_after_capped_rounds = 0
    adapter.max_question_restarts = 2
    adapter.max_round_redraws = redraws
    adapter.max_question_redraws = question_redraws
    adapter.runaway_stop = runaway_stop
    adapter.abandon_runaway = abandon
    adapter.set_generation_config({"max_new_tokens": 4096, "temperature": 0, "do_sample": False})
    return adapter


def _item():
    image = Image.new("RGB", (16, 16), "black")
    return DynamicBatchItem(
        max_rounds=12, current_round=0, meta_data={"idx": "vstar_0", "text": "question"},
        conversation=[
            {"role": "system", "type": "text", "content": "system"},
            {"role": "user", "type": "image", "content": image},
            {"role": "user", "type": "text", "content": "question"},
        ],
        image_history={"img_1": image},
    )


def _inferencer(adapter, item):
    inferencer = object.__new__(BaseToolInferencer)
    inferencer.tp_model = adapter
    inferencer.model_mode = "general"
    inferencer.min_image_size, inferencer.max_image_size, inferencer.max_ratio = 30, 9000, 150
    inferencer.append_conversation_fn = adapter.append_conversation_fn
    inferencer.available_models = ["Crop"]
    manager = DynamicBatchManager(batch_size=1, max_rounds=12)
    manager.dynamic_batch = [item]
    inferencer.manager = manager
    return inferencer


def _run(adapter, item, rounds=8, tool_response=None):
    """The batch loop of BaseToolInferencer with tool execution replaced by
    `tool_response` for every parsed call (None leaves calls unparsed)."""
    inferencer = _inferencer(adapter, item)
    for _ in range(rounds):
        adapter.generate([item])
        inferencer.manager.update_item_status()
        if item.status == "finished":
            return inferencer
        inferencer.batch_parse_tool_config()
        item.tool_response.append(dict(tool_response) if item.tool_cfg[-1] and tool_response else None)
        inferencer.batch_tool_response_to_next_round_input()
    return inferencer


def _actions(item):
    return [e.get("action") for e in item.event_trace if e.get("type") == "controller"]


class RoundRedrawTests(unittest.TestCase):
    def test_capped_round_is_drawn_again_in_place(self):
        adapter, item = _adapter([CAPPED, CAPPED, ANSWER], redraws=3), _item()
        _run(adapter, item)
        self.assertEqual(item.model_response, [ANSWER])
        self.assertEqual(item.status, "finished")
        redraws = [e for e in item.event_trace if e.get("action") == "redraw_round"]
        self.assertEqual([(e["round"], e["redraw"], e["reason"]) for e in redraws],
                         [(0, 1, "token_budget"), (0, 2, "token_budget")])
        self.assertEqual(redraws[0]["max_new_tokens"], 2048)
        calls = adapter.inferencer.calls
        # Every draw saw only the question, and each drew a new stream.
        self.assertTrue(all(c["texts"] == ["system", "question"] for c in calls))
        self.assertEqual(len({c["draw"] for c in calls}), 3)

    def test_capped_round_keeps_its_output_once_the_redraws_are_spent(self):
        adapter, item = _adapter([CAPPED, CAPPED, CAPPED, ANSWER], redraws=2), _item()
        _run(adapter, item)
        self.assertEqual(item.model_response[0], CAPPED)
        self.assertEqual(_actions(item)[:3], ["redraw_round", "redraw_round", "redraw_limit_reached"])

    def test_unparsed_tool_call_is_drawn_again_without_an_error_result(self):
        adapter, item = _adapter([BROKEN_CALL, ANSWER], redraws=3), _item()
        _run(adapter, item)
        self.assertEqual(item.model_response, [ANSWER])
        self.assertEqual((item.tool_cfg, item.tool_response, item.new_round_input), ([], [], []))
        self.assertEqual([s["content"] for s in item.conversation if s["type"] == "text"],
                         ["system", "question", ANSWER])
        redraw = next(e for e in item.event_trace if e.get("action") == "redraw_round")
        self.assertEqual(redraw["reason"], "tool_call_not_executed")
        self.assertEqual(redraw["discarded_tail"], BROKEN_CALL)
        # The discarded attempt left no tool record behind for route statistics.
        self.assertFalse(any(e.get("type") == "tool_attempt" for e in item.event_trace))

    def test_round_without_an_action_is_drawn_again_without_the_nudge(self):
        adapter, item = _adapter([NO_ACTION, ANSWER], redraws=3), _item()
        _run(adapter, item)
        self.assertEqual(item.model_response, [ANSWER])
        self.assertEqual(_actions(item), ["redraw_round"])
        self.assertEqual(item.event_trace[0]["reason"], "no_action")

    def test_failed_tool_in_a_later_round_is_drawn_again(self):
        call = '<tool_call>{"name": "Crop", "arguments": {"image": "img_1", "coordinates": [0, 0, 0.5, 0.5]}}</tool_call>'
        adapter, item = _adapter([call, call, ANSWER], redraws=3), _item()
        inferencer = _inferencer(adapter, item)
        adapter.generate([item])
        inferencer.manager.update_item_status()
        inferencer.batch_parse_tool_config()
        item.tool_response.append({"status": "success", "text": "cropped"})
        inferencer.batch_tool_response_to_next_round_input()
        self.assertEqual((item.current_round, len(item.new_round_input)), (1, 1))
        kept = list(item.conversation)
        adapter.generate([item])
        inferencer.manager.update_item_status()
        inferencer.batch_parse_tool_config()
        item.tool_response.append({"text": "worker unreachable", "error_code": 1})
        inferencer.batch_tool_response_to_next_round_input()
        # Round 1 is withdrawn: back to the state after round 0's tool result.
        self.assertEqual(item.status, "processing")
        self.assertEqual(item.current_round, 1)
        self.assertEqual(item.conversation, kept)
        self.assertEqual((len(item.model_response), len(item.tool_cfg), len(item.tool_response)), (1, 1, 1))
        self.assertEqual(len(item.new_round_input), 1)
        self.assertEqual(item.event_trace[-1]["reason"], "tool_failed")
        adapter.generate([item])
        inferencer.manager.update_item_status()
        self.assertEqual(item.model_response, [call, ANSWER])
        self.assertEqual(item.status, "finished")

    def test_redraw_drops_images_the_round_generated(self):
        adapter, item = _adapter([NO_ACTION, ANSWER], redraws=3), _item()
        adapter.generate([item])
        # As if the round had produced a reasoning image.
        item.image_history["img_2"] = Image.new("RGB", (8, 8))
        item.generated_image_keys.append("img_2")
        item.conversation.append({"role": "assistant", "type": "generated_image", "content": item.image_history["img_2"]})
        self.assertTrue(adapter.redraw_round(item, "no_action"))
        self.assertEqual(list(item.image_history), ["img_1"])
        self.assertEqual(item.generated_image_keys, [])
        self.assertEqual(len(item.conversation), 3)

    def test_without_redraws_the_old_messages_are_sent(self):
        adapter, item = _adapter([BROKEN_CALL, NO_ACTION, ANSWER], redraws=0), _item()
        _run(adapter, item)
        self.assertEqual(item.model_response, [BROKEN_CALL, NO_ACTION, ANSWER])
        texts = [s["content"] for s in item.conversation if s["role"] == "user" and s["type"] == "text"]
        self.assertIn('"status":"error"', texts[1])
        self.assertTrue(texts[2].startswith("Your previous segment ended without a complete action"))
        self.assertNotIn("redraw_round", _actions(item))
        self.assertFalse(hasattr(item, "round_redraws"))

    def test_redraws_are_spent_per_round(self):
        adapter, item = _adapter([NO_ACTION, NO_ACTION, NO_ACTION, ANSWER], redraws=2), _item()
        _run(adapter, item)
        # Round 0: two redraws, then the nudge; round 1 answers.
        self.assertEqual(_actions(item), ["redraw_round", "redraw_round", "redraw_limit_reached"])
        self.assertEqual(item.model_response, [NO_ACTION, ANSWER])

    def test_rounds_never_redrawn_keep_their_streams(self):
        first, second = _adapter([ANSWER], redraws=3), _adapter([ANSWER], redraws=0)
        _run(first, _item())
        _run(second, _item())
        self.assertEqual(first.inferencer.calls[0]["draw"], second.inferencer.calls[0]["draw"])



class RunawayPolicyTests(unittest.TestCase):
    STOP = (32, 12, 0.01)

    def test_runaway_round_is_drawn_again(self):
        adapter, item = _adapter([RUNAWAY, ANSWER], redraws=3, runaway_stop=self.STOP), _item()
        _run(adapter, item)
        self.assertEqual(item.model_response, [ANSWER])
        self.assertEqual([e.get("reason") for e in item.event_trace], ["runaway"])
        self.assertEqual(adapter.inferencer.calls[0]["runaway"], self.STOP)

    def test_question_limit_caps_redraws_across_rounds(self):
        adapter, item = _adapter([NO_ACTION] * 4 + [ANSWER], redraws=3, question_redraws=2), _item()
        _run(adapter, item)
        self.assertEqual(item.model_response, [NO_ACTION, NO_ACTION, ANSWER])
        limits = [e for e in item.event_trace if e.get("action") == "redraw_limit_reached"]
        self.assertEqual([(e["round"], e["scope"]) for e in limits], [(0, "question"), (1, "question")])
        self.assertEqual(_actions(item).count("redraw_round"), 2)

    def test_runaway_round_without_redraws_left_abandons_the_question(self):
        adapter, item = _adapter([RUNAWAY, RUNAWAY, RUNAWAY, ANSWER], redraws=2, runaway_stop=self.STOP,
                                 abandon=True), _item()
        inferencer = _run(adapter, item)
        self.assertEqual(item.model_response, ["<answer></answer>"])
        self.assertEqual(item.status, "finished")
        self.assertEqual(_actions(item), ["redraw_round", "redraw_round", "abandon_question"])
        self.assertEqual(item.event_trace[-1]["reason"], "runaway")
        self.assertEqual(len(adapter.inferencer.calls), 3)
        # Scored as an empty (wrong) answer, not as a GENERATION_ERROR the pool would rerun.
        self.assertEqual(inferencer.manager.extract_final_answer(item.model_response[-1], task_name="vstar"), "")

    def test_capped_round_without_redraws_left_abandons_the_question(self):
        adapter, item = _adapter([CAPPED, ANSWER], redraws=0, abandon=True), _item()
        _run(adapter, item)
        self.assertEqual(item.model_response, ["<answer></answer>"])
        self.assertEqual(item.event_trace[-1]["reason"], "token_budget")

    def test_without_abandon_a_spent_runaway_round_is_kept(self):
        adapter, item = _adapter([RUNAWAY, RUNAWAY, ANSWER], redraws=1, runaway_stop=self.STOP), _item()
        _run(adapter, item)
        self.assertEqual(item.model_response[0], RUNAWAY)
        self.assertNotIn("abandon_question", _actions(item))

    def test_runaway_segment_never_opens_an_image(self):
        adapter, item = _adapter([RUNAWAY_IMAGE, ANSWER], redraws=0, runaway_stop=self.STOP), _item()
        adapter.enable_image_generation = True
        adapter.generate([item])
        self.assertEqual(item.model_response, [RUNAWAY_IMAGE])
        self.assertEqual(item.generated_image_keys, [])
        self.assertFalse(any(e.get("type") == "generation_attempt" for e in item.event_trace))


if __name__ == "__main__":
    unittest.main()
