import importlib.util
import itertools
import random
import sys
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "UniRL" / "unirl" / "types" / "route_advantages.py"
_SPEC = importlib.util.spec_from_file_location("route_advantages", _PATH)
ra = importlib.util.module_from_spec(_SPEC)
sys.modules["route_advantages"] = ra
_SPEC.loader.exec_module(ra)

EXAMPLE = [
    (0, "answer", "answer"),
    (1, "text", "text"),
    (1, "tool", "stay"),
    (0, "tool", "stay"),
    (0, "tool", "switch"),
    (1, "image", "stay"),
    (0, "image", "stay"),
    (1, "image", "switch"),
]


def _split(rows, **kw):
    r, f, s = zip(*rows)
    return ra.split_group_advantages(list(r), list(f), list(s), **kw)


class RouteAdvantageTest(unittest.TestCase):
    def test_design_doc_example_without_leave_one_out(self):
        out = _split(EXAMPLE, leave_one_out=False)
        want_l1 = [-0.5, 0.5, -1 / 6, -1 / 6, -1 / 6, 1 / 6, 1 / 6, 1 / 6]
        want_l2 = [0, 0, 1 / 6, 1 / 6, -1 / 3, -1 / 6, -1 / 6, 1 / 3]
        want_a = [0, 0, 0.5, -0.5, 0, 0.5, -0.5, 0]
        for got, want in ((out.level1, want_l1), (out.level2, want_l2), (out.ability, want_a)):
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w)
        for t, (r, _, _) in zip(out.total(), EXAMPLE):
            self.assertAlmostEqual(t, r - 0.5)

    def test_sum_is_leave_one_out_grpo(self):
        rng = random.Random(0)
        for k in (0.0, 1.0, 2.0):
            for _ in range(200):
                n = rng.choice([4, 8, 16])
                rows = [
                    (rng.randint(0, 1), rng.choice(["answer", "text", "tool", "image"]), rng.choice(["stay", "switch"]))
                    for _ in range(n)
                ]
                out = _split(rows, leave_one_out=True, shrink_k=k)
                rewards = [r for r, _, _ in rows]
                for i, t in enumerate(out.total()):
                    others = rewards[:i] + rewards[i + 1:]
                    self.assertAlmostEqual(t, rewards[i] - sum(others) / len(others))

    def test_ability_sums_to_zero_inside_a_subgroup_without_leave_one_out(self):
        out = _split(EXAMPLE, leave_one_out=False)
        keys = [(f, s) for _, f, s in EXAMPLE]
        order = sorted(range(len(keys)), key=lambda i: keys[i])
        for _, idx in itertools.groupby(order, key=lambda i: keys[i]):
            self.assertAlmostEqual(sum(out.ability[i] for i in idx), 0.0)

    def test_lonely_subgroup_has_no_route_term_at_its_level(self):
        rows = [(1, "tool", "stay"), (0, "tool", "stay"), (1, "tool", "switch"), (0, "image", "stay")]
        out = _split(rows, leave_one_out=True, shrink_k=0.0)
        self.assertAlmostEqual(out.level2[2], 0.0)
        self.assertAlmostEqual(out.level1[3], 0.0)
        self.assertAlmostEqual(out.level2[3], 0.0)

    def test_shrinkage_moves_route_terms_toward_zero(self):
        plain = _split(EXAMPLE, leave_one_out=True, shrink_k=0.0)
        shrunk = _split(EXAMPLE, leave_one_out=True, shrink_k=2.0)
        for a, b in zip(plain.level1, shrunk.level1):
            self.assertLessEqual(abs(b), abs(a) + 1e-12)

    def test_failed_trajectory_gets_zero_and_leaves_the_baseline(self):
        rows = [(1, "tool", "stay"), (float("nan"), "tool", "stay"), (0, "image", "stay"), (1, "image", "stay")]
        out = _split(rows, leave_one_out=False)
        self.assertEqual((out.level1[1], out.level2[1], out.ability[1]), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(out.total()[0], 1 - 2 / 3)


class FakeTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)

    def encode(self, text):
        raise AssertionError("token ids are given")


def _marks(*turn_pieces):
    pieces, segments = [], [{"type": "system_text", "text": "s"}]
    for turn in turn_pieces:
        ids = list(range(len(pieces), len(pieces) + len(turn)))
        pieces.extend(turn)
        segments.append({"type": "assistant_text", "text": "".join(turn), "token_ids": ids})
        segments.append({"type": "environment", "text": "result"})
    return ra.turn_marks(segments, FakeTokenizer(pieces))


TOOL_TURN = ["<think>", "plan", "</think", ">\n", "<tool", "_call", ">{", "x", "}", "</tool_call>"]
IMAGE_TURN = ["<th", "ink>", "draw", "</think>", "<image", "_start>"]
ANSWER_TURN = ["<think>", "so", "</think><", "answer", ">A", "</answer>"]
BARE_ANSWER = ["<", "answer", ">", "B", "</answer>"]


class TurnMarkTest(unittest.TestCase):
    def test_decision_ends_on_the_token_that_completes_the_marker(self):
        marks = _marks(TOOL_TURN, IMAGE_TURN, ANSWER_TURN, BARE_ANSWER)
        self.assertEqual([m["action"] for m in marks], ["tool", "image", "answer", "answer"])
        self.assertEqual([m["decision"] for m in marks], [7, 6, 5, 3])
        self.assertEqual([m["tokens"] for m in marks], [11, 7, 7, 6])
        self.assertEqual([m["think"] for m in marks], [True, True, True, False])

    def test_marker_mentioned_inside_think_is_not_the_action(self):
        marks = _marks(["<think>", "no <answer> yet", "</think>", "<tool_call>", "{}"])
        self.assertEqual((marks[0]["action"], marks[0]["decision"]), ("tool", 4))

    def test_turn_without_action_is_all_decision(self):
        marks = _marks(["<think>", "ramble", "ramble"])
        self.assertEqual((marks[0]["action"], marks[0]["decision"], marks[0]["tokens"]), ("none", 4, 4))


class ClassifyTest(unittest.TestCase):
    def test_five_routes(self):
        cases = {
            "answer": [BARE_ANSWER],
            "text": [ANSWER_TURN],
            "tool": [TOOL_TURN, TOOL_TURN, ANSWER_TURN],
            "image": [IMAGE_TURN, ANSWER_TURN],
            "switch": [TOOL_TURN, IMAGE_TURN, ANSWER_TURN],
        }
        for route, turns in cases.items():
            self.assertEqual(ra.classify_turns(_marks(*turns)).route, route)
        label = ra.classify_turns(_marks(IMAGE_TURN, IMAGE_TURN, TOOL_TURN, ANSWER_TURN))
        self.assertEqual((label.first_action, label.subgroup, label.route, label.switch_turn),
                         ("image", "switch", "switch", 2))

    def test_roles_follow_the_design(self):
        turns = _marks(TOOL_TURN, TOOL_TURN, IMAGE_TURN, ANSWER_TURN)
        label = ra.classify_turns(turns)
        roles = ra.token_roles(turns, label)
        want = ([ra.ROLE_FIRST] * 7 + [0] * 4 + [ra.ROLE_SECOND] * 7 + [0] * 4 + [ra.ROLE_SECOND] * 6 + [0]
                + [ra.ROLE_DECISION] * 5 + [0] * 2)
        self.assertEqual(roles, want)
        stay = _marks(IMAGE_TURN, ANSWER_TURN)
        self.assertEqual(ra.token_roles(stay, ra.classify_turns(stay)),
                         [ra.ROLE_FIRST] * 6 + [0] + [ra.ROLE_SECOND] * 5 + [0] * 2)
        text = _marks(ANSWER_TURN)
        self.assertEqual(ra.token_roles(text, ra.classify_turns(text)), [ra.ROLE_FIRST] * 5 + [0] * 2)

    def test_turns_before_the_first_action_belong_to_the_first_decision(self):
        turns = _marks(["<think>", "ramble"], TOOL_TURN, ANSWER_TURN)
        label = ra.classify_turns(turns)
        self.assertEqual((label.first_action, label.first_turn), ("tool", 1))
        self.assertEqual(ra.token_roles(turns, label)[:10], [ra.ROLE_FIRST] * 10)

    def test_token_values(self):
        values = ra.token_advantages([0, 1, 2, 3], level1=0.25, level2=-0.5, ability=1.0, alpha=2.0, beta=1.0,
                                     beta_outside=3.0)
        self.assertEqual(values, [3.0, 1.5, 0.0, 1.0])


class ShareFloorTest(unittest.TestCase):
    def test_bonus_only_below_the_floor(self):
        floor = ra.ShareFloor(floor=0.05, coef=1.0, decay=0.5)
        floor.update("vsp", ["tool"] * 98 + ["image"] * 2)
        self.assertAlmostEqual(floor.bonus("vsp", "image"), (0.05 - 0.02) / 0.05)
        self.assertAlmostEqual(floor.bonus("vsp", "switch"), 1.0)
        self.assertEqual(floor.bonus("vsp", "tool"), 0.0)
        self.assertEqual(floor.bonus("other", "image"), 0.0)
        floor.update("vsp", ["image"] * 100)
        self.assertEqual(floor.bonus("vsp", "image"), 0.0)

    def test_off_by_default_value(self):
        floor = ra.ShareFloor(floor=0.0, coef=1.0, decay=0.8)
        floor.update("vsp", ["tool"] * 10)
        self.assertEqual(floor.bonus("vsp", "switch"), 0.0)
        restored = ra.ShareFloor(floor=0.05, coef=1.0, decay=0.8)
        restored.load(floor.state())
        self.assertAlmostEqual(restored.bonus("vsp", "image"), 1.0)


if __name__ == "__main__":
    unittest.main()
