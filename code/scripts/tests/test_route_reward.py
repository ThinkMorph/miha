import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "UniRL"))

try:
    import torch  # noqa: E402

    from unirl.algorithms.base import aggregate_token_losses, grpo_clip_loss  # noqa: E402
    from unirl.algorithms.grpo import GRPO  # noqa: E402
    from unirl.models.thinkmorph_bagel.conditions import ThinkMorphTrajectoryConditions  # noqa: E402
    from unirl.models.thinkmorph_bagel.route_reward import RouteAbilityAdvantages  # noqa: E402
    from unirl.types import route_advantages as ra  # noqa: E402
    from unirl.types.sample import Part  # noqa: E402
    from unirl.types.segments import TextSegment  # noqa: E402
except ImportError as error:
    raise unittest.SkipTest(f"the RL stack is not importable in this environment: {error}")


def _turn(action, decision, tokens, think=True):
    return {"action": action, "think": think, "tokens": tokens, "decision": decision}


ROWS = [
    (0.0, [_turn("answer", 2, 4, think=False)]),
    (1.0, [_turn("answer", 3, 5)]),
    (1.0, [_turn("tool", 3, 6), _turn("answer", 2, 4)]),
    (0.0, [_turn("tool", 3, 6), _turn("answer", 2, 4)]),
    (0.0, [_turn("tool", 3, 6), _turn("image", 2, 3), _turn("answer", 2, 4)]),
    (1.0, [_turn("image", 2, 3), _turn("answer", 2, 4)]),
    (0.0, [_turn("image", 2, 3), _turn("answer", 2, 4)]),
    (1.0, [_turn("image", 2, 3), _turn("tool", 3, 6), _turn("answer", 2, 4)]),
]


def _part(rows=ROWS, groups=1, task="vsp"):
    lengths, trajectories, rewards, ids = [], [], [], []
    for g in range(groups):
        for j, (reward, turns) in enumerate(rows):
            lengths.append(sum(t["tokens"] for t in turns))
            trajectories.append({"task": task, "segments": [{"type": "assistant_text", "text": "x"}],
                                 "turns": [dict(t) for t in turns]})
            rewards.append(reward)
            ids.append(f"r0:prompt:q{g}:sample:0/{j}")
    segment = TextSegment.pack(
        tokens=[torch.arange(n) for n in lengths],
        log_probs=[torch.zeros(n) for n in lengths],
    )
    segment.loss_mask = torch.ones(sum(lengths))
    return Part(
        sample_ids=ids,
        segment=segment,
        conditions=ThinkMorphTrajectoryConditions.for_trajectories(trajectories).to_dict(),
        rewards=torch.tensor(rewards),
    )


def _rows(part):
    cu = part.segment.cu_seqlens.tolist()
    return [part.segment.token_advantages[a:b].tolist() for a, b in zip(cu, cu[1:])]


class AttachTest(unittest.TestCase):
    def test_design_doc_example_per_token(self):
        out = RouteAbilityAdvantages(leave_one_out=False, shrink_k=0.0).attach(_part(), normalize=False, scope="group")
        rows = _rows(out)
        third, sixth = 1 / 3, 1 / 6
        want3 = [third] * 3 + [0.5] * 3 + [2 * third] * 2 + [0.5] * 2
        want5 = [-sixth] * 3 + [0.0] * 3 + [-third] * 2 + [0.0] + [0.0] * 4
        want8 = [sixth] * 2 + [0.0] + [third] * 3 + [0.0] * 3 + [0.0] * 4
        for got, want in ((rows[2], want3), (rows[4], want5), (rows[7], want8), (rows[0], [-0.5] * 2 + [0.0] * 2)):
            self.assertEqual(len(got), len(want))
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w, places=6)
        self.assertEqual(out.conditions["thinkmorph_traj"].trajectories[4]["route5"], "switch")

    def test_three_terms_sum_to_the_classic_advantage(self):
        for normalize in (False, True):
            part = _part(groups=2)
            classic = part.compute_advantages(normalize=normalize, scope="group").advantages.tolist()
            out = RouteAbilityAdvantages(leave_one_out=False, shrink_k=0.0).attach(part, normalize=normalize,
                                                                                   scope="group")
            self.assertEqual(out.advantages.tolist(), classic)
            for trajectory, want in zip(out.conditions["thinkmorph_traj"].trajectories, classic):
                self.assertAlmostEqual(sum(trajectory["adv_split"]), want, places=5)

    def test_leave_one_out_is_classic_times_n_over_n_minus_one(self):
        part = _part()
        classic = part.compute_advantages(normalize=False, scope="group").advantages.tolist()
        out = RouteAbilityAdvantages(leave_one_out=True, shrink_k=1.0).attach(part, normalize=False, scope="group")
        for trajectory, want in zip(out.conditions["thinkmorph_traj"].trajectories, classic):
            self.assertAlmostEqual(sum(trajectory["adv_split"]), want * 8 / 7, places=5)

    def test_weights(self):
        out = RouteAbilityAdvantages(leave_one_out=False, shrink_k=0.0, alpha=0.0, beta=1.0, beta_outside=2.0).attach(
            _part(), normalize=False, scope="group")
        self.assertEqual(_rows(out)[2], [0.5] * 3 + [1.0] * 3 + [0.5] * 2 + [1.0] * 2)

    def test_select_keeps_token_advantages_with_their_rows(self):
        out = RouteAbilityAdvantages(leave_one_out=False, shrink_k=0.0).attach(_part(), normalize=True, scope="group")
        before = _rows(out)
        perm = [7, 0, 3, 5, 1, 6, 2, 4]
        after = _rows(out.select(perm))
        self.assertEqual(after, [before[i] for i in perm])
        sliced = out.slice(2, 5)
        self.assertEqual(_rows(sliced), before[2:5])

    def test_share_floor_bonus_lands_on_the_right_level(self):
        rows = [(1.0, [_turn("tool", 3, 6), _turn("answer", 2, 4)])] * 3 + [
            (0.0, [_turn("tool", 3, 6), _turn("answer", 2, 4)])
        ] * 4 + [(0.0, [_turn("tool", 3, 6), _turn("image", 2, 3), _turn("answer", 2, 4)])]
        plain = RouteAbilityAdvantages(leave_one_out=False, shrink_k=0.0).attach(_part(rows), normalize=False,
                                                                                 scope="group")
        floored = RouteAbilityAdvantages(leave_one_out=False, shrink_k=0.0, share_floor=0.25, floor_coef=1.0).attach(
            _part(rows), normalize=False, scope="group")
        a = plain.conditions["thinkmorph_traj"].trajectories
        b = floored.conditions["thinkmorph_traj"].trajectories
        self.assertAlmostEqual(b[7]["adv_split"][1] - a[7]["adv_split"][1], (0.25 - 0.125) / 0.25, places=6)
        self.assertAlmostEqual(b[7]["adv_split"][0], a[7]["adv_split"][0], places=6)
        self.assertEqual(b[0]["adv_split"], a[0]["adv_split"])

    def test_rms_alignment_is_capped(self):
        part = _part()
        classic = part.compute_advantages(normalize=False, scope="group").advantages
        out = RouteAbilityAdvantages(leave_one_out=False, shrink_k=0.0, ability_rms_align=True,
                                     ability_rms_cap=1.2).attach(part, normalize=False, scope="group")
        ability = torch.tensor([t["adv_split"][2] for t in out.conditions["thinkmorph_traj"].trajectories])
        want = min(1.2, float(classic.pow(2).mean().sqrt() / 0.5 / (4 / 8) ** 0.5))
        self.assertAlmostEqual(float(ability.abs().max()), 0.5 * want, places=5)

    def test_a_few_unmarked_trajectories_fall_back_to_their_whole_advantage(self):
        part = _part(groups=4)
        part.conditions["thinkmorph_traj"].trajectories[10]["turns"] = None
        out = RouteAbilityAdvantages(leave_one_out=False, shrink_k=0.0).attach(part, normalize=False, scope="group")
        trajectory = out.conditions["thinkmorph_traj"].trajectories[10]
        self.assertEqual(trajectory["route5"], "none")
        row = _rows(out)[10]
        self.assertEqual(len(row), 10)
        for value in row:
            self.assertAlmostEqual(value, sum(trajectory["adv_split"]), places=6)
        self.assertAlmostEqual(sum(trajectory["adv_split"]), float(out.advantages[10]), places=6)

    def test_missing_or_wrong_turn_marks_fail_loudly(self):
        part = _part()
        part.conditions["thinkmorph_traj"].trajectories[3]["turns"] = None
        with self.assertRaises(ValueError):
            RouteAbilityAdvantages().attach(part, normalize=True, scope="group")
        part = _part()
        part.conditions["thinkmorph_traj"].trajectories[3]["turns"][0]["tokens"] += 1
        with self.assertRaises(ValueError):
            RouteAbilityAdvantages().attach(part, normalize=True, scope="group")


class Stage:
    def __init__(self, new_logp):
        self.new_logp = new_logp

    def replay(self, conditions, segment, temperature):
        return self.new_logp


class GrpoTokenAdvantageTest(unittest.TestCase):
    def _loss(self, part, new):
        algo = GRPO(stage=Stage(new), clip_range=0.2, clip_range_high=0.28, loss_agg_mode="token-mean", horizon=16,
                    conditions_cls=ThinkMorphTrajectoryConditions)
        result = algo.compute_loss_and_backward(conditions=part.conditions, segment=part.segment,
                                                advantages=part.advantages, training_progress=0.0, loss_scale=1.0)
        return result.loss, new.grad.clone()

    def _by_hand(self, part, new, adv_tok):
        loss_elem, _ = grpo_clip_loss(new_logp=new, old_logp=part.segment.log_probs, advantages=adv_tok,
                                      clip_range=0.2, clip_range_high=0.28, mask=part.segment.loss_mask)
        loss = aggregate_token_losses(loss_elem, lengths=part.segment.lengths, loss_mask=part.segment.loss_mask,
                                      loss_agg_mode="token-mean", horizon=16)
        loss.backward()
        return float(loss.detach()), new.grad.clone()

    def test_grpo_uses_token_advantages_when_present_and_scalars_otherwise(self):
        torch.manual_seed(0)
        base = _part()
        total = int(base.segment.cu_seqlens[-1])
        delta = 0.3 * torch.randn(total)

        classic = base.compute_advantages(normalize=True, scope="group")
        self.assertIsNone(classic.segment.token_advantages)
        lengths = classic.segment.lengths.tolist()
        expanded = torch.cat([classic.advantages[i].expand(n) for i, n in enumerate(lengths)])
        got = self._loss(classic, delta.clone().requires_grad_(True))
        want = self._by_hand(classic, delta.clone().requires_grad_(True), expanded)
        self.assertAlmostEqual(got[0], want[0], places=6)
        self.assertTrue(torch.allclose(got[1], want[1]))

        routed = RouteAbilityAdvantages(leave_one_out=True, shrink_k=1.0).attach(_part(), normalize=True,
                                                                                 scope="group")
        got = self._loss(routed, delta.clone().requires_grad_(True))
        want = self._by_hand(routed, delta.clone().requires_grad_(True), routed.segment.token_advantages)
        self.assertAlmostEqual(got[0], want[0], places=6)
        self.assertTrue(torch.allclose(got[1], want[1]))
        self.assertFalse(torch.allclose(got[1], self._by_hand(classic, delta.clone().requires_grad_(True),
                                                              expanded)[1]))

    def test_all_terms_on_all_tokens_reproduces_classic(self):
        part = _part(groups=2)
        classic = part.compute_advantages(normalize=True, scope="group")
        out = RouteAbilityAdvantages(leave_one_out=False, shrink_k=0.0).attach(_part(groups=2), normalize=True,
                                                                               scope="group")
        cu = out.segment.cu_seqlens.tolist()
        for i, trajectory in enumerate(out.conditions["thinkmorph_traj"].trajectories):
            label = ra.classify_turns(trajectory["turns"])
            roles = ra.token_roles(trajectory["turns"], label)
            l1, l2, ab = trajectory["adv_split"]
            for role, value in zip(roles, out.segment.token_advantages[cu[i]:cu[i + 1]].tolist()):
                rest = {ra.ROLE_OTHER: l1 + l2, ra.ROLE_FIRST: l2, ra.ROLE_SECOND: l1, ra.ROLE_DECISION: l1 + l2}[role]
                self.assertAlmostEqual(value + rest, float(classic.advantages[i]), places=5)


if __name__ == "__main__":
    unittest.main()
