"""Quota, exhaustion, resume, loss-weight and launch contracts; no model imports."""

import ast
from collections import defaultdict
from fractions import Fraction
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace


CODE_ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("four_mode", CODE_ROOT / "ThinkMorph/data/four_mode.py")
mix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mix)

# Accepted rows per epoch (answer, text, tool, generation, switch) at the 4,096
# token limit of the v1 run; the schedule tests below use them as fixtures.
TRAIN_ROWS = (2097, 2097, 3322, 2568, 379)
VALIDATION_ROWS = (226, 226, 390, 271, 59)
# The launcher's defaults at its default limit, 16,384 (every row fits).
LAUNCHER_TRAIN_ROWS = (2097, 2097, 3908, 2568, 446)
LAUNCHER_VALIDATION_ROWS = (226, 226, 449, 271, 68)
# four_mode_without_switch: the same four route pools, no switch pool.
NO_SWITCH_TRAIN_ROWS = LAUNCHER_TRAIN_ROWS[:4] + (0,)
NO_SWITCH_VALIDATION_ROWS = LAUNCHER_VALIDATION_ROWS[:4] + (0,)


def step_counts(plan, step):
    rounds = [plan.round_counts(step, index) for index in range(plan.accumulation)]
    return [sum(column) for column in zip(*rounds)]


class FourModeTests(unittest.TestCase):
    def check_plan(self, plan, steps):
        """Every round holds every required mode; cumulative quotas and ranks stay balanced."""
        round_size = plan.world_size * plan.trajectories
        total, cumulative = sum(plan.mode_rows), [0] * len(mix.MODES)
        for step in range(steps):
            for index in range(plan.accumulation):
                counts = plan.round_counts(step, index)
                self.assertEqual(sum(counts), round_size)
                self.assertGreaterEqual(min(counts[mode] for mode in mix.REQUIRED_MODES), 1,
                                        (step, index, counts))
            for mode, count in enumerate(step_counts(plan, step)):
                cumulative[mode] += count
                ideal = Fraction(plan.mode_rows[mode] * plan.step_size * (step + 1), total)
                self.assertLess(abs(cumulative[mode] - ideal), 1, (step, mode))
            if step % 97 == 0 or step == steps - 1:
                by_rank = [plan.totals(step + 1, rank) for rank in range(plan.world_size)]
                for mode in range(len(mix.MODES)):
                    spread = [counts[mode] for counts in by_rank]
                    self.assertLessEqual(max(spread) - min(spread), 2, (step, mode, spread))
        return cumulative

    def test_switch_pool_is_sparse_and_the_only_other_image_mode(self):
        self.assertEqual(mix.MODES[-1], "tool_generation_switch")
        self.assertNotIn(mix.MODES.index("tool_generation_switch"), mix.REQUIRED_MODES)
        self.assertEqual(set(mix.IMAGE_TARGET_MODES), {"generation_only", "tool_generation_switch"})
        plan = mix.ProportionalModePlan(TRAIN_ROWS, 4, 2, 2, seed=42)
        switch = mix.MODES.index("tool_generation_switch")
        per_step = [step_counts(plan, step)[switch] for step in range(plan.epoch_steps)]
        # About 0.58 per step: absent from some steps, never more than one or two.
        self.assertIn(0, per_step)
        self.assertLessEqual(max(per_step), 2)
        self.assertIn(sum(per_step), range(379, 381))

    def test_each_epoch_uses_every_pool_once_and_every_round_has_every_mode(self):
        plan = mix.ProportionalModePlan(TRAIN_ROWS, 4, 2, 2, seed=42)
        self.assertEqual(plan.epoch_steps, 654)
        epoch_counts = []
        for step in range(3 * plan.epoch_steps):
            counts = step_counts(plan, step)
            self.assertEqual(sum(counts), 16)
            if step % plan.epoch_steps == 0:
                epoch_counts.append([0] * len(mix.MODES))
            epoch_counts[-1] = [a + b for a, b in zip(epoch_counts[-1], counts)]
        for counts in epoch_counts:
            # 654 x 16 slots exceed the 10,463 rows by 1.
            for count, rows in zip(counts, TRAIN_ROWS):
                self.assertGreaterEqual(count, rows)
                self.assertLessEqual(count, rows + 5)
        self.check_plan(plan, 3 * plan.epoch_steps)

    def test_without_switch_never_draws_the_switch_pool(self):
        switch = mix.MODES.index("tool_generation_switch")
        self.assertEqual(mix.parse_mode_rows("2097,2097,3908,2568,0"), NO_SWITCH_TRAIN_ROWS)
        self.assertEqual(mix.active_modes(NO_SWITCH_TRAIN_ROWS), mix.MODES[:4])
        for bad in ("0,2097,3908,2568,446", "2097,2097,3908,2568", "2097,2097,3908,2568,-1"):
            with self.assertRaisesRegex(ValueError, "trajectory counts"):
                mix.parse_mode_rows(bad)
        plan = mix.ProportionalModePlan(NO_SWITCH_TRAIN_ROWS, 4, 2, 2, seed=42)
        # ceil(10,670 / 16) = 667 steps per epoch.
        self.assertEqual(plan.epoch_steps, 667)
        cumulative = self.check_plan(plan, 3 * plan.epoch_steps)
        self.assertEqual(cumulative[switch], 0)
        for count, rows in zip(cumulative, NO_SWITCH_TRAIN_ROWS):
            self.assertIn(count, range(3 * rows, 3 * rows + 6))
        validation = mix.ProportionalModePlan(NO_SWITCH_VALIDATION_ROWS, 4, 2, 1, seed=42)
        self.assertEqual(validation.epoch_steps, 147)
        self.assertEqual(self.check_plan(validation, validation.epoch_steps)[switch], 0)

    def test_other_geometries_and_validation_plan(self):
        for rows, geometry in ((TRAIN_ROWS, (4, 2, 1)), (TRAIN_ROWS, (8, 2, 2)),
                               (TRAIN_ROWS, (2, 4, 2)), (TRAIN_ROWS, (3, 4, 1)),
                               (VALIDATION_ROWS, (4, 2, 1))):
            with self.subTest(geometry=geometry):
                plan = mix.ProportionalModePlan(rows, *geometry, seed=17)
                cumulative = self.check_plan(plan, 2 * plan.epoch_steps)
                self.assertTrue(all(count >= 2 * r for count, r in zip(cumulative, rows)))
        # One round of four slots cannot give answer/text their share every round.
        for geometry in ((4, 1, 2), (2, 2, 2), (1, 4, 1)):
            with self.assertRaisesRegex(ValueError, "quota"):
                mix.ProportionalModePlan(TRAIN_ROWS, *geometry, seed=17)
        with self.assertRaisesRegex(ValueError, "slot for every mode"):
            mix.ProportionalModePlan(TRAIN_ROWS, 1, 2, 1, seed=17)

    def test_short_ramp_moves_answer_and_text_to_the_epoch_end(self):
        flat = mix.ProportionalModePlan(TRAIN_ROWS, 4, 2, 2, seed=42)
        ramp = mix.ProportionalModePlan(TRAIN_ROWS, 4, 2, 2, seed=42, short_ramp=0.3)
        tenth = ramp.epoch_steps // 10
        for epoch in range(2):
            start = epoch * ramp.epoch_steps
            early = sum(sum(step_counts(ramp, step)[:2]) for step in range(start, start + tenth))
            late = sum(sum(step_counts(ramp, step)[:2])
                       for step in range(start + ramp.epoch_steps - tenth, start + ramp.epoch_steps))
            # Answer+text average about 6.4 trajectories per step without the ramp.
            short = 16 * (TRAIN_ROWS[0] + TRAIN_ROWS[1]) / sum(TRAIN_ROWS)
            self.assertLess(early, 0.8 * tenth * short)
            self.assertGreater(late, 1.2 * tenth * short)
            end = start + ramp.epoch_steps
            for got, want in zip(ramp.totals(end), flat.totals(end)):
                self.assertLessEqual(abs(got - want), 1)
        for step in range(2 * ramp.epoch_steps):
            for index in range(2):
                counts = ramp.round_counts(step, index)
                self.assertGreaterEqual(min(counts[mode] for mode in mix.REQUIRED_MODES), 1)
        for bad in (0.45, 1, -0.1):
            with self.assertRaisesRegex(ValueError, "quota|short_ramp"):
                mix.ProportionalModePlan(TRAIN_ROWS, 4, 2, 2, seed=42, short_ramp=bad)

    def test_rejections_and_pool_cycles_follow_the_plan(self):
        # Tiny pools cycle many times; rejections draw the next row of the same mode.
        plan = mix.ProportionalModePlan(TRAIN_ROWS, 4, 2, 2, seed=42)
        schedules = [mix.FourModeSchedule(42, rank, 4, 2, 2, TRAIN_ROWS) for rank in range(4)]
        pools = [[mix.cycling_rows(
            list(range(5 + 3 * mode)), lambda group: [(group, row) for row in range(1 + group % 3)],
            42, rank, 4, name,
        ) for mode, name in enumerate(mix.MODES)] for rank in range(4)]
        cycles_seen = set()
        for step in range(80):
            for index in range(2):
                counts = [0] * len(mix.MODES)
                for rank, schedule in enumerate(schedules):
                    for slot in range(2):
                        mode = schedule.mode_index()
                        self.assertEqual(mode, plan.mode(step, index, slot, rank))
                        if (step + rank + slot) % 3 == 0:
                            schedule.reject()
                            self.assertEqual(mode, schedule.mode_index())
                        _, cursor = next(pools[rank][mode])
                        cycles_seen.add(cursor["cycle"])
                        counts[mode] += 1
                        schedule.accept()
                self.assertEqual(counts, plan.round_counts(step, index))
        self.assertGreater(max(cycles_seen), 10)
        for rank, schedule in enumerate(schedules):
            self.assertEqual(schedule.samples, plan.totals(80, rank))
            self.assertGreater(sum(schedule.skipped), 0)

    def test_old_schedule_state_cannot_silently_change_assignment(self):
        schedule = mix.FourModeSchedule(42, 0, 4, 2, 2, TRAIN_ROWS)
        for _ in range(4):
            old_state = schedule.accept()
        old_state["geometry"]["version"] = 2
        with self.assertRaisesRegex(ValueError, "configuration"):
            mix.FourModeSchedule(42, 0, 4, 2, 2, TRAIN_ROWS, completed_steps=1, resume=old_state)

    def test_rank_shards_are_disjoint_and_keep_remainders(self):
        groups = list(range(11))
        expected = {(group, row) for group in groups for row in range(1 + group % 4)}
        ownership = []
        for rank in range(4):
            rows = mix.cycling_rows(groups, lambda g: [(g, r) for r in range(1 + g % 4)],
                                    17, rank, 4, "tool_only")
            by_cycle = {}
            for row, cursor in rows:
                if cursor["cycle"] == 3:
                    break
                by_cycle.setdefault(cursor["cycle"], []).append(row)
            for cycle in range(3):
                self.assertEqual(len(by_cycle[cycle]), len(set(by_cycle[cycle])))
                self.assertEqual(set(by_cycle[cycle]), set(by_cycle[0]))
            ownership.append(set(by_cycle[0]))
        self.assertEqual(set.union(*ownership), expected)
        for left, right in itertools.combinations(ownership, 2):
            self.assertFalse(left & right)

    def test_row_level_units_scatter_adjacent_rows_across_ranks_and_time(self):
        # Ten files of four 5-row groups; rows sharing a group stand in for a
        # question's rollouts, which the source views store next to each other.
        info = {f"f{index}": dict(num_rows=20, num_row_groups=4, row_group_rows=[5] * 4)
                for index in range(10)}
        pairs = [(path, group) for path in info for group in range(4)]
        units = mix.single_row_units(pairs, info)
        self.assertEqual(len(units), 200)

        def streams(pool):
            per_rank = []
            for rank in range(4):
                rows = mix.cycling_rows(pool, lambda unit: [unit] if len(unit) == 3 else
                                        [unit + (row,) for row in range(5)], 42, rank, 4, "tool_only")
                per_rank.append([next(rows)[0] for _ in range(50)])
            return per_rank

        def adjacent(per_rank):
            return sum(a[:2] == b[:2] for rows in per_rank for a, b in zip(rows, rows[1:]))

        by_row, by_group = streams(units), streams(pairs)
        # One pass: every row once, 50 per rank, however many rows each group holds.
        self.assertEqual(sorted(unit for rows in by_row for unit in rows), sorted(units))
        self.assertGreater(adjacent(by_group), 150)
        self.assertLess(adjacent(by_row), 20)
        owners = defaultdict(set)
        for rank, rows in enumerate(by_row):
            for unit in rows:
                owners[unit[:2]].add(rank)
        self.assertGreater(sum(len(ranks) > 1 for ranks in owners.values()), 30)
        with self.assertRaisesRegex(ValueError, "row_group_rows"):
            mix.single_row_units([("f0", 0)], {"f0": dict(num_rows=20, num_row_groups=4)})

    def test_four_mode_configs_read_four_mode_directory_by_row(self):
        tree = ast.parse((CODE_ROOT / "ThinkMorph/data/dataset_info.py").read_text())
        [entries] = [node for node in ast.walk(tree) if isinstance(node, ast.DictComp)
                     and "visual_search_0917_{view}_" in ast.unparse(node.key)]
        entries = eval(compile(ast.Expression(entries), "dataset_info", "eval"),
                       dict(os=SimpleNamespace(environ={})))
        dataset_root = CODE_ROOT / "data/unified/visual_search/visual_search_sft_0917"
        for view, modes in (("four_mode_switch", mix.MODES),
                            ("four_mode_without_switch", mix.active_modes(NO_SWITCH_TRAIN_ROWS))):
            for split, config in (("train", "sft"), ("validation", "validation")):
                text = (CODE_ROOT / f"ThinkMorph/data/configs/visual_search_0917_{view}_{config}.yaml").read_text()
                self.assertEqual(text.count("row_level_pool: true"), len(modes))
                self.assertEqual("\ntool_generation_switch:" in text, "tool_generation_switch" in modes)
                for mode in modes:
                    name = f"visual_search_0917_{view}_{mode}_{split}"
                    self.assertIn(f"- {name}\n", text)
                    entry = entries[name]
                    self.assertEqual(entry["data_dir"], f"data/unified/visual_search/visual_search_sft_0917/{view}/{split}/{mode}")
                    info_path = CODE_ROOT / entry["parquet_info_path"]
                    if not (dataset_root / view).exists():
                        continue  # data lives only on the training cluster
                    info = json.loads(info_path.read_text())
                    files = sorted(name for name in os.listdir(CODE_ROOT / entry["data_dir"]))
                    self.assertEqual(sorted(Path(key).name for key in info), files)
                    self.assertTrue(all(sum(value["row_group_rows"]) == value["num_rows"]
                                        for value in info.values()))

    def test_consumed_cursor_wins_over_prefetch_at_every_boundary(self):
        args = (list(range(7)), lambda g: [(g, r) for r in range(3)], 42, 0, 1, "answer_only")
        reference = list(itertools.islice(mix.cycling_rows(*args), 70))
        for consumed in (1, 3, 8, 21, 42):
            iterator = mix.cycling_rows(*args)
            for _ in range(consumed):
                _, saved = next(iterator)
            list(itertools.islice(iterator, 7))  # worker read-ahead is intentionally discarded
            resumed = list(itertools.islice(mix.cycling_rows(*args, resume=saved), 12))
            self.assertEqual(resumed, reference[consumed:consumed + 12])

    def test_schedule_resume_and_incompatible_state(self):
        def schedule(**overrides):
            args = dict(seed=42, rank=2, world_size=4, trajectories=2, accumulation=2,
                        mode_rows=TRAIN_ROWS, signature="objective-v1")
            return mix.FourModeSchedule(**dict(args, **overrides))

        original = schedule()
        for _ in range(12):
            saved = original.accept()
        resumed = schedule(completed_steps=3, resume=saved)
        for _ in range(40):
            self.assertEqual(original.mode_index(), resumed.mode_index())
            self.assertEqual(original.accept(), resumed.accept())
        for changed in (dict(signature="objective-v2"), dict(short_ramp=0.2),
                        dict(mode_rows=(2097, 2097, 3908, 2568, 446))):
            with self.assertRaisesRegex(ValueError, "configuration"):
                schedule(completed_steps=3, resume=saved, **changed)
        with self.assertRaisesRegex(ValueError, "boundary"):
            schedule(completed_steps=2, resume=saved)
        with self.assertRaisesRegex(ValueError, "saved data state"):
            schedule(completed_steps=3)
        # Same total, different per-mode counts than the plan gave this rank.
        samples = list(saved["samples"])
        donor = samples.index(max(samples))
        samples[donor] -= 1
        samples[(donor + 1) % len(mix.MODES)] += 1
        with self.assertRaisesRegex(ValueError, "exposure counters"):
            schedule(completed_steps=3, resume=dict(saved, samples=samples))

    def test_bad_or_changed_pools_fail(self):
        with self.assertRaisesRegex(ValueError, "Empty"):
            next(mix.cycling_rows([0], lambda g: [1], 1, 3, 4, "text_only"))
        with self.assertRaisesRegex(ValueError, "No rows"):
            next(mix.cycling_rows([0], lambda g: [], 1, 0, 1, "text_only"))
        _, state = next(mix.cycling_rows([0, 1], lambda g: [1], 1, 0, 1, "text_only"))
        with self.assertRaisesRegex(ValueError, "partition"):
            next(mix.cycling_rows([0, 1, 2], lambda g: [1], 1, 0, 1, "text_only", state))

    def test_shared_trainer_ce_ignores_modes_and_uses_global_token_counts(self):
        # Execute the actual trainer reduction without importing Torch/BAGEL.
        # Different lengths on ranks, slots and accumulation rounds distinguish
        # global token averaging from per-rank, per-trajectory and mode means.
        source = (CODE_ROOT / "ThinkMorph/train/pretrain_unified_navit.py").read_text()
        tree = ast.parse(source)
        reductions = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                      and isinstance(node.test, ast.Compare)
                      and isinstance(node.test.left, ast.Name)
                      and node.test.left.id == "ce"
                      and any(isinstance(child, ast.Name) and child.id == "current_loss_dict"
                              for child in ast.walk(node))]
        self.assertEqual(len(reductions), 1)
        reduction = compile(ast.Module(body=reductions, type_ignores=[]), "trainer_ce", "exec")

        class Scalar(float):
            def sum(self): return self
            def detach(self): return self
            def double(self): return self
            def __mul__(self, other): return Scalar(float(self) * other)
            def __truediv__(self, other): return Scalar(float(self) / other)

        derivative = 1 / (1 + math.exp(-0.4))
        lengths = ([40, 600, 2000, 120], [24, 3000, 400, 200])
        expected = [derivative * sum(counts[m] / sum(counts) for counts in lengths) / 2
                    for m in range(4)]
        for mixing in (False, True):
            gradient = [0.0] * 4
            for counts in lengths:
                for mode in range(4):
                    # Unevenly split each mode over independent trajectory slots.
                    for count in (1, counts[mode] - 1):
                        env = dict(ce=Scalar(count * derivative), current_loss=0,
                                   current_loss_dict={}, total_ce_tokens=sum(counts),
                                   optimizer_mode_stats=defaultdict(float), mode_index=mode,
                                   training_args=SimpleNamespace(four_mode_mixing=mixing,
                                       ce_loss_reweighting=False, ce_weight=1.0, visual_und=True),
                                   dist=SimpleNamespace(get_world_size=lambda: 4))
                        exec(reduction, env)
                        gradient[mode] += env["current_loss"] / 4 / 2
            for got, want in zip(gradient, expected):
                self.assertAlmostEqual(got, want, places=13)

    def trainer_block(self, name):
        """The trainer's `if training_args.four_mode_mixing:` block that assigns `name`."""
        tree = ast.parse((CODE_ROOT / "ThinkMorph/train/pretrain_unified_navit.py").read_text())
        blocks = [node for node in ast.walk(tree)
                  if isinstance(node, ast.If) and isinstance(node.test, ast.Attribute)
                  and node.test.attr == "four_mode_mixing"
                  and any(isinstance(child, ast.Name) and child.id == name
                          for child in ast.walk(node))]
        self.assertEqual(len(blocks), 1)
        return compile(ast.Module(body=blocks, type_ignores=[]), f"trainer_{name}", "exec")

    def test_trainer_round_checks_accept_absent_sparse_pool(self):
        # Runs the trainer's real per-round check on the real plan (one process
        # holds the whole round, so all_reduce is the identity). Step 0 plans
        # no switch trajectory; the smoke of 2026-09-26 failed there.
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        check = self.trainer_block("mode_counts")
        plan = mix.ProportionalModePlan(TRAIN_ROWS, 4, 2, 2, seed=42)
        switch = mix.MODES.index("tool_generation_switch")

        def run(step, round_index, counts, ce=100):
            batches = [SimpleNamespace(batch_data_indexes=mode, ce_loss_indexes=[0] * ce,
                                       mse_loss_indexes=[0] * (64 if mix.MODES[mode] in mix.IMAGE_TARGET_MODES else 0))
                       for mode, count in enumerate(counts) for _ in range(count)]
            exec(check, dict(torch=torch, MODES=mix.MODES, IMAGE_TARGET_MODES=mix.IMAGE_TARGET_MODES,
                             batch_mode_index=lambda index: index, trajectory_batches=batches,
                             device="cpu", optimizer_step=step, micro_step=round_index,
                             optimizer_mode_stats=torch.zeros((len(mix.MODES), 5), dtype=torch.float64),
                             train_mode_plan=plan, dist=SimpleNamespace(all_reduce=lambda *a, **k: None,
                                                                        ReduceOp=SimpleNamespace(SUM=None)),
                             training_args=SimpleNamespace(four_mode_mixing=True, gradient_accumulation_steps=2)))

        absent = 0
        for step in range(40):
            for round_index in range(2):
                counts = plan.round_counts(step, round_index)
                absent += counts[switch] == 0
                run(step, round_index, counts)
        self.assertGreater(absent, 0)
        counts = plan.round_counts(0, 0)
        with self.assertRaises(ValueError):
            run(0, 0, counts, ce=0)
        with self.assertRaises(ValueError):
            run(0, 0, [counts[0] + 1, counts[1] - 1] + list(counts[2:]))

        validation = self.trainer_block("per_mode_ce")
        for missing, fails in ((switch, False), (mix.MODES.index("text_only"), True)):
            stats = torch.ones((len(mix.MODES), 5), dtype=torch.float64)
            stats[missing] = 0
            env = dict(torch=torch, MODES=mix.MODES, REQUIRED_MODES=mix.REQUIRED_MODES,
                       validation_mode_stats=stats, validation_ce_loss=1.0, validation_extra={},
                       dist=SimpleNamespace(all_reduce=lambda *a, **k: None, ReduceOp=SimpleNamespace(SUM=None)),
                       training_args=SimpleNamespace(four_mode_mixing=True))
            if fails:
                with self.assertRaises(ValueError):
                    exec(validation, env)
            else:
                exec(validation, env)
                self.assertNotIn("validation_ce/tool_generation_switch", env["validation_extra"])
                self.assertEqual(env["validation_extra"]["validation_samples/tool_generation_switch"], 0)
                self.assertEqual(env["validation_extra"]["validation_ce_mode_mean"], 1.0)

    def test_mode_diagnostics_do_not_override_validation_loss(self):
        tree = ast.parse((CODE_ROOT / "ThinkMorph/train/pretrain_unified_navit.py").read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.If) and isinstance(node.test, ast.Attribute)
                    and node.test.attr == "four_mode_mixing"):
                writes = [child.id for child in ast.walk(node)
                          if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)]
                self.assertNotIn("validation_ce_loss", writes)


class LaunchTests(unittest.TestCase):
    def launch(self, route, **overrides):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = root / "python-stub"
            stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE_ARGS"\nexit 77\n')
            stub.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if k not in (
                "TOTAL_STEPS", "SAVE_EVERY", "VALIDATION_STEPS", "NUM_EPOCHS", "FOUR_MODE_MIXING",
                "CE_LOSS_REWEIGHTING", "FOUR_MODE_TRAIN_ROWS", "FOUR_MODE_VALIDATION_ROWS",
                "FOUR_MODE_SHORT_RAMP", "TRAIN_ROWS", "VALIDATION_ROWS")}
            env.update(ROUTE=route, BASE_MODEL_PATH=str(root), OUTPUT_ROOT=str(root / "run"),
                       PYTHON_BIN=str(stub), CAPTURE_ARGS=str(root / "args"),
                       FINAL_EVAL_COMMAND="off", NUM_GPUS="4", NPROC_PER_NODE="4",
                       TRAJECTORIES_PER_DEVICE_STEP="2", GRADIENT_ACCUMULATION_STEPS="2")
            env.update(overrides)
            result = subprocess.run(["bash", str(CODE_ROOT / "ThinkMorph/scripts/train_visual_search_0917_sft.sh")],
                                    env=env, text=True, capture_output=True)
            args = (root / "args").read_text().splitlines() if (root / "args").exists() else []
            return result, args

    def test_four_mode_switch_epoch_budget_and_row_counts(self):
        result, args = self.launch("four_mode_switch")
        self.assertEqual(result.returncode, 77, result.stderr)
        value = lambda flag: args[args.index(flag) + 1]
        self.assertEqual(value("--four_mode_mixing"), "True")
        self.assertNotIn("--ce_normalization", args)
        self.assertEqual(value("--ce_loss_reweighting"), "False")
        self.assertEqual(value("--four_mode_train_rows"), ",".join(map(str, LAUNCHER_TRAIN_ROWS)))
        self.assertEqual(value("--four_mode_validation_rows"), ",".join(map(str, LAUNCHER_VALIDATION_ROWS)))
        self.assertEqual(value("--four_mode_short_ramp"), "0")
        for flag in ("--expected_num_tokens", "--max_num_tokens_per_sample", "--max_num_tokens"):
            self.assertEqual(value(flag), "16384")
        # ceil(11,116 / 16) = 695 steps per epoch, 3 epochs; ceil(1,240 / 8) validation steps.
        plan = mix.ProportionalModePlan(LAUNCHER_TRAIN_ROWS, 4, 2, 2, seed=42)
        validation = mix.ProportionalModePlan(LAUNCHER_VALIDATION_ROWS, 4, 2, 1, seed=42)
        self.assertEqual(value("--save_every"), str(plan.epoch_steps))
        self.assertEqual(value("--total_steps"), str(3 * plan.epoch_steps))
        self.assertEqual(value("--validation_steps"), str(validation.epoch_steps))
        result, args = self.launch("four_mode_switch", TOTAL_STEPS="8", SAVE_EVERY="4",
                                   FOUR_MODE_SHORT_RAMP="0.2")
        self.assertEqual(result.returncode, 77, result.stderr)
        self.assertEqual(args[args.index("--total_steps") + 1], "8")
        self.assertEqual(args[args.index("--four_mode_short_ramp") + 1], "0.2")
        result, args = self.launch("four_mode_switch", FOUR_MODE_TRAIN_ROWS="2097,2097,3322")
        self.assertEqual(result.returncode, 2)
        self.assertFalse(args)

    def test_four_mode_without_switch_route(self):
        result, args = self.launch("four_mode_without_switch")
        self.assertEqual(result.returncode, 77, result.stderr)
        value = lambda flag: args[args.index(flag) + 1]
        self.assertEqual(value("--four_mode_mixing"), "True")
        self.assertEqual(value("--four_mode_train_rows"), ",".join(map(str, NO_SWITCH_TRAIN_ROWS)))
        self.assertEqual(value("--four_mode_validation_rows"), ",".join(map(str, NO_SWITCH_VALIDATION_ROWS)))
        self.assertEqual(value("--dataset_config_file"),
                         "data/configs/visual_search_0917_four_mode_without_switch_sft.yaml")
        self.assertEqual(value("--validation_dataset_config_file"),
                         "data/configs/visual_search_0917_four_mode_without_switch_validation.yaml")
        for flag in ("--expected_num_tokens", "--max_num_tokens_per_sample", "--max_num_tokens"):
            self.assertEqual(value(flag), "16384")
        # ceil(10,670 / 16) = 667 steps per epoch, 3 epochs; ceil(1,172 / 8) = 147.
        self.assertEqual(value("--save_every"), "667")
        self.assertEqual(value("--total_steps"), "2001")
        self.assertEqual(value("--validation_steps"), "147")
        # Its configs have no switch group, so a switch count is refused.
        result, args = self.launch("four_mode_without_switch", FOUR_MODE_TRAIN_ROWS="2097,2097,3908,2568,446")
        self.assertEqual(result.returncode, 2)
        self.assertFalse(args)
        result, args = self.launch("four_mode_switch", FOUR_MODE_TRAIN_ROWS="2097,2097,3908,2568,0")
        self.assertEqual(result.returncode, 2)
        self.assertFalse(args)

    def test_existing_route_keeps_its_loss(self):
        result, args = self.launch("direct")
        self.assertEqual(result.returncode, 77, result.stderr)
        self.assertEqual(args[args.index("--four_mode_mixing") + 1], "False")
        self.assertNotIn("--ce_normalization", args)
        self.assertNotIn("--four_mode_train_rows", args)
        self.assertEqual(args[args.index("--ce_loss_reweighting") + 1], "False")



class EqualRouteQuotaTest(unittest.TestCase):
    """2026-11-15 (user): 16 trajectories per route and step; switch counts as tool."""
    JOINT_ROWS = (25092, 21340, 38310, 64834, 6200)

    def test_every_step_has_sixteen_per_route(self):
        plan = mix.ProportionalModePlan(self.JOINT_ROWS, 4, 4, 4, seed=42, equal_routes=True)
        switch = 0
        for step in range(plan.epoch_steps):
            counts = [sum(column) for column in zip(*(plan.round_counts(step, r) for r in range(4)))]
            self.assertEqual(counts[0], 16)
            self.assertEqual(counts[1], 16)
            self.assertEqual(counts[3], 16)
            self.assertEqual(counts[2] + counts[4], 16)
            switch += counts[4]
            for r in range(4):
                round_counts = plan.round_counts(step, r)
                self.assertEqual(sum(round_counts), 16)
                self.assertTrue(all(round_counts[m] >= 1 for m in mix.REQUIRED_MODES))
        ideal = Fraction(16 * plan.epoch_steps * 6200, 38310 + 6200)
        self.assertLess(abs(switch - ideal), 2)
        per_rank = [plan.totals(plan.epoch_steps, rank) for rank in range(4)]
        for mode in range(len(mix.MODES)):
            values = [counts[mode] for counts in per_rank]
            self.assertLessEqual(max(values) - min(values), 2)

    def test_without_switch_tool_takes_the_quarter(self):
        plan = mix.ProportionalModePlan(NO_SWITCH_TRAIN_ROWS, 4, 4, 4, seed=7, equal_routes=True)
        for step in range(20):
            counts = [sum(column) for column in zip(*(plan.round_counts(step, r) for r in range(4)))]
            self.assertEqual(counts, [16, 16, 16, 16, 0])

    def test_default_is_unchanged_and_resume_guards_the_flag(self):
        old = mix.ProportionalModePlan(self.JOINT_ROWS, 4, 4, 4, seed=42)
        self.assertFalse(old.equal_routes)
        self.assertNotEqual(old.round_counts(0, 0)[3], 4)
        proportional = mix.FourModeSchedule(42, 0, 4, 4, 4, self.JOINT_ROWS)
        self.assertNotIn("equal_routes", proportional.geometry)
        equal = mix.FourModeSchedule(42, 0, 4, 4, 4, self.JOINT_ROWS, equal_routes=True)
        for _ in range(64):
            state = equal.accept()
        with self.assertRaisesRegex(ValueError, "differs"):
            mix.FourModeSchedule(42, 0, 4, 4, 4, self.JOINT_ROWS, completed_steps=4, resume=state)
        with self.assertRaises(ValueError):
            mix.ProportionalModePlan(self.JOINT_ROWS, 4, 4, 4, seed=1, short_ramp=0.2, equal_routes=True)


if __name__ == "__main__":
    unittest.main()
