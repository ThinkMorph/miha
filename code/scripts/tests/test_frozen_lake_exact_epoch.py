"""Exact physical coverage, epoch repartition, and restart boundaries (stdlib only)."""
import importlib.util
from pathlib import Path
import unittest
import os
import subprocess
import tempfile

CODE = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('four_mode', CODE / 'ThinkMorph/data/four_mode.py')
mix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mix)


class ExactEpochTests(unittest.TestCase):
    def test_every_row_once_in_real_schedule_across_two_epochs(self):
        # The ordinary rank assignment is intentionally imbalanced by one:
        # fixed stride shards would omit/repeat rows even with divisible pools.
        rows = (2700, 2700, 3000, 2700, 388)
        plan = mix.ProportionalModePlan(rows, 4, 2, 2, 20261005)
        self.assertNotEqual(plan.totals(plan.epoch_steps, 2)[0], rows[0] // 4)
        schedules = [mix.FourModeSchedule(20261005, r, 4, 2, 2, rows) for r in range(4)]
        units = [[(f'pool{m}', 0, i) for i in range(n)] for m, n in enumerate(rows)]
        pools = [[mix.cycling_epoch_rows(units[m], lambda u: [u], 20261005, r, 4,
                                        name, m, plan) for m, name in enumerate(mix.MODES)]
                 for r in range(4)]
        seen = [[set() for _ in rows] for _ in range(2)]
        for step in range(2 * plan.epoch_steps):
            epoch = step // plan.epoch_steps
            for round_index in range(2):
                actual = [0] * len(rows)
                for rank, schedule in enumerate(schedules):
                    for slot in range(2):
                        mode = schedule.mode_index()
                        row, cursor = next(pools[rank][mode])
                        self.assertEqual(cursor['cycle'], epoch)
                        self.assertEqual(tuple(cursor['physical_row']), row)
                        self.assertNotIn(row, seen[epoch][mode])
                        seen[epoch][mode].add(row)
                        actual[mode] += 1
                        schedule.accept()
                self.assertEqual(actual, plan.round_counts(step, round_index))
        for epoch in seen:
            self.assertEqual([len(pool) for pool in epoch], list(rows))

    def test_resume_matches_uninterrupted_stream_at_tail_and_next_epoch(self):
        rows = (30, 30, 34, 30, 4)  # 128 rows, 8 full optimizer steps.
        plan = mix.ProportionalModePlan(rows, 4, 2, 2, 73)
        for mode, name in enumerate(mix.MODES):
            units = [(name, 0, i) for i in range(rows[mode])]
            for rank in range(4):
                stream = lambda state=None: mix.cycling_epoch_rows(
                    units, lambda u: [u], 73, rank, 4, name, mode, plan, state)
                reference = stream()
                first_epoch = plan.totals(plan.epoch_steps, rank)[mode]
                self.assertGreater(first_epoch, 0)
                for _ in range(first_epoch):
                    _, state = next(reference)
                resumed = stream(state)
                for _ in range(2 * rows[mode]):
                    self.assertEqual(next(reference), next(resumed))
        units = [('x', 0, i) for i in range(30)]
        _, state = next(mix.cycling_epoch_rows(units, lambda u: [u], 73, 0, 4,
                                              mix.MODES[0], 0, plan))
        with self.assertRaisesRegex(ValueError, 'partition'):
            next(mix.cycling_epoch_rows(units, lambda u: [u], 74, 0, 4,
                                       mix.MODES[0], 0, plan, state))

    def test_partial_optimizer_step_is_rejected_instead_of_duplicated(self):
        plan = mix.ProportionalModePlan((30, 30, 34, 30, 5), 4, 2, 2, 73)
        with self.assertRaisesRegex(ValueError, 'divisible'):
            next(mix.cycling_epoch_rows([('x', 0, i) for i in range(30)],
                                       lambda u: [u], 73, 0, 4, 'answer_only', 0, plan))


class FrozenLakeLaunchTests(unittest.TestCase):
    def launch(self, **overrides):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = root / 'python-stub'
            stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE_ARGS"\nexit 77\n')
            stub.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if k not in (
                'TOTAL_STEPS', 'SAVE_EVERY', 'VALIDATION_STEPS', 'NUM_EPOCHS',
                'TRAIN_ROWS', 'VALIDATION_ROWS', 'FOUR_MODE_SHORT_RAMP', 'MAX_NUM_TOKENS')}
            env.update(ROUTE='fl1005_four_mode_switch', BASE_MODEL_PATH=str(root),
                       OUTPUT_ROOT=str(root / 'run'), PYTHON_BIN=str(stub),
                       CAPTURE_ARGS=str(root / 'args'), FINAL_EVAL_COMMAND='off',
                       NUM_GPUS='4', NPROC_PER_NODE='4', NUM_SHARD='4',
                       TRAJECTORIES_PER_DEVICE_STEP='2', GRADIENT_ACCUMULATION_STEPS='2',
                       FOUR_MODE_TRAIN_ROWS='2698,2698,2864,2698,386',
                       FOUR_MODE_VALIDATION_ROWS='302,302,319,302,47')
            env.update(overrides)
            result = subprocess.run(['bash', str(CODE / 'ThinkMorph/scripts/train_visual_search_0917_sft.sh')],
                                    env=env, text=True, capture_output=True)
            args = (root / 'args').read_text().splitlines() if (root / 'args').exists() else []
            return result, args

    def test_real_entrypoint_selects_new_configs_and_full_epoch_budget(self):
        result, args = self.launch()
        self.assertEqual(result.returncode, 77, result.stderr)
        value = lambda flag: args[args.index(flag) + 1]
        self.assertEqual(value('--dataset_config_file'), 'data/configs/frozen_lake_1005_four_mode_switch_sft.yaml')
        self.assertEqual(value('--validation_dataset_config_file'), 'data/configs/frozen_lake_1005_four_mode_switch_validation.yaml')
        self.assertEqual(value('--save_every'), '709')
        self.assertEqual(value('--total_steps'), '2127')
        self.assertEqual(value('--validation_steps'), '159')
        self.assertEqual(value('--max_num_tokens_per_sample'), '16384')

    def test_actual_single_route_entrypoints_budget_exact_tail_slots(self):
        routes = dict(answer_only=(2698,302,169,38), text_only=(2698,302,169,38),
                      tool_only=(2864,319,179,40), generation_only=(2698,302,169,38),
                      tool_generation_switch=(386,47,25,6))
        for mode, (train, val, steps, validation_steps) in routes.items():
            result, args = self.launch(ROUTE='fl1005_'+mode,
                FROZEN_LAKE_SINGLE_TRAIN_ROWS=str(train),
                FROZEN_LAKE_SINGLE_VALIDATION_ROWS=str(val))
            self.assertEqual(result.returncode, 77, result.stderr)
            value = lambda flag: args[args.index(flag)+1]
            self.assertEqual(value('--dataset_config_file'), 'data/configs/frozen_lake_1005_'+mode+'_sft.yaml')
            self.assertEqual(value('--single_route_exact_epoch'), 'True')
            self.assertEqual(value('--single_route_train_rows'), str(train))
            self.assertEqual(value('--single_route_validation_rows'), str(val))
            self.assertEqual(value('--save_every'), str(steps))
            self.assertEqual(value('--total_steps'), str(steps*3))
            self.assertEqual(value('--validation_steps'), str(validation_steps))

    def test_invalid_tail_and_unverified_geometry_fail_before_launch(self):
        for overrides in (dict(FOUR_MODE_TRAIN_ROWS='2698,2698,2864,2698,387'),
                          dict(TRAJECTORIES_PER_DEVICE_STEP='4'),
                          dict(MAX_NUM_TOKENS='4096')):
            result, args = self.launch(**overrides)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertFalse(args)


if __name__ == '__main__':
    unittest.main()
