"""Real loader smoke for exact epochs, context-only image loss, and restart.

Uses small real subsets of the immutable 1001 release, a temporary 32-row view,
and the released BAGEL tokenizer. No model, GPU kernel, API or training runs.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest

WORKSPACE = Path('/path/to/workspace/mllm')
sys.path.insert(0, str(WORKSPACE / 'data_generation/frozen_lake'))
import preflight_expansion as preflight


class ExactLoaderTests(unittest.TestCase):
    def test_real_images_context_loss_full_physical_epoch_and_resume(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        import torch
        from copy import copy
        torch.set_num_threads(1)
        counts = (6, 6, 8, 6, 6)  # two complete 16-row optimizer steps
        old = preflight.CODE / 'data/unified/frozen_lake/frozen_lake_sft_1001'
        with tempfile.TemporaryDirectory(prefix='frozen_lake_exact_loader_') as temporary:
            root = Path(temporary)
            for split in preflight.SPLITS:
                for mode, count in zip(preflight.MODES, counts):
                    source = pq.ParquetFile(old / mode / split / 'part-00000.parquet')
                    if mode == 'tool_generation_switch':
                        rows = source.read().to_pylist()
                        target = [r for r in rows if any(s['type'] == 'generated_image' for s in r['segments'])][:3]
                        context = [r for r in rows if any(s['type'] == 'generated_image_context' for s in r['segments'])][:3]
                        selected = target + context
                        self.assertEqual(len(selected), count)
                    else:
                        selected = source.read_row_group(0).to_pylist()[:count]
                    directory = root / mode / split
                    directory.mkdir(parents=True)
                    pq.write_table(pa.Table.from_pylist(selected, schema=source.schema_arrow),
                                   directory / 'part-00000.parquet', row_group_size=2)
            summary = preflight.build_view(root)
            preflight.setup_environment(root)
            from data.data_utils import add_special_tokens
            from data.four_mode import MIX_STATE_KEY, ProportionalModePlan
            from modeling.qwen2 import Qwen2Tokenizer
            tokenizer, tokens, _ = add_special_tokens(Qwen2Tokenizer.from_pretrained(str(preflight.DEFAULT_MODEL)))
            context_checks = 0
            for split in preflight.SPLITS:
                accumulation = 2 if split == 'train' else 1
                plan = ProportionalModePlan(counts, 4, 2, accumulation, 20261005)
                datasets = [preflight.make_dataset(root, split, counts, tokenizer, tokens, rank=r) for r in range(4)]
                iterators = list(map(iter, datasets))
                statuses = [dict() for _ in range(4)]
                seen = set()
                actual_counts = Counter()
                for step in range(plan.epoch_steps):
                    for round_index in range(accumulation):
                        round_counts = [0] * len(counts)
                        for rank in range(4):
                            for slot in range(2):
                                batch = next(iterators[rank])
                                index = batch['batch_data_indexes'][0]
                                cursor = index['data_indexes']
                                physical = tuple(cursor['physical_row'])
                                self.assertNotIn(physical, seen)
                                seen.add(physical)
                                self.assertEqual(cursor['cycle'], 0)
                                self.assertEqual(len(batch['sample_lens']), 1)
                                self.assertGreater(len(batch['ce_loss_indexes']), 0)
                                mode = index['dataset_name']
                                actual_counts[mode] += 1
                                round_counts[preflight.MODES.index(mode)] += 1
                                statuses[rank][mode] = {0: cursor}
                                statuses[rank][MIX_STATE_KEY] = index['mixture_state']
                                if mode == 'tool_generation_switch':
                                    row = pq.ParquetFile(physical[0]).read_row_group(physical[1]).to_pylist()[physical[2]]
                                    if any(s['type'] == 'generated_image_context' for s in row['segments']):
                                        self.assertFalse(len(batch.get('mse_loss_indexes', [])))
                                        self.assertGreater(len(batch['packed_vae_token_indexes']), 0)
                                        self.assertGreater(len(batch['packed_vit_token_indexes']), 0)
                                        compiler = datasets[rank].grouped_datasets[preflight.MODES.index(mode)]
                                        probe = copy(compiler)
                                        probe.enable_cfg = True
                                        data = probe.parse_row(row)
                                        image_plan = [p for p in data['sequence_plan'] if p['type'] != 'text']
                                        self.assertTrue(all(p['enable_cfg'] == 0 and p['loss'] == 0 for p in image_plan))
                                        context_checks += 1
                        self.assertEqual(round_counts, plan.round_counts(step, round_index))
                self.assertEqual(len(seen), sum(counts))
                self.assertEqual([actual_counts[m] for m in preflight.MODES], list(counts))
                for rank in range(4):
                    uninterrupted = next(iterators[rank])
                    resumed = preflight.make_dataset(root, split, counts, tokenizer, tokens, rank=rank,
                                                     resume=statuses[rank], completed=plan.epoch_steps)
                    replay = next(iter(resumed))
                    self.assertEqual(uninterrupted['batch_data_indexes'], replay['batch_data_indexes'])
                    self.assertEqual(uninterrupted['sample_lens'], replay['sample_lens'])
            self.assertEqual(context_checks, 6)
        evidence = preflight.RUN / 'training_implementation_tests.json'
        report = json.loads(evidence.read_text())
        report['actual_exact_loader_smoke'] = dict(train_rows=32, validation_rows=32,
                                                 ranks=4, missing_rows=0, duplicate_rows=0,
                                                 context_rows_checked=context_checks,
                                                 restart_rank_checks=8)
        evidence.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    unittest.main()
