"""Actual single-route epochs and neutral tails; four CPU ranks exercise BAGEL.forward.

The distributed test uses the unchanged BAGEL.forward method with miniature
modules and average-pool latent inputs. It checks loss/gradient/collective
behavior, not full-model FSDP performance or training quality.
"""
import ast
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
from typing import List, Optional, Tuple
import unittest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp

WORKSPACE = Path('/path/to/workspace/mllm')
sys.path.insert(0, str(WORKSPACE / 'data_generation/frozen_lake'))
import preflight_expansion as preflight


def actual_forward():
    tree = ast.parse((preflight.CODE / 'ThinkMorph/modeling/bagel/bagel.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Bagel')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    namespace = dict(torch=torch, F=F, List=List, Optional=Optional, Tuple=Tuple)
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<actual BAGEL.forward>', 'exec'), namespace)
    return namespace['forward']


class TinyLanguage(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(128, 8)
        self.lm_head = nn.Linear(8, 128)
        self.und_projection = nn.Linear(8, 8)
        self.gen_projection = nn.Linear(8, 8)

    def forward(self, packed_sequence, packed_und_token_indexes, packed_gen_token_indexes, **unused):
        assert packed_und_token_indexes.numel() and packed_gen_token_indexes.numel()
        output = packed_sequence.new_zeros(packed_sequence.shape)
        output[packed_und_token_indexes] = self.und_projection(packed_sequence[packed_und_token_indexes])
        output[packed_gen_token_indexes] = self.gen_projection(packed_sequence[packed_gen_token_indexes])
        return output


class TinyVit(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(14 * 14 * 3, 8)

    def forward(self, packed_pixel_values, **unused):
        return self.projection(packed_pixel_values)


class TinyTime(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(1, 8)

    def forward(self, timesteps):
        return self.projection(timesteps.unsqueeze(-1))


class TinyBagel(nn.Module):
    forward = actual_forward()

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(visual_und=True, visual_gen=True)
        self.hidden_size = 8
        self.num_heads = 1
        self.use_moe = True
        self.latent_patch_size = 1
        self.latent_channel = 2
        self.timestep_shift = 1
        self.language_model = TinyLanguage()
        self.vit_model = TinyVit()
        self.connector = nn.Linear(8, 8)
        self.vit_pos_embed = nn.Embedding(8192, 8)
        self.latent_pos_embed = nn.Embedding(8192, 8)
        self.time_embedder = TinyTime()
        self.vae2llm = nn.Linear(2, 8)
        self.llm2vae = nn.Linear(8, 2)


def distributed_worker(rank, root_string, rendezvous, output):
    from torch.nn.parallel import DistributedDataParallel
    torch.set_num_threads(1)
    root = Path(root_string)
    preflight.setup_environment(root)
    from data.data_utils import add_special_tokens
    from data.exact_single_route_dataset import normalize_exact_ce
    from modeling.qwen2 import Qwen2Tokenizer
    tokenizer, tokens, _ = add_special_tokens(Qwen2Tokenizer.from_pretrained(str(preflight.DEFAULT_MODEL)))
    dataset = preflight.make_single_dataset(root, 'train', 'generation_only', tokenizer, tokens, rank=rank)
    iterator = iter(dataset)
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank, world_size=4)
    torch.manual_seed(91)
    model = DistributedDataParallel(TinyBagel(), find_unused_parameters=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    active = inactive = inactive_rounds = 0
    all_finite = True
    all_parameters_connected = True
    for step in range(dataset.epoch_steps):
        optimizer.zero_grad(set_to_none=True)
        for round_index in range(2):
            batches = [next(iterator), next(iterator)]
            local_ce = sum(len(b['ce_loss_indexes']) for b in batches)
            local_mse = sum(len(b.get('mse_loss_indexes', [])) for b in batches)
            denominator = torch.tensor([local_ce, local_mse], dtype=torch.long)
            dist.all_reduce(denominator)
            previous = {name: None if p.grad is None else p.grad.clone() for name, p in model.named_parameters()}
            zero_round = denominator.sum().item() == 0
            for batch in batches:
                entry = batch.pop('batch_data_indexes')[0]
                inactive += int(entry['inactive'])
                active += int(not entry['inactive'])
                if entry['inactive']:
                    assert len(batch['ce_loss_indexes']) == len(batch['mse_loss_indexes']) == 0
                    assert entry['data_indexes']['physical_row'] is None
                batch.pop('ce_loss_weights', None)
                batch['packed_text_ids'] %= 128
                batch['packed_label_ids'] %= 128
                batch['padded_latent'] = F.avg_pool2d(batch.pop('padded_images'), 16)[:, :2]
                losses = model(**batch)
                assert losses['ce'] is not None and losses['mse'] is not None
                ce = normalize_exact_ce(losses['ce'], denominator[0], 4)
                mse = (losses['mse'].mean(dim=-1).sum() * 4 / denominator[1]
                       if denominator[1].item() else losses['mse'].sum() * 0.0)
                loss = (ce + mse) / 2
                assert torch.isfinite(loss), (rank, step, round_index, loss)
                if entry['inactive']:
                    assert ce.item() == mse.item() == 0
                loss.backward()
                all_finite &= all(p.grad is None or torch.isfinite(p.grad).all().item()
                                  for p in model.parameters())
                all_parameters_connected &= all(p.grad is not None for p in model.parameters())
            if zero_round:
                inactive_rounds += 1
                for name, parameter in model.named_parameters():
                    if previous[name] is None:
                        assert parameter.grad is not None and parameter.grad.count_nonzero().item() == 0
                    else:
                        assert torch.equal(previous[name], parameter.grad), ('inactive changed gradient', rank, name)
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in model.parameters())
    totals = torch.tensor([active, inactive, inactive_rounds], dtype=torch.long)
    dist.all_reduce(totals)
    assert totals.tolist() == [18, 14, 4], totals
    assert all_finite and all_parameters_connected
    if rank == 0:
        Path(output).write_text(json.dumps(dict(ranks=4, backend='CPU Gloo + DDP',
            actual_model_forward='unchanged BAGEL.forward, miniature modules, pooled latent surrogate',
            optimizer_steps=2, accumulation_rounds_per_step=2, slots_per_rank_round=2,
            physical_rows=18, inactive_neutral_slots=14, fully_inactive_rounds=1,
            empty_ce_and_mse_graph_connected=True, inactive_loss_zero=True,
            actual_forward_moe_understanding_and_generation_routing_exercised=True,
            fully_inactive_round_leaves_gradients_unchanged=True,
            all_parameter_gradients_connected=True, losses_gradients_parameters_finite=True,
            collective_completed=True), indent=2) + '\n')
    dist.barrier()
    dist.destroy_process_group()


class SingleExactLoaderTests(unittest.TestCase):
    def test_actual_loader_tail_resume_and_distributed_graph(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        torch.set_num_threads(1)
        old = preflight.CODE / 'data/unified/frozen_lake/frozen_lake_sft_1001'
        with tempfile.TemporaryDirectory(prefix='frozen_lake_single_exact_') as temporary:
            root = Path(temporary)
            for split in preflight.SPLITS:
                for mode in preflight.MODES:
                    source = pq.ParquetFile(old / mode / split / 'part-00000.parquet')
                    rows = source.read().to_pylist()
                    if mode == 'tool_generation_switch':
                        contexts = [r for r in rows if any(s['type'] == 'generated_image_context' for s in r['segments'])][:9]
                        targets = [r for r in rows if any(s['type'] == 'generated_image' for s in r['segments'])][:9]
                        selected = contexts + targets
                    else:
                        selected = rows[:18]
                    self.assertEqual(len(selected), 18)
                    directory = root / mode / split
                    directory.mkdir(parents=True)
                    pq.write_table(pa.Table.from_pylist(selected, schema=source.schema_arrow),
                                   directory / 'part-00000.parquet', row_group_size=2)
            summary = preflight.build_view(root)
            self.assertEqual(len(list((root / 'parquet_info').glob('*.json'))), 10)
            for path in (root / 'four_mode_switch/parquet_info').glob('*.json'):
                shutil.copyfile(path, root / 'parquet_info' / path.name)
            preflight.setup_environment(root)
            from data.data_utils import add_special_tokens
            from modeling.qwen2 import Qwen2Tokenizer
            tokenizer, tokens, _ = add_special_tokens(Qwen2Tokenizer.from_pretrained(str(preflight.DEFAULT_MODEL)))
            records = {}
            for split in preflight.SPLITS:
                for mode in preflight.MODES:
                    dataset = preflight.make_single_dataset(root, split, mode, tokenizer, tokens)
                    for path, group, row in dataset.units:
                        record = pq.ParquetFile(path).read_row_group(group).to_pylist()[row]
                        data = dataset.compiler.parse_row(record)
                        sequence = dataset.pack_sequence(data, dataset.set_sequence_status())
                        records[(str(Path(path).resolve()), group, row)] = dict(
                            length=sum(sequence['sample_lens']), ce=len(sequence['ce_loss_indexes']),
                            mse=len(sequence['mse_loss_indexes']))
            result = preflight.single_epoch_audit(root, summary, tokenizer, tokens, records)
            self.assertEqual(sum(r['physical_rows'] for r in result.values()), 180)
            self.assertEqual(sum(r['inactive_neutral_slots'] for r in result.values()), 100)
            self.assertEqual(sum(r['mid_epoch_restart_rank_checks'] for r in result.values()), 40)
            self.assertEqual(sum(r['boundary_restart_rank_checks'] for r in result.values()), 40)
            graph_result = root / 'distributed_graph.json'
            mp.spawn(distributed_worker, args=(str(root), str(root / 'gloo_init'), str(graph_result)), nprocs=4, join=True)
            graph = json.loads(graph_result.read_text())
        evidence = preflight.RUN / 'training_implementation_tests.json'
        report = json.loads(evidence.read_text())
        report['actual_single_route_tail_loader'] = dict(real_rows=180, neutral_slots=100,
            ranks=4, ten_single_route_configs=True, missing_rows=0, duplicate_rows=0,
            mid_epoch_restart_rank_checks=40, boundary_restart_rank_checks=40,
            comparison='physical rows, deterministic tensors and masks; random diffusion timesteps resampled')
        report['actual_single_route_distributed_loss'] = graph
        evidence.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    unittest.main()
