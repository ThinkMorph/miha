"""Opt-in exact single-route epochs with unsupervised neutral tail slots."""
from copy import deepcopy
import math
import random
from .dataset_base import PackedDataset
from .four_mode import MODES, fingerprint


def normalize_exact_ce(ce, denominator, world_size, weights=None):
    value = ce if weights is None else ce * weights
    if denominator.item() == 0:
        return value.sum() * 0.0
    return value.sum() * world_size / denominator


class ExactSingleRoutePackedDataset(PackedDataset):
    def __init__(self, data_config, *, trajectories, accumulation, num_rows,
                 completed_steps=0, objective=None, **kwargs):
        groups = data_config.grouped_datasets
        if len(groups) != 1 or not all(g.get('exact_epoch') for g in groups.values()):
            raise ValueError('Exact single-route needs one opt-in exact_epoch group')
        if (kwargs.get('max_num_samples_per_batch') != 1 or kwargs.get('use_flex')
                or kwargs.get('num_workers', 0) not in (0, 1)):
            raise ValueError('Exact single-route needs one trajectory, no flex, and at most one worker')
        group = next(iter(groups.values()))
        if not group.get('cycle_shuffle') or not group.get('row_level_pool'):
            raise ValueError('Exact single-route requires all physical row units')
        name = group['dataset_names'][0]
        self.mode = next(mode for mode in MODES if f'_{mode}_' in name)
        self._signature = fingerprint(dict(config=vars(data_config), objective=objective,
            max_tokens=kwargs['max_num_tokens'], max_sample_tokens=kwargs['max_num_tokens_per_sample']))
        config = deepcopy(data_config)
        next(iter(config.grouped_datasets.values())).pop('exact_epoch')
        super().__init__(config, **kwargs)
        self.compiler = self.grouped_datasets[0]
        self.units = sorted(self.compiler.data_paths)
        if num_rows < 1 or len(self.units) != num_rows or len(set(self.units)) != num_rows:
            raise ValueError('Exact single-route physical row count differs')
        if trajectories < 1 or accumulation < 1 or completed_steps < 0:
            raise ValueError('Invalid exact single-route geometry or checkpoint step')
        self.trajectories, self.accumulation, self.num_rows = trajectories, accumulation, num_rows
        self.step_size = self.world_size * trajectories * accumulation
        self.epoch_steps = math.ceil(num_rows / self.step_size)
        self.local_epoch_slots = self.epoch_steps * trajectories * accumulation
        self.completed_steps = completed_steps
        self._seed = 42

    def set_epoch(self, seed):
        super().set_epoch(seed)
        self._seed = seed

    def _neutral_sample(self):
        from PIL import Image
        data = self.compiler._init_data()
        data = self.compiler._add_text(data, 'Inactive training slot.', need_loss=False, enable_cfg=False)
        return self.compiler._add_image(data, Image.new('RGB', (192, 192), (127, 127, 127)),
            need_loss=False, need_vae=True, need_vit=True, enable_cfg=False)

    def __iter__(self):
        import pyarrow.parquet as pq
        import torch
        from .parquet_utils import init_arrow_pf_fs
        guard = dict(version=1, partition='exact_single_neutral', seed=self._seed,
            rank=self.local_rank, world_size=self.world_size, rows=self.num_rows,
            trajectories=self.trajectories, accumulation=self.accumulation,
            units=fingerprint(self.units), objective=self._signature)
        resume = (self.compiler.data_status or {}).get(0)
        sample = self.completed_steps * self.trajectories * self.accumulation
        if resume is not None:
            if resume.get('guard') != guard or resume.get('next_sample') != sample:
                raise ValueError('Exact single-route checkpoint cursor or configuration differs')
        elif sample:
            raise ValueError('Missing exact single-route checkpoint cursor')
        cycle, cache, shuffled = None, {}, None
        while True:
            current_cycle, within = divmod(sample, self.local_epoch_slots)
            if current_cycle != cycle:
                cycle = current_cycle
                shuffled = list(self.units)
                random.Random(f'exact-single:{self._seed}:{self.compiler.dataset_name}:{cycle}').shuffle(shuffled)
            step, local = divmod(within, self.trajectories * self.accumulation)
            round_index, slot = divmod(local, self.trajectories)
            position = ((step * self.accumulation + round_index) * self.world_size * self.trajectories
                        + self.local_rank * self.trajectories + slot)
            inactive = position >= self.num_rows
            physical = None
            if inactive:
                data = self._neutral_sample()
            else:
                physical = shuffled[position]
                path, group, row = physical
                if cache.get('key') != (path, group):
                    fs = init_arrow_pf_fs(path)
                    with fs.open_input_file(path) as stream:
                        cache.update(key=(path, group), rows=pq.ParquetFile(stream).read_row_group(group).to_pylist())
                data = self.compiler.parse_row(cache['rows'][row])
            estimate = data['num_tokens'] + 2 * len(data['sequence_plan'])
            if estimate > min(self.max_num_tokens_per_sample, self.max_num_tokens):
                raise ValueError('Exact single-route trajectory exceeds token limit; no skipping')
            sequence = self.pack_sequence(data, self.set_sequence_status())
            if len(sequence['sample_lens']) != 1 or sum(sequence['sample_lens']) != estimate:
                raise ValueError('Exact single-route must pack one entire trajectory')
            if not inactive:
                if not sequence['ce_loss_indexes']:
                    raise ValueError('Real exact single-route row has no CE target')
                expect_mse = (self.mode == 'generation_only' or
                    (self.mode == 'tool_generation_switch' and not data.get('generated_context_only')))
                if bool(sequence['mse_loss_indexes']) != expect_mse:
                    raise ValueError('Exact single-route row has unexpected image supervision')
            batch = self.to_tensor(sequence)
            if inactive:
                batch.update(packed_label_ids=torch.empty(0, dtype=torch.long),
                             ce_loss_indexes=torch.empty(0, dtype=torch.long),
                             ce_loss_weights=torch.empty(0, dtype=torch.float32))
                if len(batch.get('mse_loss_indexes', [])):
                    raise ValueError('Inactive slot must have zero image supervision')
            cursor = dict(guard=guard, cycle=cycle, next_sample=sample + 1,
                          physical_row=list(physical) if physical else None, inactive=inactive)
            batch['batch_data_indexes'] = [dict(dataset_name=self.compiler.dataset_name,
                worker_id=0, data_indexes=cursor, inactive=inactive)]
            sample += 1
            yield batch
