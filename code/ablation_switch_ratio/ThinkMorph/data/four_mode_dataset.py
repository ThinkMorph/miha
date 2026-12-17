"""One complete trajectory per forward, with per-step quotas proportional to each pool (four_mode_switch)."""

import os
from copy import deepcopy
from types import MethodType

from .dataset_base import PackedDataset
from .four_mode import (IMAGE_TARGET_MODES, MODES, MIX_STATE_KEY, FourModeSchedule, active_modes,
                        fingerprint, cycling_epoch_rows)


def _iter_exact_pool(dataset):
    """Strict compiler for an exact-epoch pool; invalid rows stop the run."""
    import pyarrow.parquet as pq
    from .parquet_utils import init_arrow_pf_fs

    mixture = dataset._exact_mixture
    plan = FourModeSchedule(mixture._seed, mixture.local_rank, mixture.world_size,
                            **mixture._schedule_args).plan
    cache = {}

    def read_rows(unit):
        path, group, row = unit
        if cache.get("key") != (path, group):
            fs = init_arrow_pf_fs(path)
            with fs.open_input_file(path) as stream:
                cache.update(key=(path, group),
                             rows=pq.ParquetFile(stream).read_row_group(group).to_pylist())
        return [cache["rows"][row]]

    resume = (dataset.data_status or {}).get(0)
    for row, cursor in cycling_epoch_rows(
            dataset.data_paths, read_rows, dataset.cycle_seed, dataset.local_rank,
            dataset.world_size, dataset.dataset_name, dataset._exact_mode_index, plan, resume):
        data = dataset.parse_row(row)
        if not data:
            raise ValueError(f"Unparseable exact-epoch row in {dataset.dataset_name}")
        data["data_indexes"] = dict(dataset_name=dataset.dataset_name, worker_id=0,
                                    data_indexes=cursor)
        yield data


class FourModePackedDataset(PackedDataset):
    def __init__(self, data_config, *, trajectories, accumulation, mode_rows, short_ramp=0,
                 completed_steps=0, objective=None, **kwargs):
        if kwargs.get("num_workers", 0) not in (0, 1):
            raise ValueError("Four-mode sampling currently supports num_workers 0 or 1")
        if kwargs.get("max_num_samples_per_batch") != 1 or kwargs.get("use_flex", False):
            raise ValueError("Four-mode sampling requires one trajectory and use_flex=False")
        groups = data_config.grouped_datasets
        flags = [bool(group.get("exact_epoch", False)) for group in groups.values()]
        if any(flags) and not all(flags):
            raise ValueError("exact_epoch must be enabled for every mixture pool")
        self.exact_epoch = bool(flags and all(flags))
        # A pool with 0 rows (the switch pool of four_mode_without_switch) is
        # never scheduled, so its config group must be absent.
        modes = active_modes(mode_rows)
        if set(groups) != set(modes):
            raise ValueError(f"Four-mode config must contain exactly {modes}")
        for mode in modes:
            if groups[mode].get("is_mandatory", False) or not groups[mode].get("cycle_shuffle"):
                raise ValueError("Four-mode groups require cycle_shuffle and must not be mandatory")
            if not groups[mode].get("row_level_pool"):
                # Row-group order would keep a question's adjacent rollouts together.
                raise ValueError("Four-mode groups require row_level_pool")
            if groups[mode].get("dataset_type") != "unified_segments":
                raise ValueError("Four-mode groups must use the unified_segments compiler")
        self._signature = fingerprint(dict(config=vars(data_config), objective=objective,
                                           max_tokens=kwargs["max_num_tokens"],
                                           max_sample_tokens=kwargs["max_num_tokens_per_sample"]))
        self._resume = (kwargs.get("data_status") or {}).get(MIX_STATE_KEY)
        if self._resume is not None:
            for mode, count in zip(MODES, self._resume["samples"]):
                if count and 0 not in (kwargs["data_status"].get(mode) or {}):
                    raise ValueError(f"Missing consumed data cursor for {mode}")
        self._schedule_args = dict(trajectories=trajectories, accumulation=accumulation,
                                   mode_rows=tuple(mode_rows), short_ramp=short_ramp,
                                   completed_steps=completed_steps, resume=self._resume,
                                   signature=self._signature)
        self._group_modes = list(groups)
        if self.exact_epoch:
            # Keep the signature of the supplied config, while omitting the
            # mixture-only flag from the source compiler's constructor.
            data_config = deepcopy(data_config)
            for group in data_config.grouped_datasets.values():
                group.pop("exact_epoch")
            if sum(mode_rows) % (kwargs["world_size"] * trajectories * accumulation):
                raise ValueError("Exact epochs require total rows divisible by optimizer-step size")
        super().__init__(data_config, **kwargs)
        self._seed = 42
        if self.exact_epoch:
            for mode, dataset in zip(self._group_modes, self.grouped_datasets):
                dataset._exact_mixture = self
                dataset._exact_mode_index = MODES.index(mode)
                if len(dataset.data_paths) != mode_rows[dataset._exact_mode_index]:
                    raise ValueError(f"Physical {mode} rows differ from its exact-epoch count")
                dataset._iter_cycling = MethodType(_iter_exact_pool, dataset)

    def set_epoch(self, seed):
        super().set_epoch(seed)
        self._seed = seed
        # Fail before a DataLoader worker starts if resume geometry/objective
        # differs, rather than discovering it during the first collective.
        FourModeSchedule(seed, self.local_rank, self.world_size, **self._schedule_args)

    def __iter__(self):
        # New iterators also reset validation to the same deterministic prefix.
        schedule = FourModeSchedule(self._seed, self.local_rank, self.world_size,
                                    **self._schedule_args)
        iterators = {mode: iter(dataset) for mode, dataset in
                     zip(self._group_modes, self.grouped_datasets)}
        while True:
            mode = MODES[schedule.mode_index()]
            first_cycle = None
            while True:
                sample = next(iterators[mode])
                cursor = sample["data_indexes"]["data_indexes"]
                if first_cycle is None:
                    first_cycle = cursor["cycle"]
                if cursor["cycle"] > first_cycle + 1:
                    raise ValueError(f"No usable {mode} trajectory fits the token limit on rank {self.local_rank}")
                estimated_tokens = sample["num_tokens"] + 2 * len(sample["sequence_plan"])
                if estimated_tokens > min(self.max_num_tokens_per_sample, self.max_num_tokens):
                    if self.exact_epoch:
                        raise ValueError(f"Exact-epoch {mode} trajectory exceeds the token limit")
                    schedule.reject()
                    continue
                sequence = self.pack_sequence(sample, self.set_sequence_status())
                if (len(sequence["sample_lens"]) != 1 or
                        sum(sequence["sample_lens"]) > min(self.max_num_tokens_per_sample, self.max_num_tokens)):
                    if self.exact_epoch:
                        raise ValueError(f"Exact-epoch {mode} trajectory exceeds the packed token limit")
                    schedule.reject()
                    continue
                if not sequence["ce_loss_indexes"]:
                    raise ValueError(f"No CE targets in accepted {mode} trajectory")
                # A switch row whose only model-drawn image is context
                # (generated_image_context) carries no image target; every
                # generation_only row must still carry one.
                expect_image = (mode in IMAGE_TARGET_MODES
                                and not (mode == "tool_generation_switch"
                                         and sample.get("generated_context_only", False)))
                if bool(sequence["mse_loss_indexes"]) != expect_image:
                    raise ValueError(f"Unexpected image supervision in {mode}")
                data = self.to_tensor(sequence)
                index = dict(sample["data_indexes"])
                index["mixture_state"] = schedule.accept()
                data["batch_data_indexes"] = [index]
                yield data
                break


def shuffle_pack_counts(mode_rows, rank, world_size):
    """Rows of each pool that one rank owns per cycle: row_level_pool shards single rows rank::world_size."""
    return [len(range(rank, rows, world_size)) for rows in mode_rows]


class ShufflePackDataset(FourModePackedDataset):
    """FOUR_MODE_SAMPLER=shuffle_pack (2026-10-31): no per-step route quotas. Each rank walks a uniformly random
    permutation of all of its rows (the four pools pooled; every row once per epoch), and closes a pack when the
    next trajectory would push it past ``pack_tokens``. The last trajectory of a pack carries ``pack_end``; the
    trainer takes one pack per rank per accumulation round, so route counts per step follow the data at random."""

    def __init__(self, data_config, *, pack_tokens, only_mode="", **kwargs):
        # only_mode: 32k packing over one pool, for a single-route model; the other pools are dropped.
        self._only_mode = only_mode
        if only_mode:
            if only_mode not in MODES or only_mode not in data_config.grouped_datasets:
                raise ValueError(f"shuffle_pack only_mode {only_mode!r} is not a pool of this config")
            data_config = deepcopy(data_config)
            data_config.grouped_datasets = {only_mode: data_config.grouped_datasets[only_mode]}
            kwargs["mode_rows"] = tuple(rows if mode == only_mode else 0
                                        for mode, rows in zip(MODES, kwargs["mode_rows"]))
        if kwargs.get("data_status"):
            raise ValueError("shuffle_pack does not resume from a saved data position; start from step 0")
        if kwargs.get("completed_steps", 0):
            raise ValueError("shuffle_pack starts at step 0")
        super().__init__(data_config, **kwargs)
        if self.exact_epoch:
            raise ValueError("shuffle_pack uses the row_level_pool cycles, not exact_epoch pools")
        self.pack_tokens = int(pack_tokens)
        if self.pack_tokens < 1:
            raise ValueError("pack_tokens must be positive")
        self.sub_packs = int(os.environ.get("SHUFFLE_PACK_SUB_PACKS", "1"))
        # 11-22 (user: 16 trajectories per GPU drawn from the whole set): SHUFFLE_PACK_FIXED_COUNT=N closes a pack
        # after exactly N trajectories of the permutation instead of at a token budget; the trainer packs a round
        # into forwards of at most pack_max_tokens (--pack_by_round).
        self.fixed_count = int(os.environ.get("SHUFFLE_PACK_FIXED_COUNT", "0") or 0)
        if self.fixed_count < 0:
            raise ValueError("SHUFFLE_PACK_FIXED_COUNT must be non-negative")
        if self.sub_packs < 1:
            raise ValueError("SHUFFLE_PACK_SUB_PACKS must be positive")
        self._mode_rows = tuple(kwargs["mode_rows"])

    def set_epoch(self, seed):
        if not self._only_mode:
            return super().set_epoch(seed)
        # One pool has no route plan to validate; __iter__ below never uses one.
        PackedDataset.set_epoch(self, seed)
        self._seed = seed

    def __iter__(self):
        import random
        iterators = {mode: iter(dataset) for mode, dataset in zip(self._group_modes, self.grouped_datasets)}
        counts = shuffle_pack_counts(self._mode_rows, self.local_rank, self.world_size)
        limit = min(self.max_num_tokens_per_sample, self.max_num_tokens,
                    self.pack_tokens if not self.fixed_count else self.max_num_tokens)
        pending, pack_size, epoch, pack_index, closed = None, 0, 0, 0, 0
        pack_count = 0
        while True:
            order = [mode for mode, count in enumerate(counts) for _ in range(count)]
            random.Random(f"shuffle-pack:{self._seed}:{self.local_rank}:{epoch}").shuffle(order)
            for position, mode_index in enumerate(order):
                mode = MODES[mode_index]
                sample = next(iterators[mode])
                cursor = sample["data_indexes"]["data_indexes"]
                if cursor["cycle"] != epoch:
                    raise ValueError(f"{mode} pool cycle {cursor['cycle']} out of step with shuffle_pack epoch {epoch}")
                sequence = self.pack_sequence(sample, self.set_sequence_status())
                length = sum(sequence["sample_lens"])
                if len(sequence["sample_lens"]) != 1 or length > limit:
                    raise ValueError(f"shuffle_pack {mode} trajectory of {length} tokens exceeds {limit}")
                if not sequence["ce_loss_indexes"]:
                    raise ValueError(f"No CE targets in {mode} trajectory")
                # As in FourModePackedDataset: a switch row whose only model-drawn image is context carries no target.
                expect_image = (mode in IMAGE_TARGET_MODES
                                and not (mode == "tool_generation_switch"
                                         and sample.get("generated_context_only", False)))
                if bool(sequence["mse_loss_indexes"]) != expect_image:
                    raise ValueError(f"Unexpected image supervision in {mode}")
                data = self.to_tensor(sequence)
                data["batch_data_indexes"] = [dict(sample["data_indexes"], shuffle_pack=dict(
                    epoch=epoch, position=position, tokens=length))]
                if pending is not None:
                    closes = (pack_count >= self.fixed_count if self.fixed_count
                              else pack_size + length > self.pack_tokens)
                    closed += int(closes)
                    ends = closes and closed % self.sub_packs == 0
                    pending["batch_data_indexes"][0]["shuffle_pack"].update(pack=pack_index, pack_end=ends)
                    yield pending
                    if closes:
                        pack_size = 0
                        pack_count = 0
                    if ends:
                        pack_index += 1
                pending = data
                pack_size += length
                pack_count += 1
            epoch += 1


def merged_rank_packs(iterators):
    while True:
        for index, iterator in enumerate(iterators):
            while True:
                batch = next(iterator)
                info = batch.batch_data_indexes[0]["shuffle_pack"]
                ends = info["pack_end"]
                info["data_rank"] = index
                if ends and index < len(iterators) - 1:
                    info["pack_end"] = False
                yield batch
                if ends:
                    break
