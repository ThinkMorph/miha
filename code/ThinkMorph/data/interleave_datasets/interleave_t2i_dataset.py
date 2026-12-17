# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import os

import pyarrow.parquet as pq

from ..distributed_iterable_dataset import DistributedIterableDataset
from ..parquet_utils import get_parquet_data_paths, init_arrow_pf_fs


class InterleavedBaseIterableDataset(DistributedIterableDataset):

    def _init_data(self):
        data = {
            'sequence_plan': [],
            'text_ids_list': [],
            'image_tensor_list': [],
            'num_tokens': 0,
        }
        return data

    def _add_text(self, data, text, need_loss, enable_cfg=True, answer_from=None):
        text_ids = self.tokenizer.encode(text)
        plan = {
            'type': 'text',
            'enable_cfg': int(enable_cfg),
            'loss': int(need_loss),
            'special_token_loss': 0,
            'special_token_label': None,
        }
        if answer_from is not None:
            # The data marks the weighted answer of an answer_only trajectory (CE_NORMALIZATION=token_answer_span):
            # text[answer_from:] and the end-of-turn label. The two parts must tokenize as the whole text does.
            head = self.tokenizer.encode(text[:answer_from])
            if not 0 < answer_from < len(text) or head + self.tokenizer.encode(text[answer_from:]) != text_ids:
                raise ValueError(f"answer_from {answer_from} does not split {text!r} at a token boundary")
            plan['answer_from'] = len(head)
        data['num_tokens'] += len(text_ids)
        data['text_ids_list'].append(text_ids)
        data['sequence_plan'].append(plan)
        return data

    def _add_image(self, data, image, need_loss, need_vae, need_vit, enable_cfg=True):
        assert need_loss or need_vae or need_vit

        if need_loss:
            data['sequence_plan'].append(
                {
                    'type': 'vae_image', 
                    'enable_cfg': 0, 
                    'loss': 1, 
                    'special_token_loss': 0,
                    'special_token_label': None,
                }
            )

            image_tensor = self.transform(image)
            height, width = image_tensor.shape[1:]
            data['num_tokens'] += width * height // self.transform.stride ** 2
            data['image_tensor_list'].append(image_tensor)

        if need_vae:
            data['sequence_plan'].append(
                {
                    'type': 'vae_image', 
                    'enable_cfg': int(enable_cfg), 
                    'loss': 0, 
                    'special_token_loss': 0,
                    'special_token_label': None,
                }
            )

            image_tensor = self.transform(image)
            height, width = image_tensor.shape[1:]
            data['num_tokens'] += width * height // self.transform.stride ** 2
            data['image_tensor_list'].append(image_tensor.clone())

        if need_vit:
            data['sequence_plan'].append(
                {
                    'type': 'vit_image',
                    'enable_cfg': int(enable_cfg), 
                    'loss': 0,
                    'special_token_loss': 0,
                    'special_token_label': None,
                },
            )
            vit_image_tensor = self.vit_transform(image)
            height, width = vit_image_tensor.shape[1:]
            data['num_tokens'] += width * height // self.vit_transform.stride ** 2
            data['image_tensor_list'].append(vit_image_tensor)

        return data

    def _add_video(self, data, frames, frame_indexes, need_loss, need_vae, enable_cfg=True):
        assert int(need_loss) + int(need_vae) == 1

        if need_loss:
            for idx, (image, frame_idx) in enumerate(zip(frames, frame_indexes)):
                current_sequence_plan = {
                    'type': 'vae_image', 
                    'enable_cfg': 0, 
                    'loss': 1, 
                    'special_token_loss': 0,
                    'special_token_label': None,
                    'split_start': idx == 0,
                    'split_end': idx == len(frames) - 1,
                }
                if idx < len(frame_indexes) - 1:
                    current_sequence_plan['frame_delta'] = frame_indexes[idx + 1] - frame_idx
                data['sequence_plan'].append(current_sequence_plan)
                image_tensor = self.transform(image)
                height, width = image_tensor.shape[1:]
                data['image_tensor_list'].append(image_tensor)
                data['num_tokens'] += width * height // self.transform.stride ** 2

        elif need_vae:
            for idx, (image, frame_idx) in enumerate(zip(frames, frame_indexes)):
                current_sequence_plan = {
                    'type': 'vae_image', 
                    'enable_cfg': int(enable_cfg), 
                    'loss': 0, 
                    'special_token_loss': 0,
                    'special_token_label': None,
                    'split_start': idx == 0,
                    'split_end': idx == len(frames) - 1,
                }
                if idx < len(frame_indexes) - 1:
                    current_sequence_plan['frame_delta'] = frame_indexes[idx + 1] - frame_idx
                data['sequence_plan'].append(current_sequence_plan)
                image_tensor = self.transform(image)
                height, width = image_tensor.shape[1:]
                data['image_tensor_list'].append(image_tensor)
                data['num_tokens'] += width * height // self.transform.stride ** 2

        return data


class ParquetStandardIterableDataset(DistributedIterableDataset):

    def __init__(
        self, dataset_name, transform, tokenizer, vit_transform, 
        data_dir_list, num_used_data, parquet_info,
        local_rank=0, world_size=1, num_workers=8, data_status=None,
        cycle_shuffle=False, row_level_pool=False,
    ):
        """
        data_dir_list: list of data directories contains parquet files
        num_used_data: list of number of sampled data paths for each data directory
        vit_transform: input transform for vit model.
        row_level_pool: cycle over single rows instead of whole row groups
            (needs cycle_shuffle and row_group_rows in parquet_info).
        """
        super().__init__(dataset_name, local_rank, world_size, num_workers)
        self.cycle_shuffle = cycle_shuffle
        if cycle_shuffle and num_workers not in (0, 1):
            raise ValueError("Cycling pools currently support num_workers 0 or 1")
        if row_level_pool and not cycle_shuffle:
            raise ValueError("row_level_pool requires cycle_shuffle")
        self.transform = transform
        self.vit_transform = vit_transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        if row_level_pool:
            # A row-level pool is every row of its directories. num_used_data
            # picks that many files in listdir order, so a pool split over
            # several Parquets (jigsaw_sft_1006_expanded after its 10-13
            # recovery) would silently lose files; use them all.
            all_files = [1 if d.endswith(".parquet") else sum(name.endswith(".parquet") for name in os.listdir(d))
                         for d in data_dir_list]
            if all_files != list(num_used_data) and local_rank == 0:
                print(f"{dataset_name}: row-level pool reads all {all_files} Parquet files, not num_used_data {num_used_data}")
            num_used_data = all_files
        self.data_paths = self.get_data_paths(data_dir_list, num_used_data, parquet_info)
        if row_level_pool:
            from ..four_mode import single_row_units
            self.data_paths = single_row_units(self.data_paths, parquet_info)
        elif any("row_group_selected_rows" in parquet_info.get(group[0], {}) for group in self.data_paths):
            # Whole row groups would read the rows a subset view leaves out.
            raise ValueError(f"{dataset_name}: row_group_selected_rows needs row_level_pool")
        self.set_epoch()

    def set_epoch(self, seed=42):
        if self.cycle_shuffle:
            self.cycle_seed = seed
        else:
            super().set_epoch(seed)

    def _iter_cycling(self):
        from ..four_mode import cycling_rows

        cache = {}

        def read_rows(group):
            # A row-level unit is (path, row_group, row); keep the last row
            # group in case consecutive units share it.
            path, row_group = group[:2]
            if cache.get("key") != (path, row_group):
                fs = init_arrow_pf_fs(path)
                with fs.open_input_file(path) as stream:
                    rows = pq.ParquetFile(stream).read_row_group(row_group).to_pylist()
                cache.update(key=(path, row_group), rows=rows)
            rows = cache["rows"]
            return rows[group[2]:group[2] + 1] if len(group) == 3 else rows

        resume = (self.data_status or {}).get(0)
        last_valid_cycle = resume["cycle"] if resume else 0
        for row, cursor in cycling_rows(
            self.data_paths, read_rows, self.cycle_seed, self.local_rank,
            self.world_size, self.dataset_name, resume,
        ):
            if cursor["cycle"] > last_valid_cycle + 1:
                raise ValueError(f"No parseable samples in {self.dataset_name} rank {self.local_rank}")
            try:
                data = self.parse_row(row)
                if not data:
                    continue
            except Exception as error:
                print(f"Skipping invalid {self.dataset_name} sample: {error}")
                continue
            last_valid_cycle = cursor["cycle"]
            data['data_indexes'] = dict(dataset_name=self.dataset_name, worker_id=0,
                                        data_indexes=cursor)
            yield data

    def get_data_paths(self, data_dir_list, num_used_data, parquet_info):
        row_groups = []
        for data_dir, num_data_path in zip(data_dir_list, num_used_data):
            data_paths = get_parquet_data_paths([data_dir], [num_data_path])
            for data_path in data_paths:
                if self.cycle_shuffle and data_path not in parquet_info:
                    raise ValueError(f"Missing row-group metadata for {data_path}")
                if data_path in parquet_info.keys():
                    num_row_groups = parquet_info[data_path]['num_row_groups']
                    for rg_idx in range(num_row_groups):
                        row_groups.append((data_path, rg_idx))
        return row_groups

    def parse_row(self, row):
        raise NotImplementedError

    def __iter__(self):
        if self.cycle_shuffle:
            yield from self._iter_cycling()
            return
        file_paths_per_worker, worker_id = self.get_data_paths_per_worker()
        if self.data_status is not None:
            global_row_group_start_id = self.data_status[worker_id][0]
            row_start_id = self.data_status[worker_id][1] + 1
        else:
            global_row_group_start_id = 0
            row_start_id = 0

        print(
            f"rank-{self.local_rank} worker-{worker_id} dataset-{self.dataset_name}: "
            f"resuming data at global_rg#{global_row_group_start_id}, row#{row_start_id}"
        )

        while True:
            file_paths_per_worker_ = file_paths_per_worker[global_row_group_start_id:]
            for global_row_group_idx, (parquet_file_path, row_group_id) in enumerate(
                file_paths_per_worker_, start=global_row_group_start_id
            ):
                fs = init_arrow_pf_fs(parquet_file_path)
                with fs.open_input_file(parquet_file_path) as f:
                    try:
                        fr = pq.ParquetFile(f)
                        df = fr.read_row_group(row_group_id).to_pandas()
                        df = df.iloc[row_start_id:]
                    except Exception as e:
                        print(f'Error {e} in rg#{row_group_id}, {parquet_file_path}')
                        continue

                    for row_idx, row in df.iterrows():
                        try:
                            data = self.parse_row(row)
                            if len(data) == 0:
                                continue
                            data['data_indexes'] = {
                                "data_indexes": [global_row_group_idx, row_idx],
                                "worker_id": worker_id,
                                "dataset_name": self.dataset_name,
                            }
                        except Exception as e:
                            print(f'Error {e} in rg#{row_group_id}, {parquet_file_path}')
                            continue
                        yield data

                    row_start_id = 0
            global_row_group_start_id = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")
