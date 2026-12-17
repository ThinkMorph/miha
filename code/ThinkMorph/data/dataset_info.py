# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import os

from .interleave_datasets import UnifiedEditIterableDataset, UnifiedSegmentIterableDataset
from .t2i_dataset import T2IIterableDataset
from .vlm_dataset import SftJSONLIterableDataset


DATASET_REGISTRY = {
    't2i_pretrain': T2IIterableDataset,
    'vlm_sft': SftJSONLIterableDataset,
    'unified_edit': UnifiedEditIterableDataset,
    'unified_segments': UnifiedSegmentIterableDataset,
}


# File stem of each Frozen Lake 1005 pool in its flat folder (display names: generation -> image editing).
FROZEN_LAKE_1005_FILES = {'answer_only': 'answer_only', 'text_only': 'text_only', 'tool_only': 'tool_only',
                          'generation_only': 'image_editing', 'tool_generation_switch': 'tool_imageediting_switch'}

DATASET_INFO = {
    'unified_edit':{
        'seedxedit_multi': {
            'data_dir': 'your_data_path/bagel_example/editing/seedxedit_multi',
            'num_files': 10,
            'num_total_samples': 1000,
            "parquet_info_path": 'your_data_path/bagel_example/editing/parquet_info/seedxedit_multi_nas.json', # information of the parquet files
		},
    },
    'unified_segments': {
        # Paths are relative to the working directory the training script is
        # launched from (normally `ThinkMorph/`), matching the keys
        # in parquet_info/*.json.
        'ada_vsp': {
            'data_dir': 'data/unified/ada_vsp',
            'parquet_info_path': 'data/unified/parquet_info/ada_vsp.json',
        },
        'ada_frozenlake_train': {
            'data_dir': os.environ.get(
                'ADA_FROZENLAKE_TRAIN_DIR',
                'data/unified/ada_frozenlake_sft/train',
            ),
            'parquet_info_path': os.environ.get(
                'ADA_FROZENLAKE_PARQUET_INFO',
                'data/unified/ada_frozenlake_sft/parquet_info/ada_frozenlake_train.json',
            ),
        },
        'ada_frozenlake_validation': {
            'data_dir': os.environ.get(
                'ADA_FROZENLAKE_VALIDATION_DIR',
                'data/unified/ada_frozenlake_sft/test',
            ),
            'parquet_info_path': os.environ.get(
                'ADA_FROZENLAKE_VALIDATION_PARQUET_INFO',
                'data/unified/ada_frozenlake_sft/parquet_info/ada_frozenlake_validation.json',
            ),
        },
        'ada_jigsaw_train': {
            'data_dir': os.environ.get(
                'ADA_JIGSAW_TRAIN_DIR',
                'data/unified/ada_jigsaw_sft/train',
            ),
            'parquet_info_path': os.environ.get(
                'ADA_JIGSAW_PARQUET_INFO',
                'data/unified/ada_jigsaw_sft/parquet_info/ada_jigsaw_train.json',
            ),
        },
        'ada_jigsaw_validation': {
            'data_dir': os.environ.get(
                'ADA_JIGSAW_VALIDATION_DIR',
                'data/unified/ada_jigsaw_sft/test',
            ),
            'parquet_info_path': os.environ.get(
                'ADA_JIGSAW_VALIDATION_PARQUET_INFO',
                'data/unified/ada_jigsaw_sft/parquet_info/ada_jigsaw_validation.json',
            ),
        },
        'ada_webqa_train': {
            'data_dir': os.environ.get(
                'ADA_WEBQA_TRAIN_DIR',
                'data/unified/ada_webqa_sft/train',
            ),
            'parquet_info_path': os.environ.get(
                'ADA_WEBQA_PARQUET_INFO',
                'data/unified/ada_webqa_sft/parquet_info/ada_webqa_train.json',
            ),
        },
        'ada_webqa_validation': {
            'data_dir': os.environ.get(
                'ADA_WEBQA_VALIDATION_DIR',
                'data/unified/ada_webqa_sft/test',
            ),
            'parquet_info_path': os.environ.get(
                'ADA_WEBQA_VALIDATION_PARQUET_INFO',
                'data/unified/ada_webqa_sft/parquet_info/ada_webqa_validation.json',
            ),
        },
        'ada_tc_train': {
            'data_dir': os.environ.get(
                'ADA_TC_TRAIN_DIR',
                'data/unified/ada_tc_sft/train_distributed_8gpu',
            ),
            'parquet_info_path': os.environ.get(
                'ADA_TC_PARQUET_INFO',
                'data/unified/ada_tc_sft/parquet_info/ada_tc_train_distributed_8gpu.json',
            ),
        },
        'ada_tc_validation': {
            'data_dir': os.environ.get(
                'ADA_TC_VALIDATION_DIR',
                'data/unified/ada_tc_sft/test',
            ),
            'parquet_info_path': os.environ.get(
                'ADA_TC_VALIDATION_PARQUET_INFO',
                'data/unified/ada_tc_sft/parquet_info/ada_tc_validation.json',
            ),
        },
        'tool_gen_frozenlake_train': {
            'data_dir': os.environ.get(
                'TOOL_GEN_FROZENLAKE_TRAIN_DIR',
                'data/unified/tool_gen_frozenlake_sft/train',
            ),
            'parquet_info_path': os.environ.get(
                'TOOL_GEN_FROZENLAKE_TRAIN_PARQUET_INFO',
                'data/unified/tool_gen_frozenlake_sft/parquet_info/tool_gen_frozenlake_train.json',
            ),
        },
        'tool_gen_frozenlake_validation': {
            'data_dir': os.environ.get(
                'TOOL_GEN_FROZENLAKE_VALIDATION_DIR',
                'data/unified/tool_gen_frozenlake_sft/validation',
            ),
            'parquet_info_path': os.environ.get(
                'TOOL_GEN_FROZENLAKE_VALIDATION_PARQUET_INFO',
                'data/unified/tool_gen_frozenlake_sft/parquet_info/tool_gen_frozenlake_validation.json',
            ),
        },
        'visual_search_tool_gen_train': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_TOOL_GEN_TRAIN_DIR',
                'data/unified/visual_search_sft_canonical_adaeval/tool_gen_capability/train',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_TOOL_GEN_TRAIN_PARQUET_INFO',
                'data/unified/visual_search_sft_canonical_adaeval/tool_gen_capability/parquet_info/tool_gen_capability_train.json',
            ),
        },
        'visual_search_tool_gen_validation': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_TOOL_GEN_VALIDATION_DIR',
                'data/unified/visual_search_sft_canonical_adaeval/tool_gen_capability/validation',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_TOOL_GEN_VALIDATION_PARQUET_INFO',
                'data/unified/visual_search_sft_canonical_adaeval/tool_gen_capability/parquet_info/tool_gen_capability_validation.json',
            ),
        },
        'visual_search_tool_minio3_train': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_TOOL_MINIO3_TRAIN_DIR',
                'data/unified/visual_search_sft_canonical_adaeval/tool_minio3/train',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_TOOL_MINIO3_TRAIN_PARQUET_INFO',
                'data/unified/visual_search_sft_canonical_adaeval/tool_minio3/parquet_info/tool_minio3_train.json',
            ),
        },
        'visual_search_tool_minio3_validation': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_TOOL_MINIO3_VALIDATION_DIR',
                'data/unified/visual_search_sft_canonical_adaeval/tool_minio3/validation',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_TOOL_MINIO3_VALIDATION_PARQUET_INFO',
                'data/unified/visual_search_sft_canonical_adaeval/tool_minio3/parquet_info/tool_minio3_validation.json',
            ),
        },
        # 0917 five-route comparison. Every view shares one system prompt
        # (SHA-256 20da6d50...) and keeps the source train/validation split, so
        # the routes stay comparable. parquet_info is per split: dataset_base
        # rebuilds those keys from the basename alone, and the direct shards
        # are named identically in train/ and validation/.
        'visual_search_0917_direct_train': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_0917_DIRECT_TRAIN_DIR',
                'data/unified/visual_search/answer_only/train',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_0917_DIRECT_TRAIN_PARQUET_INFO',
                'data/unified/visual_search/parquet_info.json',
            ),
        },
        'visual_search_0917_direct_validation': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_0917_DIRECT_VALIDATION_DIR',
                'data/unified/visual_search/answer_only/validation',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_0917_DIRECT_VALIDATION_PARQUET_INFO',
                'data/unified/visual_search/parquet_info.json',
            ),
        },
        # Text-only CoT: original image/question, assistant reasoning and answer CE.
        'visual_search_0917_text_train': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_0917_TEXT_TRAIN_DIR',
                'data/unified/visual_search/text_only/train',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_0917_TEXT_TRAIN_PARQUET_INFO',
                'data/unified/visual_search/text_only/train_parquet_info.json',
            ),
        },
        'visual_search_0917_text_validation': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_0917_TEXT_VALIDATION_DIR',
                'data/unified/visual_search/text_only/validation',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_0917_TEXT_VALIDATION_PARQUET_INFO',
                'data/unified/visual_search/text_only/validation_parquet_info.json',
            ),
        },
        'visual_search_0917_tool_train': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_0917_TOOL_TRAIN_DIR',
                'data/unified/visual_search/tool_only/train',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_0917_TOOL_TRAIN_PARQUET_INFO',
                'data/unified/visual_search/parquet_info.json',
            ),
        },
        'visual_search_0917_tool_validation': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_0917_TOOL_VALIDATION_DIR',
                'data/unified/visual_search/tool_only/validation',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_0917_TOOL_VALIDATION_PARQUET_INFO',
                'data/unified/visual_search/parquet_info.json',
            ),
        },
        # Generation-only: reasoning, <image_start>, a generated highlight image
        # (VAE MSE target) and <image_end> reasoning with the answer.
        'visual_search_0917_generation_train': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_0917_GENERATION_TRAIN_DIR',
                'data/unified/visual_search/image_editing/train',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_0917_GENERATION_TRAIN_PARQUET_INFO',
                'data/unified/visual_search/parquet_info.json',
            ),
        },
        'visual_search_0917_generation_validation': {
            'data_dir': os.environ.get(
                'VISUAL_SEARCH_0917_GENERATION_VALIDATION_DIR',
                'data/unified/visual_search/image_editing/validation',
            ),
            'parquet_info_path': os.environ.get(
                'VISUAL_SEARCH_0917_GENERATION_VALIDATION_PARQUET_INFO',
                'data/unified/visual_search/parquet_info.json',
            ),
        },
        # 0917 four_mode_switch: symlinks to the four route views above plus
        # tool_generation_switch. Its parquet_info
        # also lists every row group's rows, which row_level_pool needs.
        # four_mode_without_switch (--without-switch) is the same view without
        # the switch pool.
        **{
            f'visual_search_0917_{view}_{mode}_{split}': {
                'data_dir': os.environ.get(
                    f'VISUAL_SEARCH_0917_{view.upper()}_{mode.upper()}_{split.upper()}_DIR',
                    f'data/unified/visual_search/{FROZEN_LAKE_1005_FILES[mode]}/{split}',
                ),
                'parquet_info_path': os.environ.get(
                    f'VISUAL_SEARCH_0917_{view.upper()}_{mode.upper()}_{split.upper()}_PARQUET_INFO',
                    f'data/unified/visual_search/parquet_info.json',
                ),
            }
            for view, modes in (
                ('four_mode_switch', ('answer_only', 'text_only', 'tool_only', 'generation_only',
                                      'tool_generation_switch')),
                ('four_mode_without_switch', ('answer_only', 'text_only', 'tool_only',
                                              'generation_only')),
            )
            for mode in modes
            for split in ('train', 'validation')
        },
        # Frozen Lake 10-01 (frozen_lake_sft_1001): the tool_only and
        # generation_only views of the single-route runs (answer_only added
        # 2026-10-14 for aurora_depth500_sft_1013, text_only 2026-10-14 for
        # counting_sft_1012), and four_mode_switch. Every parquet_info lists row_group_rows.
        **{
            f'frozen_lake_1001_{mode}_{split}': {
                'data_dir': os.environ.get(
                    f'FROZEN_LAKE_1001_{mode.upper()}_{split.upper()}_DIR',
                    f'data/unified/frozen_lake/frozen_lake_sft_1001/{mode}/{split}',
                ),
                'parquet_info_path': os.environ.get(
                    f'FROZEN_LAKE_1001_{mode.upper()}_{split.upper()}_PARQUET_INFO',
                    f'data/unified/frozen_lake/frozen_lake_sft_1001/parquet_info/{mode}_{split}.json',
                ),
            }
            for mode in ('answer_only', 'text_only', 'tool_only', 'generation_only')
            for split in ('train', 'validation')
        },
        **{
            f'frozen_lake_1001_four_mode_switch_{mode}_{split}': {
                'data_dir': os.environ.get(
                    f'FROZEN_LAKE_1001_FOUR_MODE_SWITCH_{mode.upper()}_{split.upper()}_DIR',
                    f'data/unified/frozen_lake/frozen_lake_sft_1001/four_mode_switch/{split}/{mode}',
                ),
                'parquet_info_path': os.environ.get(
                    f'FROZEN_LAKE_1001_FOUR_MODE_SWITCH_{mode.upper()}_{split.upper()}_PARQUET_INFO',
                    f'data/unified/frozen_lake/frozen_lake_sft_1001/four_mode_switch/parquet_info/{mode}_{split}.json',
                ),
            }
            for mode in ('answer_only', 'text_only', 'tool_only', 'generation_only',
                         'tool_generation_switch')
            for split in ('train', 'validation')
        },
        # Joint four-task SFT 10-26 (FL, Visual Search, Depth, Jigsaw): data/unified/joint_sft_1026, five pools of
        # relative symlinks whose parquet_info selects the SFT rows.
        **{
            f'joint_1026_{mode}_train': {
                'data_dir': os.environ.get(
                    f'JOINT_1026_{mode.upper()}_TRAIN_DIR',
                    f'data/unified/joint_sft_1026/four_mode_switch/train/{mode}',
                ),
                'parquet_info_path': os.environ.get(
                    f'JOINT_1026_{mode.upper()}_TRAIN_PARQUET_INFO',
                    f'data/unified/joint_sft_1026/four_mode_switch/parquet_info/{mode}_train.json',
                ),
            }
            for mode in ('answer_only', 'text_only', 'tool_only', 'generation_only', 'tool_generation_switch')
        },
        # Frozen Lake since 2026-11-04: one task folder, <route>/<split>/part-NNNNN.parquet and one parquet_info.json.
        # The single-route and the four_mode_switch names read the same files; the runners pass the folder anyway.
        **{
            f'frozen_lake_1005{view}_{mode}_{split}': {
                'data_dir': os.environ.get(
                    f'FROZEN_LAKE_1005{view.upper()}_{mode.upper()}_{split.upper()}_DIR',
                    f'data/unified/frozen_lake/{FROZEN_LAKE_1005_FILES[mode]}/{split}'),
                'parquet_info_path': os.environ.get(
                    f'FROZEN_LAKE_1005{view.upper()}_{mode.upper()}_{split.upper()}_PARQUET_INFO',
                    'data/unified/frozen_lake/parquet_info.json'),
            }
            for view in ('', '_four_mode_switch')
            for mode in ('answer_only', 'text_only', 'tool_only', 'generation_only',
                         'tool_generation_switch')
            for split in ('train', 'validation')
        },
        **{
            f'miha_{mode}_train': {
                'data_dir': os.path.join(os.environ.get('SFT_DATA_DIR', 'data/sft'), f'{folder}/train'),
                'parquet_info_path': os.path.join(os.environ.get('SFT_DATA_DIR', 'data/sft'), 'parquet_info.json'),
            }
            for mode, folder in FROZEN_LAKE_1005_FILES.items()
        },
        'thinkmorph_spatial': {
            'data_dir': 'data/unified/thinkmorph_spatial',
            'parquet_info_path': 'data/unified/parquet_info/thinkmorph_spatial.json',
        },
    },
    'vlm_sft': {
        'llava_ov': {
			'data_dir': 'your_data_path/bagel_example/vlm/images',
			'jsonl_path': 'your_data_path/bagel_example/vlm/llava_ov_si.jsonl',
			'num_total_samples': 1000
		},
    },
}
