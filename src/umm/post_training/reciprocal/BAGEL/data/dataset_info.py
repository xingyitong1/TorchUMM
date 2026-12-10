# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

from .interleave_datasets import UnifiedEditIterableDataset
from .t2i_dataset import T2IIterableDataset
from .vlm_dataset import SftJSONLIterableDataset


DATASET_REGISTRY = {
    't2i_pretrain': T2IIterableDataset,
    'vlm_sft': SftJSONLIterableDataset,
    'unified_edit': UnifiedEditIterableDataset,
}


EXAMPLE_ROOT = Path(os.environ.get("BAGEL_EXAMPLE_DATA", Path(__file__).parent / "bagel_example"))
FULL_REUSE_ROOT = Path(os.environ.get("BAGEL_DATA_ROOT", "/mnt/data/umm/converted/bagel/full_reuse"))

DATASET_INFO = {
    't2i_pretrain': {
        'reciprocal_full_t2i': {
            'data_dir': str(FULL_REUSE_ROOT / 'unassigned/t2i'),
        },
        't2i': {
            'data_dir': str(EXAMPLE_ROOT / 't2i'), # path of the parquet files
            'num_files': 10, # number of data units to be sharded across all ranks and workers
            'num_total_samples': 1000, # number of total samples in the dataset
        },
    },
    'unified_edit':{
        'seedxedit_multi': {
            'data_dir': str(EXAMPLE_ROOT / 'editing/seedxedit_multi'),
            'num_files': 10,
            'num_total_samples': 1000,
            "parquet_info_path": str(EXAMPLE_ROOT / 'editing/parquet_info/seedxedit_multi.json'),
		},
    },
    'vlm_sft': {
        'reciprocal_full_vlm': {
            'data_dir': str(FULL_REUSE_ROOT / 'unassigned'),
            'jsonl_path': str(FULL_REUSE_ROOT / 'unassigned/vlm.jsonl'),
        },
        'llava_ov': {
			'data_dir': str(EXAMPLE_ROOT / 'vlm/images'),
			'jsonl_path': str(EXAMPLE_ROOT / 'vlm/llava_ov_si.jsonl'),
			'num_total_samples': 1000
		},
    },
}
