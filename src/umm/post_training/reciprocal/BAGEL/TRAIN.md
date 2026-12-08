# Native BAGEL training with reciprocal objectives

Use the native `train/pretrain_unified_navit.py` entry point. Data sampling,
packing, mixed CE/MSE forward, optimizer/scheduler, EMA, logging and checkpoints
follow BAGEL. Reciprocal adds paired semantic tokens and one extra G2U forward.

The TorchUMM recipe is `configs/posttrain/bagel_reciprocal.yaml`. Its `train.args`
keys match native `ModelArguments`, `DataArguments` and `TrainingArguments`.
Grouped datasets are configured by `args.dataset_config_file`; sample weights,
mandatory groups, token budgets and image transforms retain native semantics.

Native image-caption parquet and VQA JSONL are read directly. Use
`BAGEL_EXAMPLE_DATA` for the provided examples, or edit `data/dataset_info.py`
for production datasets. In reciprocal T2I, add `vit_image_transform_args`
alongside the original `image_transform_args`; both views use the same image.

Read [../README.md](../README.md) for launch, standalone migration and checkpoint
commands. Shared method code contains no alternative training framework.
