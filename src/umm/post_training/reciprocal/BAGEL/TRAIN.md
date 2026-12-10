# Native BAGEL training with reciprocal objectives

Use the native `train/pretrain_unified_navit.py` entry point. Data sampling,
packing, mixed CE/MSE forward, optimizer/scheduler, EMA, logging and checkpoints
follow BAGEL. Reciprocal adds paired semantic tokens and one extra G2U forward.
Pretrained weights are now initialized through meta construction and rank-zero
streaming into the native FSDP wrapper. EMA starts from local model shards when
the source weights match, or restores its own checkpoint when resuming.
Only the newest complete checkpoint is kept; new snapshots are published before
old ones are removed. Save-time disk space must hold the old and new snapshots.

The TorchUMM recipe is `configs/posttrain/bagel_reciprocal.yaml`. Its `train.args`
keys match native `ModelArguments`, `DataArguments` and `TrainingArguments`.
Grouped datasets are configured by `args.dataset_config_file`; sample weights,
mandatory groups, token budgets and image transforms retain native semantics.

Native image-caption parquet and VQA JSONL are read directly. The production
recipe uses `BAGEL_DATA_ROOT/unassigned/{t2i,vlm.jsonl}` from the full reuse
conversion. Set the model/data/run path variables and verify the two integer
`num_used_data` counts against `bagel_dataset_info.json` on H100. The checked-in
704-file/2.5M-row counts are estimates, not a measurement of that server's data.
The 100K-step budget uses equal VQA/T2I sampling weights and targets at least
one equivalent understanding epoch under
the documented exposure assumptions; native weighted streaming has no exact
unique-row epoch boundary. Both SigLIP views use the VQA 980/378 resolution.
`BAGEL_EXAMPLE_DATA` remains available for the separate diagnostic configurations.

Read [../README.md](../README.md) for launch, standalone migration and checkpoint
commands. Shared method code contains no alternative training framework.
