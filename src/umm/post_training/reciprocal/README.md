# Reciprocal: native BAGEL training + G2U/U2G

BAGEL is modified directly under `BAGEL/`. Training reuses its native
`DataConfig`, streaming datasets, `PackedDataset`, sequence plans, image
transforms, FSDP wrapper, optimizer/scheduler, EMA, logs and `FSDPCheckpoint`.
The previous independent JSONL loaders, fixed per-task batches and DCP training
checkpoint implementation have been removed.

```text
reciprocal/
├── config.py, predictor.py, flow.py, attention.py  # reusable method components
├── pipeline.py                                  # torchrun dispatch
└── BAGEL/
    ├── data/dataset_base.py       # native group sampling, token packing, collation
    ├── data/t2i_dataset.py        # native parquet reader + paired ViT view
    ├── data/transforms.py         # unchanged native image transforms
    ├── data/configs/reciprocal.yaml
    ├── modeling/bagel/bagel.py    # native packed forward + semantic loss / G2U
    ├── train/pretrain_unified_navit.py  # native loop, EMA and data-status handling
    ├── train/fsdp_utils.py        # native FSDP/checkpoint code + predictor wrapping
    ├── inferencer.py, gen.py      # joint sampling / VQA
    └── configs/reciprocal.yaml
```

One packed forward computes native CE/MSE plus semantic velocity loss. An
additional masked understanding forward uses stopped features from the paired
T2I images for G2U. VQA stays in the main packed forward with complete images.
Both backwards finish before the native optimizer and EMA update.

**G2U's teacher is the generation backbone's VAE-token hidden states**, captured
after blocks `[5, 12, 19, 26]` (zero-based). Each 3584-channel layer output is
detached, spatially resized to the student grid and normalized, then concatenated
into 14336-channel targets. The student grid supplies dimensions only; it does
not supply SigLIP feature values. These are backbone states at VAE-token positions,
not intermediate convolutional activations inside the VAE encoder itself.
The predictor uses width **1024**, **10** Transformer blocks and **16** heads
(64 channels per head), with 144,329,728 parameters. Its output stays 14336-wide.

U2G corrupts the **SigLIP output before the connector**. Its velocity target and
sampling state live in SigLIP space (1152 channels in full BAGEL); the connector
projects the noisy tokens into the 3584-channel backbone. Time and position
embeddings are added after projection. Two independent branch-local switches are
available in `train.method`:

```yaml
semantic_space: siglip
freeze_generation_encoder: true    # Stop U2G gradients into SigLIP.
freeze_generation_connector: true  # Set false to train connector with U2G.
```

Both default to frozen for U2G. VQA and G2U still train SigLIP and the connector.
A frozen U2G connector preserves input gradients when the SigLIP-unfreeze
ablation is enabled. Neither switch changes module `requires_grad` during a
forward. Native worker-sampled logit-normal times, timestep shift and linear
flow corruption remain the default; the two streams share time and use
independent Gaussian noise.

`semantic_space: siglip` refers only to the U2G semantic flow state/velocity.
It does not select G2U's teacher. The three targets have different sources:

| Objective | Target | Full BAGEL channels |
| --- | --- | --- |
| G2U masked prediction | Concatenated generation-backbone VAE-token layer states | 14336 |
| U2G semantic denoising | Semantic noise minus clean SigLIP features | 1152 |
| VAE denoising | Latent noise minus clean patchified VAE latent | 64 |

## Launch

From the TorchUMM root, in the BAGEL environment:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export BAGEL_MODEL_PATH=/path/to/BAGEL-7B-MoT
export BAGEL_DATA_ROOT=/path/to/converted/bagel/full_reuse
export BAGEL_RUN_DIR=/path/to/runs/reciprocal_full_8h100
PYTHONPATH=src python -m umm.cli.main train --config configs/posttrain/bagel_reciprocal.yaml
```

For **one server with eight GPUs**, keep `nnodes: 1`, `node_rank: 0`,
`nproc_per_node: 8`, `master_addr: 127.0.0.1`, and the FSDP mesh at
`num_replicate: 1`, `num_shard: 8`. No public/private server IP is needed.
The rendezvous port (default 29508) must be unused. To change it:

```bash
PYTHONPATH=src python -m umm.cli.main train \
  --config configs/posttrain/bagel_reciprocal.yaml \
  --set train.torchrun.master_port=29509
```

This CLI already invokes torchrun; do not wrap it in another torchrun command.
Rank/world-size environment variables are assigned by torchrun. No explicit
`NCCL_SOCKET_IFNAME` or `GLOO_SOCKET_IFNAME` is required for this single-node
recipe; retain NCCL's default topology/transport selection.

The recipe now uses `train.args` for native BAGEL arguments and `train.method`
for the added objectives. Old `train.training` / `train.data` overrides are
rejected. Use `train.args.total_steps`, `train.args.lr`, `train.args.num_workers`,
`train.args.checkpoint_dir`, etc. Data-group weights, mandatory groups and image
transforms belong in the YAML selected by `args.dataset_config_file`.

The default is a fixed full-reuse recipe for 8 H100 80GB GPUs: 100,000 updates,
LR 1e-5, constant schedule, 2,000 warmup updates, EMA 0.9999, 40K/45K packed
tokens, and eight workers per rank. Both SigLIP views use 980/378; VAE stays
1024/512. VQA/T2I group weights are 1:1 with both groups mandatory; save every
10,000 update indices plus the final checkpoint. At estimated costs of 2474
tokens/VQA row and 6K-9K/joint T2I example, this budgets roughly 1.14-1.55
equivalent VQA epochs for 2.5M rows. These are exposure estimates, not guaranteed
unique-row coverage or measurements of the H100 dataset.
There is no startup profiling, automatic step calculation or replacement loader.
Pretrained initialization runs inside the same native entrypoint: models are
built on meta, rank zero streams weights into each FSDP unit, and the native
wrapper broadcasts/shards them. Matching model/EMA sources copy local shards;
resuming different raw/EMA weights restores each separately. Full FP32 model
replicas are not constructed on every CPU rank. Component/from-scratch workflows
retain their original initialization path.

Native registrations point to `$BAGEL_DATA_ROOT/unassigned/t2i` and
`$BAGEL_DATA_ROOT/unassigned/vlm.jsonl`, matching the full reuse converter.
The data YAML has planning counts of **704 parquet files and 2,500,000 VQA rows**.
Replace these two integers with counts from the actual H100-side conversion;
round the T2I path count up to a multiple of 64 if necessary, using native path
repetition so floor sharding does not drop whole files. VQA floor sharding may
drop at most 63 tail rows. Native counts, not collected image-group quotas,
determine the training dataset. Absolute VQA image paths must still be reachable.
Example registrations remain available via `BAGEL_EXAMPLE_DATA` for diagnostics.

## Standalone migration

Copy `reciprocal/`, install `BAGEL/requirements.txt` plus matching FlashAttention,
and supply model weights/data. Edit paths in `BAGEL/configs/reciprocal.yaml`.
From the directory containing the copied `reciprocal/`:

```bash
export BAGEL_MODEL_PATH=/path/to/BAGEL-7B-MoT
export BAGEL_DATA_ROOT=/path/to/converted/bagel/full_reuse
export BAGEL_RUN_DIR=/path/to/runs/reciprocal_full_8h100
torchrun --standalone --nproc_per_node=8 \
  reciprocal/BAGEL/train/pretrain_unified_navit.py \
  --config reciprocal/BAGEL/configs/reciprocal.yaml
```

The standalone recipe's `args.dataset_config_file` is
`reciprocal/BAGEL/data/configs/reciprocal.yaml`. Relative paths resolve from the
working directory. Native HfArgumentParser flags also work without `--config`;
`--reciprocal_config PATH` optionally loads method-only settings.

`method.enabled: false` disables pairing and the auxiliary objectives for a
native CE/MSE baseline. Original CE/MSE weights and the timestep shift are
controlled by `args.ce_weight`, `args.mse_weight`, and `args.timestep_shift`.

## Native checkpoints

A checkpoint contains `model.safetensors`, `ema.safetensors`, optimizer shards,
`scheduler.pt`, `data_status.pt`, plus `reciprocal_config.json` recording the
added method configuration and a `checkpoint_complete.json` publication marker.
Saves go to a hidden temporary directory, synchronize successful writes and
atomically publish the numeric directory. Only then are older complete native
checkpoints in the same checkpoint directory removed. **Only the newest complete
checkpoint is retained**; writing the replacement temporarily requires room for
both (about 440 GiB for the full model). Partial/symlink/unrecognized directories
are not pruned or selected for auto-resume. A failed save preserves the previous
complete snapshot. An abnormal process exit can leave a hidden incomplete folder;
auto-resume ignores it. Copy checkpoints needed for long-term evaluation outside
this managed directory before the next save.

Directory names retain native zero-based step IDs:
`0000001` is saved after the second optimizer update and resumes at step index 2.
Resume optimizer/data progress with the native `resume_from`, `auto_resume`,
`resume_model_only` and `finetune_from_ema` options. Full optimizer resume needs
compatible native sharding; changing topology can use model-only fine-tuning.
Changing the predictor from 384/12 to 1024/16 changes its parameter shapes.
Start the new configuration from original BAGEL weights in a new run directory,
or resume a matching 1024/16 checkpoint. Inference can still read older
SigLIP-space checkpoints using the predictor settings saved in their metadata.
Checkpoints explicitly record `method.semantic_space: siglip`. Older reciprocal
checkpoints trained with noise after the connector (including the earlier DCP
experiments) cannot resume this changed objective or use the new sampler. They
are rejected explicitly, even if a small model's two feature widths happen to
match. Start this version from original BAGEL weights or a new SigLIP-space
reciprocal checkpoint.

Inference defaults to EMA weights and keeps base config/tokenizer/VAE files
separate via `model_path`:

```bash
python reciprocal/BAGEL/gen.py --config reciprocal/BAGEL/configs/generation.yaml
```

## Verification

```bash
python -m pytest reciprocal/test_core.py reciprocal/BAGEL/test_reciprocal.py \
  reciprocal/BAGEL/test_native_training.py reciprocal/BAGEL/test_portability.py -q
torchrun --standalone --nproc_per_node=4 -m \
  reciprocal.BAGEL.train.smoke_distributed --output output/native-smoke
```

Tests compare disabled-method CE/MSE directly with the original BAGEL forward,
check preservation of native sampler/defaults/transforms, verify branch gradients,
and exercise native FSDP/EMA, accumulation, T2I-empty ranks and checkpoint restore.
See `docs/post-training-reciprocal.md` in TorchUMM for algorithm details.
