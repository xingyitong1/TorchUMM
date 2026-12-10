# Reciprocal post-training (BAGEL)

`pipeline: reciprocal` implements G2U masked feature prediction and U2G joint
semantic/image flow matching by modifying BAGEL directly. There is one BAGEL
implementation, under `src/umm/post_training/reciprocal/BAGEL/`:

- `modeling/bagel/bagel.py`: the native `Bagel` class owns heads and task forwards.
- `modeling/bagel/qwen2_navit.py`: native decoder-loop feature capture.
- `train/pretrain_unified_navit.py`: the active reciprocal training loop.
- `data/dataset_base.py` / `data/data_utils.py`: data and sequence packing.
- `inferencer.py` / `gen.py`: joint denoising, VQA and the inference CLI.

The parallel lowercase `bagel/` wrapper and `ReciprocalBagel` subclass are
removed. Only reusable method components (predictor, flow, masks, configuration,
distributed utilities and dispatch) live outside `BAGEL/`.

For migration, copy `reciprocal/` as a whole and follow its
[standalone README](../src/umm/post_training/reciprocal/README.md). BAGEL recipes
are under `BAGEL/configs/`; runtime application code does not depend on TorchUMM
or another BAGEL source tree. Dependencies, weights and data are external inputs.

## Training contract

Data sampling and training infrastructure are native BAGEL: grouped streaming
readers, `DataConfig` / `PackedDataset`, weighted and mandatory groups, token
budgets, overflow buffers, image transforms, CE reweighting, native AdamW and
schedulers, FSDP, EMA, logs and `FSDPCheckpoint`.

1. The native T2I reader adds a paired ViT view before the target VAE block in
   `sequence_plan`. Normal VQA images remain complete. Original parquet/VQA data
   formats and group sampling are retained; new tokens count towards packing budgets.
2. One native packed forward computes CE, VAE velocity MSE and semantic velocity
   MSE. Paired semantic tokens follow the generation expert. Only the generation
   feature slices are stopped after SigLIP, corrupted there, then projected by
   the connector, retaining VQA gradients in the same packed encoder pass.
   The connector's U2G parameter gradients have their own freeze switch.
   Text, semantic and VAE blocks retain the
   native full/noise/causal attention rules.
3. The generation pass captures detached VAE-token states at the configured layers.
   One extra masked understanding forward on those same T2I images computes G2U.
   Its gradient is accumulated before the native optimizer/EMA update. There is
   no separate VQA loader or third VQA forward.
4. The native EMA model is preserved for parameter smoothing and inference. G2U
   targets still come from the online generation forward, not the EMA model.

The objective adds `method.semantic_loss_weight * L_semantic` and
`method.g2u_loss_weight * L_G2U` to native `args.mse_weight * L_mse` and
`args.ce_weight * L_ce`. There is no REPA/cosine U2G objective. `method.enabled:
false` disables the additions for a native CE/MSE baseline. Other native dataset
families retain their existing sequence plans and objectives; the new pairing
is enabled only for the T2I group.

`freeze_generation_encoder: true` freezes SigLIP for U2G, and the independent
`freeze_generation_connector: true` freezes connector parameters for U2G.
Both defaults are true. Set only the latter to false to train the U2G connector
while keeping SigLIP frozen. VQA and G2U remain trainable under both switches.
The connector uses detached parameter views for frozen token rows, preserving
input gradients if SigLIP is unfrozen; it never toggles `requires_grad` or adds
another FSDP-wrapped connector call. Each token is projected once.

For full BAGEL the semantic state is 1152-dimensional, and the velocity head
maps 3584-dimensional backbone states to 1152 dimensions. Both training and
generation follow `SigLIP-space noisy state -> connector -> time/position
embeddings -> backbone -> SigLIP-space velocity`. This does not change G2U's
backbone-layer target dimensions.

### Attention and geometry

Within each image block attention is bidirectional. Across blocks it is causal:

| Query | Text keys | Semantic keys | VAE keys |
| --- | --- | --- | --- |
| Text | Causal | No | No |
| Semantic | Yes | Yes | No |
| VAE | Yes | Yes | Yes |

Different samples in a pack are isolated. FlexAttention uses sparse block masks
and at most 127 isolated padding tokens for BAGEL's tile alignment. `sdpa` is a
dense diagnostic backend. SigLIP retains native packed FlashAttention.

Both image views cover the same full image, resized with preserved aspect ratio
and their native strides (14 for SigLIP, 16 for patchified VAE). Bilinear
interpolation maps each stopped generator feature grid to the SigLIP grid;
each layer's target is then channel-normalized and the layer targets concatenated.
This explicit grid mapping is an adaptation needed for BAGEL's two encoders.

The source of G2U supervision is specifically the **generation backbone at
VAE-token positions**. `image_indexes` is sliced from `packed_vae_token_indexes`
for the paired images and passed as `capture_token_indexes` into the decoder.
SigLIP/semantic positions are excluded from this selection. Resizing the resulting
features onto `vit_grids` changes spatial alignment, not their feature source.
The default target width is `4 * 3584 = 14336`. These are not convolutional
intermediate activations inside the VAE encoder.

The separate 1152-dimensional `semantic_target = noise - SigLIP(image)` supervises
the U2G semantic velocity head, and the 64-dimensional patchified VAE velocity
target supervises image denoising. `method.semantic_space` controls the former
flow state only; moving semantic corruption before the connector did not change
the G2U teacher source.

### Predictor and noise schedule

The default predictor follows [RepFlow, Appendix C.2](https://arxiv.org/html/2609.33217v1#A3.SS2):
75% patch masking, width 384, 10 Transformer blocks, 12 heads, sinusoidal spatial
and timestep embeddings, and masked-position Smooth L1 (`beta=1`). These are
configurable starting values, not validated optimal BAGEL hyperparameters.

Default training reuses BAGEL's actual worker-sampled Gaussian logit for each
generated image/block: `a ~ N(0, 1)`, `u = sigmoid(a)`. It then applies the native
shift `t = shift * u / (1 + (shift - 1) * u)`, controlled by
`train.args.timestep_shift` (default 1). Paired semantic and VAE streams share
this time by default, with independent standard Gaussian noise tensors. All
patches of one image share its time. We retain BAGEL's time convention:

```
x_t = (1-t) * x_clean + t * noise
v_target = noise - x_clean
t=0: clean; t=1: Gaussian noise
```

`semantic_offset: 0` uses a shared time and independent noise, following the joint
denoising idea in [REG, Section 3.2](https://arxiv.org/html/2507.01467v2#S3.SS2).
`semantic_offset: delta` uses the semantic-first three-phase trajectory from
[SFD, Section 3.3](https://arxiv.org/html/2512.04926v1#S3.SS3), reversed into BAGEL's
time convention. For progress `u` in `[0,1]`:

```
r = (1 + delta) * u
t_semantic = clamp(r - delta, 0, 1)
t_image = clamp(r, 0, 1)
```

The native BAGEL timestep shift applies to both times. Use `uniform` sampling
to match SFD's extended-interval recipe; `logit_normal` is the synchronous BAGEL
starting recipe. In the asynchronous ablation, the predictor receives both
times. The two-stream sampler extends BAGEL's single-state sampling: it starts
each stream from independent Gaussian noise and traverses a descending shifted
time grid. Sampling integrates each stream with its **own time difference**, so held
streams do not move. Euler and Heun are implemented. Only the noise trajectory
is borrowed from SFD; no SemVAE or REPA term is introduced.

## Environment, data and launch

Use the native BAGEL environment and `BAGEL/requirements.txt`, including
FlashAttention, PyArrow, decord, OpenCV and wandb. The validation environment is
`/home/zwl/xyt/torchumm-reciprocal-env` (torch 2.5.1, transformers 4.49.0).
The base model files and official BAGEL example data are already present on
this validation machine.

The recipe now uses native arguments:

```yaml
train:
  pipeline: reciprocal
  torchrun:
    nproc_per_node: 8
  env:
    BAGEL_DATA_ROOT: ${BAGEL_DATA_ROOT}
  args:
    model_path: ${BAGEL_MODEL_PATH}
    dataset_config_file: src/umm/post_training/reciprocal/BAGEL/data/configs/reciprocal.yaml
    # ...native ModelArguments/DataArguments/TrainingArguments...
  method:
    enabled: true
    # ...predictor, masking, semantic-flow options...
```

```bash
export BAGEL_MODEL_PATH=/path/to/BAGEL-7B-MoT
export BAGEL_DATA_ROOT=/path/to/converted/bagel/full_reuse
export BAGEL_RUN_DIR=/path/to/runs/reciprocal_full_8h100
PYTHONPATH=src python -m umm.cli.main train \
  --config configs/posttrain/bagel_reciprocal.yaml
```

Use `--set train.args.lr=...`, `train.args.total_steps`, etc. The old
`train.training` / `train.data` schema is rejected to avoid silently ignoring
old overrides. Resolution, data-group weights and mandatory flags are in the
YAML named by `args.dataset_config_file`. There are no independent fixed
`generation_batch_size` or `understanding_batch_size` loaders. Sample counts
per update depend on the native token budget; adding semantic tokens can change
how many samples fit without changing the sampling rule.

The production recipe reads the full reuse export's `unassigned/t2i` parquet
and `unassigned/vlm.jsonl` directly, via static native dataset registrations.
It does not use the build-v14.2 quotas or mix in dev. Other layouts can be
registered through native `BAGEL/data/dataset_info.py`.
Keep enough shards/rows for the rank/worker layout.
When both native tasks are enabled, preserve the native mandatory-group convention.
The recipe excludes editing from this initial T2I/VQA experiment; native editing
readers and sequence support remain available.

The eight-H100 recipe uses 40960 expected tokens, 46080 maximum tokens and 16384
per sample, FP32 master parameters, BF16 compute/reduction, native AdamW
epsilon/betas, constant schedule with 2000 warmup updates and EMA=0.9999. These
settings are not reduced to fit the four-A6000 validation server. Set native
`num_replicate`, `num_shard` and `sharding_strategy` for the target GPU topology.
GPU sharding is required for the sequential reciprocal backwards; the exposed
CPU-offload combination is rejected when it would make gradient accumulation
unsafe. See the standalone instructions in the method's README.

### Fixed 8-H100 full-reuse experiment recipe (2026-12-10)

These are explicit configuration values, with no startup preparation script,
automatic profiling or automatic rewriting of steps/data counts:

| Setting | Value |
| --- | --- |
| GPUs / FSDP mesh | 8 H100 80GB, HYBRID_SHARD 1 replica x 8 shards |
| LR / schedule / warmup / EMA | 1e-5 / constant / 2000 / 0.9999 |
| Optimizer updates / accumulation | 100000 / 1 |
| Expected / maximum / per-sample tokens | 40960 / 46080 / 16384 |
| Workers / prefetch per worker | 8 per rank / 2 |
| VAE image long-edge cap / short-edge target | 1024 / 512, stride 16 |
| Both paired and VQA SigLIP views | 980 / 378, stride 14, max_pixels 2007040 |
| VQA / T2I group sampling weights | 1 / 1; both mandatory |
| CE / VAE / semantic / G2U loss weights | 1 / 1 / 1 / 1 |
| Logging / saving | Every 10 / 10000 update indices, plus final checkpoint |

Data-size basis: the named full-reuse discussion and
`UMM_data_collection/configs/collect/full.yaml` budget 360K generation image
groups and 505K understanding image groups. The latter is not a VQA row count.
A read-only sample of the existing local inventories gives approximately 13.1
rows/image for GQA, 9.3 for CoSyn charts, 8.5 for documents, 9.1 for tables,
and one whole conversation/image for OneVision. Applying these rates to their
source quotas gives about 2.39M VQA rows before the unmeasured diagram/math
sources and conversion filtering. **2.5M is a planning estimate, not the actual
H100 export count.** Local measurements are in
`output/reciprocal/h100-recipe-review/local-expansion-estimate.json`.

The same local sample estimates about 2474 main-forward tokens per VQA row
after native resizing/tokenization, weighted by those source quotas. With
roughly 6K-9K tokens per joint-generation example and equal group weights,
each VQA/T2I pair costs about 8474-11474 tokens. The planning approximation is:

```
VQA rows/update ~= 8 * 40960 / (2474 + T2I_token_cost) = 28.6-38.7
updates for one 2.5M-row exposure epoch ~= 64652-87540
100000 updates ~= 2.86M-3.87M VQA exposures ~= 1.14-1.55 equivalent epochs
```

Thus the fixed budget is 100K updates. It includes margin for one equivalent
understanding epoch under these assumptions, not a guarantee of unique-row
coverage: native mandatory groups, overshoot, skipping and buffering affect
actual exposure. The T2I cost range is a planning assumption, not a measured
full-export average. If the actual VQA export differs materially, scale
`total_steps` from 100K by `actual_vqa_rows / 2500000` and check the observed
sample/worker-cycle logs. Equal sample-group weights do not mean equal token
or compute shares, since joint T2I samples are larger.
With 360K generation examples, the same approximately equal sample exposures
would repeat T2I data about 8-11 times while VQA receives 1.14-1.55 equivalent
epochs. This is a consequence of the confirmed 1:1 sampling weights and unequal
dataset sizes; it is not one epoch independently for each dataset.

A square joint T2I sample can contain 4096 VAE tokens plus 4900 SigLIP tokens
before caption/boundaries, fitting the 16384 sample limit for ordinary captions.
The larger view consumes packing budget automatically; it does not increase
the configured pack length. G2U adds up to 1225 visible image tokens per such
image to its extra backbone forward and reconstructs the full predictor grid.
40K/45K increases the former pack budget by 25%, while 1x8 sharding and native
activation checkpointing leave room for the auxiliary branch. The peak memory
of this full recipe has not yet been measured on H100.

[RecA's BAGEL settings](https://arxiv.org/html/2509.07295v3#A4) use 4e-5 and
1000 updates while freezing the understanding expert; its
[published data configuration](https://github.com/HorizonWind2004/reconstruction-alignment/blob/main/BAGEL/data/configs/example.yaml)
uses a 224-pixel SigLIP view. Those settings do not establish an epoch budget
for millions of VQA rows with a trainable understanding path and a 980-pixel
view. The 1e-5 choice is a conservative full-model starting point, below both
that RecA LR and the 2e-5 example in the
[BAGEL fine-tuning guide](https://github.com/ByteDance-Seed/Bagel/blob/main/TRAIN.md).
It is not an experimentally optimized LR. Schedule, optimizer and EMA defaults
refer to this repository's native training code, not every stage of the BAGEL paper.

H100-side values that cannot be established on this host:

- For the confirmed single-server/eight-GPU layout, use `nnodes=1`,
  `node_rank=0`, `nproc_per_node=8`, `master_addr=127.0.0.1`, and FSDP
  `num_replicate=1, num_shard=8`. Only `master_port` needs an available port
  (29508 by default); a server public/private IP is unnecessary. Torchrun assigns
  ranks and world size, and NCCL can select its local transport/topology.
- Set `BAGEL_MODEL_PATH`, `BAGEL_DATA_ROOT` and a new `BAGEL_RUN_DIR`.
- Read `bagel_dataset_info.json`: set T2I `num_used_data` from its actual
  `num_files` (704 is only the 360K/512-row-shard estimate), rounded up to a
  multiple of 64 if needed. Native T2I path repetition fills the small remainder
  without dropping whole files. Set VQA `num_used_data` to its actual
  `num_total_samples` (replace the 2500000 estimate). Native VQA floor division
  may omit at most 63 tail rows with this rank/worker layout.
- The conversion's absolute VQA image references must exist on that host;
  changing only `BAGEL_DATA_ROOT` does not relocate a separately mounted media
  pool. Keep the mount layout or reconvert with the converter's media-root option.
- The confirmed VQA/T2I sampling ratio is 1:1. Confirm the actual VQA row count
  against the 2.5M planning assumption before treating 100K steps as an epoch budget.
- Check available 80GB-class GPU memory, sufficient host RAM for native full
  model/EMA initialization, and output disk space. A full native FP32
  model+EMA+Adam checkpoint is about 218 GiB; retaining all ten configured saves
  needs roughly 2.13 TiB, excluding data and base weights. This is cumulative
  retention, not the minimum disk requirement for continuing training.

Wall time is not measured here. For 100K updates, **5 / 10 / 20 seconds per
update correspond to 139 / 278 / 556 hours** (about 5.8 / 11.6 / 23.1 days), plus
initialization and checkpoint I/O. These are scenarios, not H100 benchmark
claims; use steady-state native steps/sec after warmup/compilation to refine ETA.

The current architecture was counted without materializing the full model's
weights: 14,649,801,184 BAGEL+method parameters, of which 14,617,559,520 are
trainable and 32,241,664 are fixed position parameters. The separate frozen VAE
has 83,819,683 parameters. The language/MoT module accounts for 14,141,252,608
parameters; both expert paths must be stored. The 7B-MoT name does not mean that
the complete two-expert model contains only seven billion stored parameters.

The G2U prediction head has **24,641,408 parameters (0.168% of BAGEL+method)**:
input projection 3584->384 (1,376,640), ten width-384/head-12 Transformer blocks
(17,744,640), final LayerNorm (768), and output projection 384->14336 (5,519,360).
Its parameters alone occupy about 94 MiB in FP32 or 47 MiB in BF16. The wide
14336-channel output is not the Transformer's internal width. At a 980-square
SigLIP grid, one FP32 G2U teacher tensor is about 268 MiB per image; activation
memory can therefore matter even though the head's parameters are small.

Resource accounting for the native FP32 master weights/Adam/EMA configuration:

| Component | Aggregate size |
| --- | ---: |
| FP32 model weights | 54.57 GiB |
| FP32 trainable gradients | 54.45 GiB |
| Two FP32 Adam moments | 108.91 GiB |
| FP32 EMA weights | 54.57 GiB |
| Static training tensors above | 272.51 GiB, about 34.06 GiB/GPU over eight shards |
| One full resume checkpoint (no gradients) | 218.06 GiB |
| One BF16 model-only export | 27.29 GiB |

GPU figures exclude activations, mixed-precision copies, all-gather workspaces,
CUDA/allocator overhead and the separate VAE. These are tensor-size calculations,
not measured peak VRAM. Before FSDP wrapping, the current native entrypoint creates
a full FP32 model plus `deepcopy(model)` for EMA **on every rank**. The two copies
are about 109.15 GiB/rank, or 873.20 GiB for eight ranks on one host, before
loading/runtime overhead. This is an initialization implementation cost, not a
requirement for continuous 0.9-TiB CPU residency throughout training. Rank-zero
materialization/meta initialization could reduce it without shrinking the model;
this parameter-only change does not replace native initialization.

Each checkpoint stores raw weights, EMA, and Adam moments, so it is much larger
than inference weights. FSDP writes optimizer *shards*: the 108.91-GiB moment total
is not duplicated eight times. Keeping one or two complete checkpoints requires
about 218 or 436 GiB for those snapshots; retaining ten is what reaches 2.13 TiB.
The native code does not automatically prune old checkpoints, and this change
does not delete existing files or add retention scripts. Parameter accounting is
recorded locally in `output/reciprocal/h100-recipe-review/model-size-accounting.json`.

## Checkpoints and inference

Native checkpoint structure is restored:

```text
checkpoints/0000001/
  model.safetensors
  ema.safetensors
  optimizer.00000-of-00008.pt
  ...
  scheduler.pt
  data_status.pt
  reciprocal_config.json
```

The directory is a zero-based optimizer-step ID: `0000001` resumes at index 2.
`args.resume_from`, `auto_resume`, `resume_model_only` and `finetune_from_ema`
retain native meaning. Model-only loading can start a new optimizer run;
full optimizer restore needs a compatible native shard layout. Data progress
uses native per-rank/per-worker indices rather than replaying custom JSONL
loaders. No extra exact-RNG/buffer-resume guarantee is introduced.

Inference uses the base model config/tokenizer/VAE plus the native checkpoint:

```bash
PYTHONPATH=src python -m umm.cli.main infer \
  --config configs/inference/bagel_reciprocal_generation.yaml \
  --set inference.backbone_cfg.model_path="$BAGEL_MODEL_PATH" \
  --set inference.backbone_cfg.checkpoint_path="$BAGEL_RUN_DIR/checkpoints/0099999"
```

The default is `ema.safetensors`; `checkpoint_file: model.safetensors` selects
raw weights. Generation jointly samples both streams from noise, while VQA
uses complete images and the saved native VQA transform. The older experimental
DCP snapshots and earlier native reciprocal checkpoints used post-connector
denoising. Those checkpoints cannot directly resume the SigLIP-space objective
or use its sampler: the new semantic head has a different output width and the
flow state has changed meaning. Native checkpoints record
`method.semantic_space: siglip`; loading incompatible reciprocal metadata fails
explicitly. Original BAGEL checkpoints remain valid initial weights.

## Verification

The 2026-12-09 SigLIP-space revision passed 46 tests, including independent
encoder/connector gradient switches, pre-connector noise endpoints/velocity
targets, unchanged native logit-normal times and shift, and joint sampling with
different encoder/backbone widths. Four-rank FSDP tests cover empty-pair ranks,
activation checkpointing, EMA arithmetic and checkpoint restoration with the
connector frozen, and HYBRID_SHARD with the U2G connector trainable. A separate
four-rank case unfreezes SigLIP through the frozen connector.

The native trainer ran two updates and resumed for a third with a 48-channel
SigLIP and 64-channel backbone, using official example data, tokenizer and VAE.
SigLIP was frozen for U2G while the connector was trainable. The checkpoint
retained the independent switches and the 64-to-48 semantic head; EMA-based joint
generation and VQA inference passed. Logs are in
`output/reciprocal/siglip-noise-validation/`. This revision was GPU-tested with
small models; the full-weight measurements below are historical results from
the preceding post-connector objective, not a full-weight rerun of this change.

```bash
PYTHONPATH=src python -m pytest \
  src/umm/post_training/reciprocal/test_core.py \
  src/umm/post_training/reciprocal/BAGEL/test_reciprocal.py \
  src/umm/post_training/reciprocal/BAGEL/test_native_training.py \
  src/umm/post_training/reciprocal/BAGEL/test_portability.py -q
PYTHONPATH=src torchrun --standalone --nproc_per_node=4 -m \
  umm.post_training.reciprocal.BAGEL.train.smoke_distributed \
  --output output/reciprocal/native-empty-ranks
```

Validation on 2026-12-08: 34 tests passed. Disabled-method CE/MSE matched the
original BAGEL forward exactly on the tested packed inputs and random seed.
AST comparisons verify that native sampling/group/epoch functions and argument
dataclasses are unchanged; image transforms are byte-identical to the reference.
The four-GPU native trainer ran on small BAGEL weights with official tokenizer,
VAE and example parquet/VQA data, CE reweighting, accumulation and EMA. Native
safetensors/optimizer/data-status files were saved, automatic resume loaded them
at the correct next step, and EMA inference generated an image. A separate
four-rank test covered unequal packs, T2I-empty ranks, activation checkpointing,
EMA update arithmetic and native optimizer/data-status restoration. A
HYBRID_SHARD run also verified identical initialization across replica groups.
A relocated copy ran the native four-GPU trainer with all `umm` imports blocked.

These are small-model correctness/integration checks, not evidence of full-size
training convergence or an efficiency improvement over native BAGEL. Logs are
under `output/reciprocal/native-restore/` and `output/reciprocal/native-empty-ranks.log`.

For a full pretrained forward/backward diagnostic without allocating Adam/EMA:

```bash
BAGEL_EXAMPLE_DATA=output/reciprocal/bagel_example PYTHONPATH=src \
  torchrun --standalone --nproc_per_node=4 -m \
  umm.post_training.reciprocal.BAGEL.train.validate_pretrained \
  --model-path pretrained_models/BAGEL-7B-MoT \
  --dataset-config src/umm/post_training/reciprocal/BAGEL/data/configs/validation.yaml \
  --output output/reciprocal/full-gpu-validation/results.json
```

This uses native data packing, FSDP mixed precision and activation checkpointing,
with FP32 parameter/gradient shards. It checks the mixed CE/MSE/semantic backward
followed by accumulated G2U backward, then isolates generation and G2U gradients
to verify branch-local encoder freezing. Loading materializes full FP32 weights
only on rank zero before the native FSDP broadcast. The JSON explicitly records
zero optimizer updates: this diagnostic does not establish optimizer/resume
correctness or full training convergence. The validation data YAML lowers image
resolutions independently of the production recipe.

The full pretrained diagnostic passed on four RTX A6000 GPUs (PyTorch 2.5.1,
CUDA 12.4) with 14,658,519,904 parameters including the added heads. Across the
first mixed pack, globally averaged CE/image/semantic/G2U losses were
0.845629/0.752711/8.850203/0.267355; all checked gradients were finite.
Generation-only gradients were exactly zero for SigLIP and the connector.
Isolated G2U gradient norms were 0.009996 for SigLIP, 0.000667 for the connector,
0.013446 for the language layers and 0.142182 for predictor blocks. The predictor
targets had 14,336 channels (four 3,584-wide layer outputs), and the vision encoder
processed exactly the retained 25% of paired image patches in the G2U forward.
Peak allocated memory was 33.83 GiB per GPU; allocator reservation reached
46.63 GiB on the larger-memory cards. Logs/results are in
`output/reciprocal/full-gpu-validation/`.

The first run exposed a real SM86 FlexAttention backward failure: the default
128-dimensional-head kernel required 131,074 bytes of shared memory, exceeding
the device's 101,376-byte limit. Smaller backward tiles fix this case; a new
regression compares both output and gradients to FP32 dense attention. A100/H100
continue to use native defaults.

The native trainer was additionally exercised on a 3.47B-parameter checkpoint
retaining the first four pretrained language layers, the original 3,584 hidden
width, the complete SigLIP/VAE/tokenizer and the production-size predictor.
Four GPUs ran two AdamW/EMA updates with two microbatches per update, native
CE reweighting and official example data. After process exit, automatic resume
loaded `0000001`, continued at step index 2 with nonzero per-worker data offsets,
and saved `0000002` after the third update. The raw/EMA models, four optimizer
shards, scheduler and data-status files use the native checkpoint format.
Both checkpoints' four optimizer shards were audited: all moments were finite
FP32 tensors, and optimizer/scheduler counters advanced from 2 to 3. Representative
parameters from both experts, SigLIP, connector and the new heads changed after
resume; their saved EMA values matched the update formula. Data status advanced.
See `native-train.log`, `native-resume.log` and `native-checkpoint-audit.json` in
the validation output directory.

Full 14.66B native Adam/EMA training was not run on these four GPUs: FP32
parameters, gradients, two Adam moments and EMA alone require approximately
273 GiB before activations. This is a validation-resource estimate, not a
restriction in the trainer or a change to the eight-GPU production recipe.
