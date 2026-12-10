# Changes relative to native BAGEL

## Preserved training infrastructure

`data/dataset_base.py` is restored from native BAGEL. `PackedDataset.__iter__`,
`build_datasets` and `set_epoch` are unchanged, including weighted group sampling,
mandatory groups, overflow buffering and token-budget packing. Native image
transforms and model/data/training argument dataclasses are preserved.
`train/pretrain_unified_navit.py` retains the original packed CE/MSE loop,
CE reweighting option, AdamW/schedulers, EMA update, logging and data-status logic.
`train/fsdp_utils.py` retains native FSDP precision settings and checkpoint format.
At the user's request, pretrained initialization now streams from rank zero into
meta-constructed FSDP units, and checkpoint publication is atomic with latest-only
retention. These replace startup/retention behavior, not data sampling or objectives.

## Necessary method extensions

- T2I data adds a full-image ViT view immediately before the target VAE block.
  These tokens count towards the original packing budget. Two metadata fields
  identify image pairs and spatial grids; they do not implement another sampler.
- Native `Bagel.forward(**packed_data)` adds noised semantic tokens, generation
  expert routing, semantic velocity loss and stopped target capture. For the
  mixed encoder call, only paired generation SigLIP features are detached and
  corrupted before projection. The single mixed connector call can stop its
  parameter gradients for U2G rows while preserving VQA gradients and gradients
  to unfrozen SigLIP inputs. `freeze_generation_encoder` and
  `freeze_generation_connector` independently control the two U2G components.
  The semantic velocity head and sampler use SigLIP width; G2U targets remain
  selected backbone states. The existing full/noise mask modes implement the required
  block-causal direction without replacing native main-forward masking.
- Native Qwen2 captures selected VAE-token layer states. Only the G2U masked
  understanding forward runs separately. Zero-weight dummy G2U input on ranks
  without T2I pairs keeps FSDP collective order aligned.
- Predictor blocks join native FSDP/checkpoint wrapping. The standard EMA includes
  the new parameters and is used for inference; it is not a second G2U teacher.
  Module initialization is synchronized so newly initialized heads agree across
  HYBRID_SHARD replica groups even with native rank-dependent random seeds.
- The predictor is 1024-wide with 16 heads and 10 blocks. Its output still
  concatenates four 3584-wide VAE-token backbone layers.
- Pretrained modules materialize on GPU per FSDP unit; only rank zero maps the
  checkpoint. Missing reciprocal heads use deterministic name/seed initialization.
  Nonpersistent buffers are preserved, persistent buffers are restored, and both
  HYBRID_SHARD dimensions receive consistent states. EMA copies local shards when
  it shares the model source; independent EMA weights are restored on resume.
- `reciprocal_config.json` supplements native checkpoint files. Inference reads
  raw/EMA safetensors. The semantic space is recorded explicitly; old connector-space
  reciprocal checkpoints are incompatible with the changed objective and rejected.
- Checkpoints are written to hidden staging directories, fsynced, marked complete
  and atomically published before older recognized snapshots are pruned. Resume
  skips incomplete snapshots; legacy native snapshots are checked by file headers.
  Save failures are propagated across ranks before further checkpoint collectives.

## Small correctness fixes

DataLoader omits prefetch_factor when num_workers=0. Saves/logs occur only at
optimizer boundaries; final checkpoint numbering uses the last completed step
and one-step jobs save correctly. Automatic resume tolerates a nonexistent
checkpoint directory, and explicitly missing resume paths fail instead of silently
starting from scratch. Native data-status resume semantics are retained; no
claim of exact RNG/buffer reconstruction or cross-topology optimizer resharding
is made.

Full pretrained GPU validation exposed a PyTorch 2.5 FlexAttention backward
tile exceeding the RTX A6000 (SM86) shared-memory limit at head dimension 128.
Only this device/head combination uses smaller backward tiles. A100/H100 retain
native kernel defaults; attention masks, precision and loss definitions are
unchanged. A regression checks both outputs and gradients against dense attention.
