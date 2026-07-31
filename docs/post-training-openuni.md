# OpenUni SFT

TorchUMM exposes OpenUni's official MMEngine/XTuner fine-tuning entry point as
the `openuni_sft` training pipeline. The model loss, dataset implementation,
latent format, and checkpoint format remain the official OpenUni versions.
TorchUMM supplies the unified YAML configuration and multi-GPU launcher.

## Requirements

Set up the external OpenUni repository and its dependencies first:

```bash
export OPENUNI_ROOT=/Users/xingyitong/代码/OpenUni
export OPENUNI_CHECKPOINT=$OPENUNI_ROOT/checkpoints/openuni_b_internvl3_1b_sana_0_6b_512_hf_blip3o60k.pth
export UMM_OUTPUTS=/path/to/outputs
```

The base InternVL/SANA checkpoints referenced by the selected OpenUni model
config are also downloaded by Hugging Face. OpenUni's fine-tuning configs use
precomputed DC-AE latents. Prepare the dataset and latent directory according
to the official OpenUni dataset guide before training.

## Run

```bash
PYTHONPATH=src python -m umm.cli.main train \
  --config configs/posttrain/openuni_sft.yaml
```

The default config trains OpenUni-B-512 on the official BLIP3o-60k layout. It
uses full SFT for the trainable OpenUni components and keeps the InternVL
language model frozen, matching the official fine-tuning config.

This integration follows the official text-to-image fine-tuning path. The
upstream OpenUni repository currently labels image-to-image training as under
development and does not provide a VQA SFT configuration; TorchUMM does not
silently substitute a different loss for those tasks.

## Model variants

Change these three fields together:

| Variant | `config_path` | checkpoint suffix | latent directory |
| --- | --- | --- | --- |
| B-512 | `configs/finetune/openuni_l_internvl3_1b_sana_0_6b_512_hf_blip3o60k.py` | `..._b_internvl3_1b_sana_0_6b_512_hf_blip3o60k.pth` | `raw_dc32_512` |
| L-512 | `configs/finetune/openuni_l_internvl3_2b_sana_1_6b_512_hf_blip3o60k.py` | `..._l_internvl3_2b_sana_1_6b_512_hf_blip3o60k.pth` | `raw_dc32_512` |
| L-1024 | `configs/finetune/openuni_l_internvl3_2b_sana_1_6b_1024_hf_blip3o60k.py` | `..._l_internvl3_2b_sana_1_6b_1024_hf_blip3o60k.pth` | `raw_dc32_1024` |

The first B-512 config name is inherited from the upstream repository, where
the `internvl3_1b` fine-tuning config is named with an `l` prefix.

## Data and outputs

The official dataset config expects a JSON list whose rows contain `image` and
`annotation`. `cap_folder` contains the annotation JSON files, and
`image_latents_folder` contains one `.pt` latent file per image. You can point
these fields at another dataset with the same official schema.

Training writes official MMEngine checkpoints such as
`output_dir/iter_10000.pth`. The resulting checkpoint can be passed to the
existing OpenUni inference config as `backbone_cfg.checkpoint_path`, together
with the same model `config_path`.

## Official overrides

Any option not exposed by the wrapper can be passed through unchanged:

```yaml
  cfg_options:
    model.num_queries: 256
    model.freeze_lmm: true
```

These values are appended to OpenUni's `scripts/train.py --cfg-options`
arguments and override the built-in convenience fields.
