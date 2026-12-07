# Post-Training Methods

TorchUMM supports multiple post-training strategies for fine-tuning multimodal
models. All methods are configured via YAML files and launched through the CLI.

---

## Supported Methods

| Method | Description | Config |
| :--- | :--- | :--- |
| **SFT** | Supervised fine-tuning on task-specific data | `configs/posttrain/bagel_sft.yaml` |
| **[Reciprocal BAGEL](post-training-reciprocal.md)** | G2U masked feature prediction, U2G joint semantic/image denoising, and full-image VQA | `configs/posttrain/bagel_reciprocal.yaml` |
| **OmniGen2 joint SFT** | Full SFT for generation, editing, and visual understanding; official transformer-only LoRA is optional | `configs/posttrain/omnigen2_sft.yaml` |
| **OpenUni SFT** | Official OpenUni MMEngine SFT with unified TorchUMM launch/config | `configs/posttrain/openuni_sft.yaml` |
| **Scale-RAE Phase-3 SFT** | GPU FSDP full SFT after official Stage 2 for generation and visual understanding | `configs/posttrain/scale_rae_sft.yaml` |
| **IRG** | Interleaved Reasoning Generation — 2-stage curriculum training | `configs/posttrain/irg_stage1.yaml` / `irg_stage2.yaml` |
| **recA** | Reconstruction Alignment — trains generation with alignment signal | `configs/posttrain/recA.yaml` |
| **UniCot** | Unified Chain-of-Thought training using LoRA | `configs/posttrain/unicot.yaml` |

!!! note "LoRA"
    LoRA is used **internally** by UniCot (lora_rank=256, lora_alpha=512) and is not a standalone training method.

---

## Usage

### CLI

```bash
# SFT on Bagel
PYTHONPATH=src python -m umm.cli.main train \
    --config configs/posttrain/bagel_sft.yaml

# Joint SFT on OmniGen2
PYTHONPATH=src python -m umm.cli.main train \
    --config configs/posttrain/omnigen2_sft.yaml

# SFT on OpenUni
PYTHONPATH=src python -m umm.cli.main train \
    --config configs/posttrain/openuni_sft.yaml

# Phase-3 SFT on Scale-RAE
PYTHONPATH=src python -m umm.cli.main train \
    --config configs/posttrain/scale_rae_sft.yaml

# IRG Stage 1
PYTHONPATH=src python -m umm.cli.main train \
    --config configs/posttrain/irg_stage1.yaml

# IRG Stage 2
PYTHONPATH=src python -m umm.cli.main train \
    --config configs/posttrain/irg_stage2.yaml

# recA
PYTHONPATH=src python -m umm.cli.main train \
    --config configs/posttrain/recA.yaml

# UniCot (LoRA-based)
PYTHONPATH=src python -m umm.cli.main train \
    --config configs/posttrain/unicot.yaml
```

### Config Structure

Post-training configs follow this structure:

```yaml
train:
  pipeline: bagel          # selects the training pipeline
  cwd: src/umm/post_training/sft/bagel
  torchrun:
    nnodes: 1
    nproc_per_node: 4      # number of GPUs
  script: train/pretrain_unified_navit.py
  env:
    PYTHONPATH: .
  args:
    model_path: /model_cache/bagel/BAGEL-7B-MoT
    lr: 2e-5
    save_every: 1000
    results_dir: /checkpoints/bagel_sft
```

Key fields:

| Field | Description |
| :--- | :--- |
| `pipeline` | Selects the training dispatcher (`bagel`, `omnigen2_sft`, `openuni_sft`, `scale_rae_sft`, `recA`, `unicot`, `irg`) |
| `cwd` | Working directory for the training script |
| `torchrun` | Multi-GPU launch params (`nnodes`, `nproc_per_node`) |
| `script` | Training script path (relative to `cwd`) |
| `env` | Environment variables (e.g., `PYTHONPATH`) |
| `args` | Training hyperparameters forwarded as CLI flags |

---

## Pipeline Dispatch Logic

The CLI routes to the correct training pipeline based on the `pipeline` field:

| `pipeline` value | Handler |
| :--- | :--- |
| `bagel` | `umm.post_training.sft.bagel.pipeline.run_bagel_train` |
| `reciprocal` | `umm.post_training.reciprocal.pipeline.run_reciprocal_train` |
| `omnigen2_sft` | `umm.post_training.sft.omnigen2.pipeline.run_omnigen2_sft_train` |
| `openuni_sft` | `umm.post_training.sft.openuni.pipeline.run_openuni_sft_train` |
| `scale_rae_sft` | `umm.post_training.sft.scale_rae.pipeline.run_scale_rae_sft_train` |
| `recA` | `umm.post_training.recA.pipeline.run_reca_train` |
| `unicot` | `umm.post_training.unicot.pipeline.run_unicot_train` |
| `irg` | `umm.post_training.IRG.pipeline.run_irg_train` |

Each pipeline translates the config dict into the appropriate `torchrun`,
`accelerate`, or `python` subprocess.

For OmniGen2's data schemas, artifact layout, and inference overlay, see
[OmniGen2 Joint SFT](post-training-omnigen2.md).
For OpenUni's official SFT launcher, dataset schema, and model variants, see
[OpenUni SFT](post-training-openuni.md).
For Scale-RAE's GPU FSDP implementation and data schema, see
[Scale-RAE Phase-3 SFT](post-training-scale-rae.md).

---

## Cloud Post-Training

For cloud GPU execution via Modal:

```bash
modal run modal/train.py --config bagel_sft
```

See the [Cloud (Modal)](cloud.md) page for setup and additional details.
