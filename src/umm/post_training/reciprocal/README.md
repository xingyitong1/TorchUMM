# Reciprocal: G2U + U2G

BAGEL is modified directly under `BAGEL/`. Its `Bagel` class owns the new heads
and task forwards, its Qwen2 decoder collects stopped intermediate features,
and its native training and inference files run the method. There is one BAGEL
implementation and no parallel `bagel/` wrapper or `ReciprocalBagel` subclass.

Only architecture-independent components live outside `BAGEL/`, for reuse by
future backbones:

```text
reciprocal/
├── config.py                    # Method hyperparameters and config loading
├── predictor.py                 # Masked prediction head and feature-grid alignment
├── attention.py                 # Packed block-causal masks
├── flow.py                      # Joint noise schedules and numerical integration
├── distributed.py               # Generic FSDP and sharded checkpoint helpers
├── pipeline.py                  # Backbone dispatch / torchrun launcher
└── BAGEL/
    ├── modeling/bagel/bagel.py   # Bagel: G2U, U2G, complete-image VQA
    ├── modeling/bagel/qwen2_navit.py  # Native layer-feature capture
    ├── modeling/loading.py      # BAGEL weights/config/tokenizer construction
    ├── data/dataset_base.py      # Image-caption and VQA data
    ├── data/data_utils.py        # Native patch/token packing
    ├── train/pretrain_unified_navit.py  # Reciprocal training loop
    ├── train/fsdp_utils.py       # BAGEL-specific wrapping policy
    ├── inferencer.py             # Joint denoising and VQA inference
    ├── gen.py                    # Inference CLI
    └── configs/                 # BAGEL training/inference recipes
```

G2U uses T2I pairs. A separate masked understanding forward predicts stopped
multi-layer generation features; only visible RGB patches enter SigLIP, and
VQA independently uses complete images. U2G jointly denoises SigLIP + connector
features and VAE latents with the order text → semantic tokens → image tokens.
SigLIP + connector are frozen only in the generation branch by default.

## Run in TorchUMM

```bash
PYTHONPATH=src python -m umm.cli.main train --config configs/posttrain/bagel_reciprocal.yaml
PYTHONPATH=src python -m umm.cli.main infer --config configs/inference/bagel_reciprocal_generation.yaml
```

## Standalone migration

Copy the entire `reciprocal/` directory, install the dependencies in
`BAGEL/requirements.txt` and a compatible FlashAttention build, and supply the
weights and data separately. No other TorchUMM application code is required.
The validated environment uses Python 3.11, torch 2.5.1/CUDA 12.4,
transformers 4.49.0 and FlashAttention 2.7.4.post1.

From the copied directory's parent, edit paths in the recipes and run:

```bash
torchrun --standalone --nproc_per_node=8 \
  reciprocal/BAGEL/train/pretrain_unified_navit.py \
  --config reciprocal/BAGEL/configs/reciprocal.yaml

python reciprocal/BAGEL/gen.py --config reciprocal/BAGEL/configs/generation.yaml
```

For multi-node training, replace `--standalone` with the usual torchrun topology
arguments. Direct script invocation takes topology from those arguments;
`train.torchrun` is used by the TorchUMM launcher. Relative model/data/output
paths resolve from the working directory.

BAGEL needs `ema.safetensors`, `ae.safetensors`, `llm_config.json`,
`vit_config.json` and tokenizer files. Generation JSONL contains `image` and
`caption`; VQA JSONL contains `image` and LLaVA-style `conversations`.

```bash
python -m reciprocal.BAGEL.data.prepare_example \
  --source /data/bagel_example/t2i --output /data/reciprocal
```

The method options include `freeze_generation_encoder`, `semantic_offset`,
`target_layers` (zero-based), predictor size, masking ratio and loss weights.
`training.resume_from` restores sharded training state. Existing reciprocal
checkpoints retain their parameter names and load into the modified `Bagel`.

```bash
python -m pytest reciprocal/test_core.py reciprocal/BAGEL/test_reciprocal.py \
  reciprocal/BAGEL/test_portability.py -q
torchrun --standalone --nproc_per_node=4 -m \
  reciprocal.BAGEL.train.smoke_distributed --backend flex --output output/smoke
```

Tests assert that G2U/U2G live in the native `Bagel` class and that a relocated
copy works with all `umm` imports blocked. Detailed algorithm and validation
notes are in TorchUMM's `docs/post-training-reciprocal.md`.
