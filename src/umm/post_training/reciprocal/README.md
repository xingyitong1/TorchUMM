# Reciprocal: G2U + U2G

This directory is self-contained application code. Copy the entire `reciprocal/`
directory to migrate it; no TorchUMM installation, other backbone source tree,
or other post-training method is required. Install the Python/CUDA dependencies
and supply the pretrained weights and datasets separately.

```text
reciprocal/
├── BAGEL/                  # Complete local BAGEL source, assets and licenses
│   ├── modeling/           # Qwen2 MoT, SigLIP, VAE; native edits happen here
│   ├── data/
│   ├── train/              # Original BAGEL training code, retained for reference
│   └── RECIPROCAL_CHANGES.md
├── bagel/                  # Reciprocal BAGEL implementation and entry points
│   ├── model.py            # G2U, U2G and complete-image VQA forwards
│   ├── train.py            # FSDP reciprocal trainer
│   ├── infer.py            # Standalone inference CLI
│   └── adapter.py          # Generation/VQA API, also exposed to TorchUMM
├── configs/                # Standalone example recipes
├── attention.py
├── predictor.py
├── flow.py
└── distributed.py
```

G2U uses T2I pairs: a separate masked understanding forward predicts stopped
multi-layer generator features. Only visible RGB patches enter SigLIP; the
predictor restores missing positions. VQA uses complete images independently.
U2G jointly denoises SigLIP + connector features and VAE latents with the order
text → semantic tokens → image tokens. The generation branch alone freezes
SigLIP + connector by default. There is no REPA alignment objective.

## Standalone use

The validated environment uses Python 3.11, torch 2.5.1/CUDA 12.4,
torchvision 0.20.1, transformers 4.49.0 and FlashAttention 2.7.4.post1.
Install a FlashAttention build matching torch/CUDA/ABI and the packages in
`bagel/requirements.txt`.

From the parent of the copied directory, edit `model_path`, data paths and
output paths in the bundled recipes, then run:

```bash
torchrun --standalone --nproc_per_node=8 \
  reciprocal/bagel/train.py --config reciprocal/configs/bagel.yaml

python reciprocal/bagel/infer.py \
  --config reciprocal/configs/generation.yaml
```

Model/data/output paths are relative to the working directory unless absolute.
Direct torchrun invocation takes its process topology from torchrun flags;
`train.torchrun` is used by the TorchUMM launcher. For multi-node runs, replace
`--standalone` with the usual `--nnodes`, `--node_rank`, `--master_addr` and
`--master_port` options. No GPU-count cap is imposed.

Pretrained BAGEL needs `ema.safetensors`, `ae.safetensors`, `llm_config.json`,
`vit_config.json` and tokenizer files. Keep these base files accessible when
loading a trained checkpoint. Generation JSONL has `image` and `caption`;
understanding JSONL uses BAGEL/LLaVA `image` and `conversations` fields.
The original BAGEL examples can be converted with:

```bash
python -m reciprocal.bagel.prepare_example --source /data/bagel_example/t2i \
  --output /data/reciprocal
```

`method.freeze_generation_encoder` controls the freeze ablation;
`method.semantic_offset: 0` is synchronous and a positive offset enables
semantic-first denoising. `method.target_layers` uses zero-based decoder block
outputs. `training.resume_from` restores the sharded model, optimizer, scheduler
and available per-rank data/RNG state.

```bash
python -m pytest reciprocal/test_core.py reciprocal/bagel/test_model.py \
  reciprocal/bagel/test_portability.py -q
torchrun --standalone --nproc_per_node=4 -m reciprocal.bagel.smoke_distributed \
  --backend flex --output output/reciprocal-smoke
```

TorchUMM's `reciprocal` training route and `bagel_reciprocal` backbone remain
available. Its outer backbone adapter only re-exports the implementation here.
Detailed framework documentation lives in `docs/post-training-reciprocal.md`.

Relocation is tested by copying this directory outside the repository and
rejecting every `umm` import. The standalone four-GPU trainer and inference
entry point have also been exercised there with small BAGEL weights, the
official VAE/tokenizer, example data and an existing checkpoint.
