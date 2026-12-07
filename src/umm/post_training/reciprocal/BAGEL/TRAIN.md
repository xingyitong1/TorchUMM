# Reciprocal BAGEL training

The native `train/pretrain_unified_navit.py` entry point trains G2U, U2G and
complete-image VQA. From the parent of `reciprocal/`:

```bash
torchrun --standalone --nproc_per_node=8 \
  reciprocal/BAGEL/train/pretrain_unified_navit.py \
  --config reciprocal/BAGEL/configs/reciprocal.yaml
```

Edit paths and hyperparameters in that YAML. In TorchUMM use
`umm train --config configs/posttrain/bagel_reciprocal.yaml`. Multi-node launch
uses normal torchrun options; there is no four/eight-GPU limit.

Install `BAGEL/requirements.txt` and matching FlashAttention. Supply native
BAGEL weights, image-caption JSONL and BAGEL/LLaVA VQA JSONL. Use
`python -m reciprocal.BAGEL.data.prepare_example` to convert official T2I data.
See [../README.md](../README.md) for the exact inputs and migration layout.

Generation is followed by a separate G2U forward on the same T2I images. VQA
uses complete images independently. The trainer uses BF16 computation, FSDP,
activation checkpointing, global per-microbatch token normalization and sharded
checkpoints. `training.resume_from` restores completed checkpoints.
