# BAGEL with reciprocal post-training

This is the active BAGEL implementation for G2U/U2G, modified directly in the
native source files. There is no second BAGEL implementation outside this tree.
The parent directory contains reusable method components.

- `modeling/bagel/bagel.py`: prediction/semantic heads and the three task forwards.
- `modeling/bagel/qwen2_navit.py`: stopped VAE-token feature capture in the decoder loop.
- `data/dataset_base.py` and `data/data_utils.py`: data and packed sequences.
- `train/pretrain_unified_navit.py`: distributed reciprocal training.
- `inferencer.py` and `gen.py`: joint generation and cached VQA inference.

See [../README.md](../README.md) for the architecture, dependencies and migration
commands, [TRAIN.md](TRAIN.md) for training and [EVAL.md](EVAL.md) for inference.
The source retains its original license and copyright notices. Historical
upstream demo/evaluation assets are retained; the entry points above and the
TorchUMM adapter are the maintained interfaces for reciprocal checkpoints.

Training now reuses the native BAGEL data/loop/FSDP/EMA/checkpoint framework.
See [RECIPROCAL_CHANGES.md](RECIPROCAL_CHANGES.md) for the minimal extensions.
