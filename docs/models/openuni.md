# OpenUni

OpenUni combines an InternVL3 language/vision model with a SANA diffusion
decoder for text-to-image generation and image-conditioned generation.

- **Original repository:** <https://github.com/wusize/OpenUni>
- **Backbone key:** `openuni`
- **Variants:** OpenUni-B-512, OpenUni-L-512, OpenUni-L-1024
- **Capabilities:** Generation, image editing, InternVL3 image understanding

## Dependencies

TorchUMM imports the official repository at runtime. Install its dependencies
(`mmengine`, `xtuner`, `transformers`, `torch`, `flash_attn`, and the matching
Diffusers/PEFT stack) in the environment used for inference.

Download a checkpoint from the official `wusize/openuni` model repository and
set the two paths used by the example configs:

```bash
export OPENUNI_ROOT=/path/to/OpenUni
export OPENUNI_CHECKPOINT=$OPENUNI_ROOT/checkpoints/openuni_b_internvl3_1b_sana_0_6b_512_hf_blip3o60k.pth
```

## Inference

```bash
PYTHONPATH=src python -m umm.cli.main infer \
  --config configs/inference/openuni_generation.yaml
```

The example uses OpenUni-B-512. To use another official variant, change both
`inference.backbone_cfg.config_path` and `checkpoint_path` to the matching
model config and `.pth` file. Image editing uses the official OpenUni
image-to-image conditioning path. Understanding is implemented for the
InternVL3 variants and bypasses the upstream debug breakpoint in `chat()`.

## Evaluation

The following configurations target benchmarks whose samples contain one
image per understanding question. They use OpenUni-B-512 with the InternVL3
understanding path:

| Benchmark | Configuration |
| --- | --- |
| MME | `configs/eval/mme/mme_openuni.yaml` |
| MMBench | `configs/eval/mmbench/mmbench_openuni.yaml` |
| MM-Vet | `configs/eval/mmvet/mmvet_openuni.yaml` |
| MMStar | `configs/eval/mmstar/mmstar_openuni.yaml` |
| MathVista testmini | `configs/eval/mathvista/mathvista_openuni.yaml` |

For example:

```bash
PYTHONPATH=src python -m umm.cli.main eval \
  --config configs/eval/mme/mme_openuni.yaml
```

```bash
PYTHONPATH=src python -m umm.cli.main eval \
  --config configs/eval/geneval/geneval_openuni.yaml

PYTHONPATH=src python -m umm.cli.main eval \
  --config configs/eval/dpg_bench/dpg_bench_openuni.yaml

PYTHONPATH=src python -m umm.cli.main eval \
  --config configs/eval/wise/wise_openuni.yaml
```

These configs reuse TorchUMM's existing generation and scoring runners. The
external benchmark data and scoring environments are still required.

## SFT

OpenUni SFT is available through the unified post-training CLI. See
[OpenUni SFT](../post-training-openuni.md) for dataset preparation, variant
selection, and checkpoint output details.
