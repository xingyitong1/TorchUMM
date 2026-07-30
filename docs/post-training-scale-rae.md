# Scale-RAE Phase-3 SFT on GPUs

TorchUMM adds a GPU-native Phase-3 SFT stage after Scale-RAE's official Stage
2. It reuses the official model implementation and Stage-2 checkpoint format,
but replaces its TPU/XLA-only trainer with native PyTorch FSDP.

The Phase-3 objective jointly supports image generation and visual
understanding. The vision encoder remains frozen; the language model,
multimodal projector, latent queries, and diffusion head are fully tuned.
Scale-RAE does not expose native image editing, so editing data is rejected.

## Setup

Install the official Scale-RAE dependencies in a GPU environment compatible
with its pinned `transformers==4.37.0` / `tokenizers==0.15.0`, then point
TorchUMM at its source checkout:

```bash
pip install -e /Users/xingyitong/代码/Scale-RAE
export SCALE_RAE_ROOT=/Users/xingyitong/代码/Scale-RAE
export SCALE_RAE_STAGE2_MODEL_PATH=/path/to/stage2-model
export SCALE_RAE_SFT_DATA=/path/to/phase3.jsonl
export SCALE_RAE_IMAGE_FOLDER=/path/to/images
export UMM_OUTPUTS=/path/to/outputs
```

`SCALE_RAE_STAGE2_MODEL_PATH` may be a standard HuggingFace model directory
(including the published Stage-2 checkpoint), a Hub ID, or an official TPU
artifact directory containing `model.pth.zstd`. Loading the latter additionally
requires the Python `zstandard` package.

Run the included configuration with one process per GPU:

```bash
PYTHONPATH=src python -m umm.cli.main train \
  --config configs/posttrain/scale_rae_sft.yaml
```

The default launch uses native PyTorch FSDP `FULL_SHARD`, bf16, transformer
activation checkpointing, and four local GPU processes. Change
`distributed.nproc_per_node` to the actual GPU count. This is the closest GPU
equivalent to Scale-RAE's official FSDP-style parallelism without inheriting
its TPU/XLA-specific checkpoint code.

## Data

Rows use the official `image + conversations` JSONL shape. Both `from/value`
and `role/content` turn names are accepted.

Generation stores the target image in `image` and puts exactly one `<image>`
in the assistant answer:

```json
{"image":"targets/cat.png","conversations":[{"from":"human","value":"Generate a studio photo of an orange cat."},{"from":"gpt","value":"Here you go:\n<image>"}]}
```

Visual understanding stores the input image in `image`; its assistant answer
is ordinary text. `<image>` may be written in the user prompt or is inserted
automatically:

```json
{"image":"vqa/chart.png","conversations":[{"from":"human","value":"<image>\nWhich bar is tallest?"},{"from":"gpt","value":"The blue bar is tallest."}]}
```

When the selected Stage-2 model has `mm_use_im_start_end: true` (the official
recipe does), the trainer automatically expands each `<image>` to
`<im_start><image><im_end>`, matching the official Stage-2 preprocessing.

For one JSONL, use `data.data_path` and `data.image_folder`. To mix datasets,
replace those fields with `data.sources`; `weight` controls the probability of
sampling a row from each source for every epoch:

```yaml
data:
  sources:
    - data_path: /data/generation.jsonl
      image_folder: /data/images
      weight: 2.0
    - data_path: /data/vqa.jsonl
      image_folder: /data/images
      weight: 1.0
  samples_per_epoch: 100000
  max_length: 1024
```

The first version supports one image per row. A generation row cannot also
contain a user `<image>`; that would be an editing task, which Scale-RAE's
inference adapter does not implement.

## Checkpoints and inference

Training snapshots and inference artifacts are intentionally separate:

```text
<output_dir>/
├── checkpoints/step-00000500/rank-00000.pt  # FSDP resume state
└── exports/step-00000500/                   # complete HF model for inference
```

Resume with the same number of GPUs using `optimization.resume_from: latest`
or a `checkpoints/step-N` path. For inference, pass an `exports/step-N`
directory as the existing adapter's `model_path`; see
`configs/inference/scale_rae_posttrain.yaml`.
