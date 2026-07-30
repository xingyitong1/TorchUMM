# OmniGen2 Joint SFT

TorchUMM's OmniGen2 SFT jointly trains the diffusion transformer for image
generation/editing and the Qwen2.5-VL MLLM for visual understanding. It uses
two data schemas in separate homogeneous batches.

## Data

Generation and editing use OmniGen2's official schema. `input_images` is
optional for text-to-image generation and contains one or more reference/input
images for editing or in-context generation.

```json
{"task_type":"t2i","instruction":"A red fox in snow","output_image":"targets/fox.png"}
{"task_type":"edit","instruction":"Make the sky purple","input_images":["sources/scene.png"],"output_image":"targets/scene.png"}
```

Visual understanding uses a LLaVA-style record. One user question and one
assistant answer are required; `image` can be a string or a list of strings.

```json
{"id":"vqa-1","image":"vqa/chart.png","conversations":[{"from":"human","value":"<image>\\nWhat is the largest bar?"},{"from":"gpt","value":"The blue bar is the largest."}]}
```

Declare both JSONL files in a data YAML such as
[omnigen2_joint_sft_example.yaml](/Users/xingyitong/代码/TorchUMM/configs/posttrain/data/omnigen2_joint_sft_example.yaml).
`weight` controls the batch-level mix between the two source kinds.

## Training

Install the official OmniGen2 dependencies in a CUDA environment, set the
paths used by [omnigen2_sft.yaml](/Users/xingyitong/代码/TorchUMM/configs/posttrain/omnigen2_sft.yaml), then run:

```bash
PYTHONPATH=src python -m umm.cli.main train --config configs/posttrain/omnigen2_sft.yaml
```

The default is full-parameter joint SFT. Setting `optimization.lora: true`
uses OmniGen2's official transformer LoRA implementation; it deliberately
rejects VQA data because the official LoRA recipe does not train the Qwen MLLM.
`model.processor_path` must be the base model's `mllm_processor/` directory:
it is the full Qwen2.5-VL processor required to build `pixel_values` and
`image_grid_thw` for VQA.

## Artifacts and inference

Each export creates:

```text
<output_dir>/exports/step-N/
├── transformer/
├── text_encoder/
└── manifest.json
```

Pass the base model as `model_path` and these two component directories as
`transformer_path` and `text_encoder_path`. The ready-to-copy configuration is
[omnigen2_posttrain_overlay.yaml](/Users/xingyitong/代码/TorchUMM/configs/inference/omnigen2_posttrain_overlay.yaml).

For an official LoRA export, use `transformer_lora_path` instead of
`transformer_path`; no `text_encoder_path` is produced.

`checkpoint-N/` directories are Accelerate resume states, not inference
checkpoints. Use `exports/step-N/` for TorchUMM inference. Component overlays
must use a single-device `device_map` such as `cuda:0`; `balanced` dispatch is
not compatible with replacing already-dispatched modules.
