# Reciprocal BAGEL inference and evaluation

Run the native inference entry point with a trained reciprocal checkpoint:

```bash
python reciprocal/BAGEL/gen.py --config reciprocal/BAGEL/configs/generation.yaml
```

Set `inference.backbone_cfg.model_path` to the base model files and
`checkpoint_path` to a native training checkpoint directory containing `reciprocal_config.json`.
EMA weights are used by default; set `checkpoint_file: model.safetensors` for
raw weights. Native zero-based step IDs are preserved. Generation jointly denoises
semantic and VAE tokens from independent noise. For VQA, set request task to
`understanding`, supply `images` and `prompt`, and use
`params.max_think_token_n` to control output length.

In TorchUMM, use backbone `bagel_reciprocal` and the provided configs:

- `configs/inference/bagel_reciprocal_generation.yaml`
- `configs/eval/geneval/geneval_bagel_reciprocal_generate.yaml`
- `configs/eval/mmmu/mmmu_bagel_reciprocal.yaml`

The outer TorchUMM adapter only exports this tree's `InterleaveInferencer`.
Editing is not part of the current reciprocal training recipe.
