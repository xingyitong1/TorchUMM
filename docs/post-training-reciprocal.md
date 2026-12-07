# Reciprocal post-training (BAGEL)

`pipeline: reciprocal` implements G2U masked feature prediction and U2G joint
semantic/image flow matching by modifying BAGEL directly. There is one BAGEL
implementation, under `src/umm/post_training/reciprocal/BAGEL/`:

- `modeling/bagel/bagel.py`: the native `Bagel` class owns heads and task forwards.
- `modeling/bagel/qwen2_navit.py`: native decoder-loop feature capture.
- `train/pretrain_unified_navit.py`: the active reciprocal training loop.
- `data/dataset_base.py` / `data/data_utils.py`: data and sequence packing.
- `inferencer.py` / `gen.py`: joint denoising, VQA and the inference CLI.

The parallel lowercase `bagel/` wrapper and `ReciprocalBagel` subclass are
removed. Only reusable method components (predictor, flow, masks, configuration,
distributed utilities and dispatch) live outside `BAGEL/`.

For migration, copy `reciprocal/` as a whole and follow its
[standalone README](../src/umm/post_training/reciprocal/README.md). BAGEL recipes
are under `BAGEL/configs/`; runtime application code does not depend on TorchUMM
or another BAGEL source tree. Dependencies, weights and data are external inputs.

## Training contract

Each update uses two datasets and three separately backpropagated branches:

1. **Generation / U2G.** On an image-caption pair, compute clean semantic tokens
   with the shared SigLIP + connector and image latents with the frozen VAE.
   Add independent Gaussian noise to both representations. Pack
   `[caption, semantic tokens, VAE tokens]`, including BAGEL's native boundary
   tokens. Both noisy visual streams use the generation expert; text and
   boundary tokens use the understanding expert. Two heads predict flow
   velocities. SigLIP + connector are detached **only in this branch** by default.
2. **G2U.** Reuse the generation branch's stopped VAE-position hidden states from
   blocks `[5, 12, 19, 26]` (zero-based). Make an **additional** understanding
   forward on the **same T2I image**, selecting visible RGB patches **before
   SigLIP**. The visible tokens pass through SigLIP, connector and BAGEL's
   understanding expert. No caption, timestep, reference noise or clean hidden
   patches enter this understanding forward. The prediction head restores the
   full grid and uses timestep embeddings at missing positions. Smooth L1
   supervision applies only to masked positions. G2U updates the understanding
   path and predictor, with no gradient through the generator targets.
3. **VQA.** Independently pack complete images followed by question/answer turns.
   Compute native next-token cross entropy on answer tokens and EOS. No image
   masking is applied to this branch.

The total objective is

```
L = image_loss_weight * L_image_flow
  + semantic_loss_weight * L_semantic_flow
  + g2u_loss_weight * L_masked_features
  + ce_loss_weight * L_answer_tokens
```

There is **no U2G REPA/cosine alignment loss**. Semantic flow predicts the
SigLIP + connector output (BAGEL hidden width, 3584 for the released model),
before adding spatial or temporal embeddings. The semantic velocity target is
stopped even when encoder freezing is disabled; that ablation propagates the
generation gradient through the noised semantic input.

### Attention and geometry

Within each image block attention is bidirectional. Across blocks it is causal:

| Query | Text keys | Semantic keys | VAE keys |
| --- | --- | --- | --- |
| Text | Causal | No | No |
| Semantic | Yes | Yes | No |
| VAE | Yes | Yes | Yes |

Different samples in a pack are isolated. FlexAttention uses sparse block masks
and at most 127 isolated padding tokens for BAGEL's tile alignment. `sdpa` is a
dense diagnostic backend. SigLIP retains native packed FlashAttention.

Both image views cover the same full image, resized with preserved aspect ratio
and their native strides (14 for SigLIP, 16 for patchified VAE). Bilinear
interpolation maps each stopped generator feature grid to the SigLIP grid;
each layer's target is then channel-normalized and the layer targets concatenated.
This explicit grid mapping is an adaptation needed for BAGEL's two encoders.

### Predictor and noise schedule

The default predictor follows [RepFlow, Appendix C.2](https://arxiv.org/html/2609.33217v1#A3.SS2):
75% patch masking, width 384, 10 Transformer blocks, 12 heads, sinusoidal spatial
and timestep embeddings, and masked-position Smooth L1 (`beta=1`). These are
configurable starting values, not validated optimal BAGEL hyperparameters.

We retain BAGEL's time convention:

```
x_t = (1-t) * x_clean + t * noise
v_target = noise - x_clean
t=0: clean; t=1: Gaussian noise
```

`semantic_offset: 0` uses a shared time and independent noise, following the joint
denoising idea in [REG, Section 3.2](https://arxiv.org/html/2507.01467v2#S3.SS2).
`semantic_offset: delta` uses the semantic-first three-phase trajectory from
[SFD, Section 3.3](https://arxiv.org/html/2512.04926v1#S3.SS3), reversed into BAGEL's
time convention. For progress `u` in `[0,1]`:

```
r = (1 + delta) * u
t_semantic = clamp(r - delta, 0, 1)
t_image = clamp(r, 0, 1)
```

An optional BAGEL timestep shift applies to both times. Use `uniform` sampling
to match SFD's extended-interval recipe; `logit_normal` is the synchronous BAGEL
starting recipe. In the asynchronous ablation, the predictor receives both
times. Sampling integrates each stream with its **own time difference**, so held
streams do not move. Euler and Heun are implemented. Only the noise trajectory
is borrowed from SFD; no SemVAE or REPA term is introduced.

## Environment and example data

Use the native BAGEL dependency versions. A tested combination is Python 3.11,
PyTorch 2.5.1/CUDA 12.4, torchvision 0.20.1, transformers 4.49.0,
FlashAttention 2.7.4.post1 and accelerate 1.2.1. Install the extra requirements
from `src/umm/post_training/reciprocal/BAGEL/requirements.txt`; FlashAttention
must match the installed torch, CUDA and C++ ABI.

Download `ByteDance-Seed/BAGEL-7B-MoT` into
`pretrained_models/BAGEL-7B-MoT`, including `ema.safetensors`, `ae.safetensors`,
the two native config JSON files and tokenizer files.

Download and unpack the [official BAGEL examples](https://lf3-static.bytednsdoc.com/obj/eden-cn/nuhojubrps/bagel_example.zip)
under `output/reciprocal/`, then convert the T2I examples:

```bash
PYTHONPATH=src python -m umm.post_training.reciprocal.BAGEL.data.prepare_example \
  --source output/reciprocal/bagel_example/t2i \
  --output output/reciprocal/data
```

The VQA loader accepts BAGEL's original LLaVA JSONL directly. Custom generation
JSONL records have `image` and `caption` fields. VQA records have `image` (a path
or a list of paths) and `conversations` containing `from: human/gpt/system` and
`value`. Paths resolve relative to the manifest or the configured image root.
The first version trains text-to-image and image VQA; video and image editing
require their own data/conditioning definition.

## Launch and ablations

```bash
PYTHONPATH=src python -m umm.cli.main train \
  --config configs/posttrain/bagel_reciprocal.yaml
```

The example config targets eight GPUs. Use `train.torchrun.nnodes`, `node_rank`,
`nproc_per_node`, `master_addr` and `master_port` for multi-node jobs. There is no
four/eight-GPU limit. FULL_SHARD uses all ranks; `training.shard_size` selects
HYBRID_SHARD, e.g. 8 shards per node with replicas across nodes.

FP32 parameters/optimizer states and BF16 computation are the default. For a
short four-A6000 memory check, BF16 parameters/optimizer states can be selected
explicitly without changing the method or production defaults:

```bash
PYTHONPATH=src python -m umm.cli.main train \
  --config configs/posttrain/bagel_reciprocal.yaml \
  --set train.torchrun.nproc_per_node=4 \
  --set train.training.parameter_dtype=bfloat16 \
  --set train.training.total_steps=2 \
  --set train.training.warmup_steps=0 \
  --set train.data.vit_edge=224 \
  --set train.data.image_edge=256 \
  --set train.data.num_workers=0 \
  --set train.training.output_dir=output/reciprocal/full-smoke
```

Useful ablations:

| Configuration | Effect |
| --- | --- |
| `method.freeze_generation_encoder: false` | Allow U2G gradients into SigLIP + connector |
| `method.g2u_loss_weight: 0` | Disable masked understanding forward and target capture |
| `method.ce_loss_weight: 0` | Disable VQA dataset/forward |
| Both generation loss weights `0` | Use generation states only as a stopped G2U teacher |
| `method.semantic_offset: 0.25`, `time_distribution: uniform` | Semantic-first schedule |
| `method.target_layers`, `mask_ratio`, `predictor_*` | Feature/predictor ablations |

Forward/backward runs sequentially per branch; no second full BAGEL teacher is
allocated. FSDP wraps decoder, vision and predictor blocks; activation
checkpointing is enabled by default. Losses are normalized by **global** token
counts before FSDP gradient averaging. Gradient accumulation synchronizes each
microbatch, avoiding the full-gradient memory cost of FSDP `no_sync()`.

## Checkpoints and evaluation

Checkpoints contain model, predictor, both flow heads, sharded optimizer state,
scheduler, per-rank RNG, data-loader offsets and the resolved config.
`training.resume_from` resumes a completed `step-XXXXXXX` directory.
Model/optimizer shards can be resharded when world size changes; exact data/RNG
continuation requires the original world size. A `complete.json` marker is
written only after all ranks finish saving.

Use backbone **`bagel_reciprocal`** for evaluation; the ordinary `bagel` generator
does not implement the additional semantic denoising trajectory.

```bash
PYTHONPATH=src python -m umm.cli.main infer \
  --config configs/inference/bagel_reciprocal_generation.yaml \
  --set inference.backbone_cfg.checkpoint_path=output/reciprocal/bagel/step-0010000
```

Generation initializes both streams from independent noise, applies text CFG
to both predicted velocities, and decodes only the final VAE latent. It needs
no reference image or SigLIP invocation. VQA uses the native BAGEL cached text
decoder and shared trained weights. Existing evaluation configs can select the
new backbone and provide `model_path` plus `checkpoint_path`.
Ready-to-edit examples are provided in
`configs/eval/geneval/geneval_bagel_reciprocal_generate.yaml` and
`configs/eval/mmmu/mmmu_bagel_reciprocal.yaml`. GenEval and DPG pass distinct
per-sample seeds to this adapter; repeated generation calls without an explicit
seed also advance the adapter's seed.

## Verification

```bash
PYTHONPATH=src python -m pytest \
  src/umm/post_training/reciprocal/test_core.py \
  src/umm/post_training/reciprocal/BAGEL/test_reciprocal.py \
  src/umm/post_training/reciprocal/BAGEL/test_portability.py -q

PYTHONPATH=src torchrun --standalone --nproc_per_node=4 -m \
  umm.post_training.reciprocal.BAGEL.train.smoke_distributed \
  --backend flex --output output/reciprocal/smoke-flex
```

The tests cover actual branch gradients, masked versus full-image inputs,
VAE-to-semantic leakage, cross-sample attention, flow signs/endpoints and
per-stream integration. The distributed smoke uses native BAGEL layers with
small dimensions, unequal per-rank packs, accumulation, meta initialization,
activation recomputation and a sharded checkpoint round trip. It checks
implementation behavior; it does not establish a quality improvement from
post-training.

Validation on the four-A6000 machine (2026-12-07): 23 unit/native-CUDA/relocation tests
passed. A small native BAGEL with the official tokenizer, VAE and example data
completed the actual CLI training pipeline, saved after two steps, resumed at
step three, and loaded for generation and VQA inference. The same checkpoint
resumed after resharding from four to two ranks. A separate four-rank
HYBRID_SHARD run exercised semantic-first scheduling, an unfrozen generation
encoder and gradient accumulation. GenEval's generation runner produced two
distinct samples for one prompt. Local logs are under `output/reciprocal/`.
These runs use small randomly initialized BAGEL transformer weights; they are
integration checks, not a full-size pretrained-model training result.
The original BAGEL checkpoint was also downloaded, verified against its
Hugging Face SHA256, and loaded on CPU with no missing or unexpected native
parameters (28 decoder layers; 14,658,519,904 total parameters including the
new heads). Full-size GPU training was not run because another process occupied
the four validation GPUs. See `output/reciprocal/full-weight-check.txt`.

After integrating the method directly into BAGEL, the complete `reciprocal/`
directory was copied outside TorchUMM and every `umm` import was explicitly
blocked. Four-GPU standalone training and standalone inference from a
pre-existing checkpoint passed in that copy. Tests also assert that the task
forwards belong to the native `Bagel` class and that no parallel lowercase
`bagel/` directory exists.
After this source integration, four-GPU restoration from an existing checkpoint
reproduced the same losses and gradient norm at the resumed step. Standalone
generation from that checkpoint reproduced the pre-refactor output pixel for
pixel, and the standalone VQA entry point also completed successfully.
