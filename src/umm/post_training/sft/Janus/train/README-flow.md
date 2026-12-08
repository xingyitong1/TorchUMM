# JanusFlow SFT

在本目录现有 Janus 源码上补齐 JanusFlow 的生成、理解联合 SFT。
`post_train.py` 仍是 Janus / Janus-Pro 的离散 VQ token 训练；JanusFlow 使用
`post_train_flow.py`。训练运行时只依赖整个 `Janus/` 目录与第三方包，可以单独复制迁移。
尚未接入 reciprocal，不含 G2U 或语义 latent 联合去噪。

## 实现依据与范围

- [JanusFlow 论文 §3–4](https://arxiv.org/html/2411.07975v1)：因果 attention、
  RF 时间方向、logit-normal 采样、10% CFG dropout、第六层 REPA、EMA。
- [官方推理](https://github.com/deepseek-ai/Janus/blob/main/demo/app_janusflow.py)：
  `[text, t_emb, latent embeddings]`、timestep 乘 1000、UViT skip、SDXL VAE scaling。
- 本仓库 `train/post_train.py`：JSON 图文数据、原生 chat 模板、训练入口结构。
- [UniGen 训练](https://github.com/apple-aiml-research/ml-unigen/blob/main/training/train_w_clip_vit.py)
  与 [prompting](https://github.com/apple-aiml-research/ml-unigen/blob/main/training/prompting_utils.py)：
  共享 LLM、独立理解/生成编码器的多任务组织、答案掩码、分任务 loss 权重。
  UniGen 的离散生成目标不适用于 JanusFlow，未移植该目标。
- [BAGEL 训练](https://github.com/ByteDance-Seed/Bagel/blob/main/train/pretrain_unified_navit.py)：
  理解 CE 与连续图像生成 loss 的训练组织。未引入 BAGEL 的 MoT 或 block attention。

这是基于公开模型、推理与论文重建的 SFT 实现，不是 DeepSeek 未公开的训练代码。
以下内容是明确的工程选择：三层 REPA MLP 的中间宽度取 LLM hidden size，激活为
SiLU；默认每个 update 使用两种数据，分别按图像数与答案 token 数归一化后加权。
不复现论文 21:70:9 的数据比例与序列 packing；使用 batch 内左侧 padding，超长
样本明确报错，避免切断图像 span 或误监督问题。理解数据也可包含无图的文本对话。

## 目标与梯度

```text
clean = sample(SDXL_VAE.encode(image)) * vae.config.scaling_factor
noise ~ N(0, I); t ~ sigmoid(N(0, 1))
z_t = (1-t) * noise + t * clean
v_target = clean - noise

L = flow_loss_weight * mean_image(MSE(v_pred, v_target))
  + repa_loss_weight * mean_image(-cosine(repa_head(h_after_block_6), stop_grad(SigLIP(image))))
  + ce_loss_weight * mean_answer_token(CE)
```

JanusFlow 的 `t=0` 是噪声、`t=1` 是干净图像，**与 BAGEL 的时间方向相反**。
VAE 始终冻结，FP32 编码；生成主干使用 BF16 autocast（或 FP32 调试）。
生成序列末尾的 image-start token 被时间 embedding 替换；无额外 image-end token。
两类任务均保留原生因果 attention。CFG 随机屏蔽每条样本 BOS 以后的文本，保留
时间和图像 token，不压缩位置，与官方推理一致。

默认解冻 SigLIP、connector、LLM、生成 encoder/decoder。REPA 的目标没有梯度；
SigLIP 由正常理解分支训练。`freeze_vision=true` 冻结理解编码器、connector 和
begin-of-understanding embedding；`freeze_language=true` 冻结 LLM。
`repa_loss_weight=0` 关闭 REPA。官方发布权重不包含 REPA head，因此新建三层 MLP；
训练 checkpoint 保存这个 head，继续训练时加载它。

理解标签只包含各轮 Assistant 回答与 EOS；User/System、图像 token、padding 均为
`-100`。原生理解准备函数原先 detach 的 `beg_of_und_embed` 在这里恢复训练梯度。
生成图像随机方形裁剪后同时提供给 VAE 和 REPA，避免监督的空间区域不一致；
理解图像保留原生完整图像 resize/padding 处理。

## 环境与权重

安装匹配 CUDA 的 PyTorch / torchvision，再安装训练依赖（Python 3.10+；推荐 3.11，
PyTorch 2.5+）。SDPA 不需要 FlashAttention；选择 `flash_attention_2` 时自行安装匹配
PyTorch/CUDA 的 wheel。

```bash
pip install -r src/umm/post_training/sft/Janus/train/requirements-flow.txt
huggingface-cli download deepseek-ai/JanusFlow-1.3B --local-dir pretrained_models/JanusFlow-1.3B
huggingface-cli download stabilityai/sdxl-vae --local-dir pretrained_models/sdxl-vae
```

务必使用 JanusFlow 权重；Janus/Janus-Pro 的生成模块与目标不同，不能互换。
原始分辨率是 384；更改分辨率需要同时匹配 SigLIP processor、位置编码和 latent 网格，
`image_size` 单独改变不会自动改造预训练模型。

## 数据

支持 JSON 数组与 JSONL。图片路径默认相对于 manifest，也可分别设置
`generation_image_root` / `understanding_image_root`。

生成记录（`caption` 和 `prompt` 二选一）：

```json
{"image": "images/cat.jpg", "caption": "A cat sitting on a chair."}
```

理解记录：

```json
{"image": "images/cat.jpg", "conversations": [{"from": "human", "value": "<image> What is on the chair?"}, {"from": "gpt", "value": "A cat."}]}
```

也支持 `question` / `answer`，或 `messages` + `role` / `content`；多轮对话必须以
助手回答结束。`image` 可以是路径列表，显式占位符数量须与图片数一致；没有占位符时
会在第一条 User 消息前添加。文本对话省略 image 即可。

## 启动

在仓库根目录调整 `configs/posttrain/janus_flow_sft.yaml` 的权重和数据路径：

```bash
PYTHONPATH=src python -m umm.cli.main train --config configs/posttrain/janus_flow_sft.yaml
```

配置以单机 **8 × H100 80 GB** 为默认预算：每卡生成和理解的 microbatch 均为 4，
梯度累积 4 次。独立脚本的参数默认值与之相同，GPU 数由启动器指定。
设置 `nnodes`、`node_rank`、`master_addr`、`master_port` 可以多机启动，checkpoint 路径
需要所有 rank 可访问。当前使用 DDP，每卡持有完整模型和
优化器，不进行 FSDP/ZeRO 分片；FP32 master 参数与 AdamW 状态、BF16 计算、可选 EMA。
两任务分别 forward/backward，不同时保留两套计算图；LLM 和 SigLIP 使用非重入式
activation checkpointing。梯度累积按 microbatch 计数，`total_steps` 指 optimizer update。
不同 rank、不同 microbatch 的有效答案数一起归一化，避免短答案 rank 被过度加权。
DDP 在各任务的最后一个累积 microbatch 同步梯度，其余使用 `no_sync()`；不会为每个
microbatch 重复 all-reduce。两种任务切换时保留独立的同步边界。
`sync_each_microbatch=true` 改为每个 microbatch 同步，用额外通信换取较低梯度存储峰值。
H100 默认关闭此选项，保留 `no_sync()` 的通信收益。A6000 验证显式开启此选项：
完整模型、FP32 AdamW 和 GPU EMA 在验证机器上使用 `no_sync()` 累积时，第二步会因
新增梯度存储溢出。这是小显存机器的验证设置，不是 H100 的默认训练策略。
训练日志记录全局生成/理解记录数、有效答案 token 数、各数据流 epoch/offset（rank 0）、
单步耗时及各 rank 最大的 CUDA 分配/保留显存。

每个 update 的生成样本数为 `world_size * generation_batch_size * gradient_accumulation_steps`，
理解样本数同理；dataset 末批可能较小，DistributedSampler 会补齐 rank 样本数。
因此 H100 默认每步 **128 条生成 + 128 条理解 = 256 条记录**，任务采样比例仍为 1:1。
相比此前四卡、每任务 microbatch 1、累积 4 的示例，全局 batch 从 32 增至 256；这会改变
每步数据量和固定步数下的数据暴露量，不能把它当作纯硬件替换。`total_steps=1000`、
`warmup_steps=100` 和 `lr=2e-5` 仍是示例训练计划，需要按真实数据和训练目标确定。
只训练生成时将 `understanding_data` 设为空字符串；只训练理解时将 `generation_data`
设为空字符串（不会加载 VAE）。

### H100 上需要调整的内容

- 必填权重、VAE、数据和输出路径；GPU 数或节点数不同则修改启动器配置。
- 保留 BF16 计算、FP32 参数/AdamW、GPU EMA、`deterministic=false` 和 SDPA。
  EMA 原地恢复和采样/显存统计在 H100 上同样适用。
- 默认保留 activation checkpointing，为长答案和多图样本留出显存。到 H100 后先测包含
  优化器状态的多步训练，观察 `peak_allocated_gib`、`peak_reserved_gib` 和单步耗时，再考虑
  增大 microbatch 或关闭重计算；当前没有 H100 实测，不能保证它是最快或最大 batch。
- 调整 microbatch 时，相应调整累积次数以控制全局 batch。例如八卡上每任务
  `batch_size=4, accumulation=4` 与 `batch_size=8, accumulation=2` 都是每任务 128 条；
  后一种需要额外显存，必须实测。十六卡用 `batch_size=4, accumulation=2` 也保持该预算。
- 理解/生成比例和各项 loss 权重是训练配方，不按 GPU 型号自动修改。图片分辨率仍为
  原生 384，不能因为 H100 显存更大就只改 `image_size`。
- 四卡 A6000 的 checkpoint 迁移到八卡 H100 时，当前 `resume_from` 不支持变 world size
  的完整续训；可以通过 `model_path` 加载模型权重并开始新任务。严格恢复要求相同 world
  size 和训练配置，跨硬件也不承诺逐字节相同。

在本机复现较小的四卡验证预算，用命令行覆盖 H100 默认值：

```bash
PYTHONPATH=src python -m umm.cli.main train --config configs/posttrain/janus_flow_sft.yaml \
  --set train.torchrun.nproc_per_node=4 \
  --set train.args.generation_batch_size=1 \
  --set train.args.understanding_batch_size=1 \
  --set train.args.gradient_accumulation_steps=2 \
  --set train.args.sync_each_microbatch=true
```

独立迁移后，从复制的 `Janus/` 目录启动，无需安装 TorchUMM：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 train/post_train_flow.py \
  --model_path /path/to/JanusFlow-1.3B --vae_path /path/to/sdxl-vae \
  --generation_data /path/to/generation.jsonl --understanding_data /path/to/understanding.jsonl \
  --output_dir /path/to/output
```

## 保存、恢复和推理

`output_dir/step-XXXXXXX/` 是 Hugging Face 模型目录，包含原生参数、processor、
tokenizer、训练用 REPA head；另有 optimizer、scheduler、EMA、逐 rank RNG、数据 epoch
和 offset。`complete.json` 在所有 rank 保存完成后生成。EMA 开启时，`ema/` 是额外的
推理权重目录，包含完整模型和 processor。

```bash
PYTHONPATH=src python -m umm.cli.main train --config configs/posttrain/janus_flow_sft.yaml \
  --set train.args.resume_from=output/janus_flow/sft/step-0000200
```

完整恢复要求相同 world size、数据与训练超参，包括原定 `total_steps`；若要更改训练计划，
将 `model_path` 指向 checkpoint 并开启新的 `output_dir`，重新建立 optimizer/scheduler。
仅在 update 边界保存；裁剪随机性按样本/epoch 固定，worker prefetch 不影响恢复。
checkpoint 使用独立 step 目录，已有目录不覆盖。

完整的 RNG/数据状态恢复不等于默认 CUDA 算子的逐字节确定性。实际大模型的 SigLIP
混合精度反向存在重复运行差异，即使同一前向 loss 完全相同。需要严格数值复现时，从
训练开始设置 `deterministic=true`；训练器会启用 PyTorch 确定性算法和 cuBLAS workspace
配置，并禁用 cuDNN benchmark。此选项可能降低吞吐，恢复时须保持一致。
EMA 恢复直接复制到现有张量，避免临时再分配一份完整 FP32 EMA 的 GPU 存储。

在现有 `janus_flow` 推理或评估配置中设置：

```yaml
backbone: janus_flow
backbone_cfg:
  model_path: /path/to/output/step-0001000/ema
  janus_root: /path/to/TorchUMM/src/umm/post_training/sft/Janus
  vae_path: /path/to/sdxl-vae
```

使用普通 checkpoint 目录则加载非 EMA 参数。REPA head 仅训练时使用，生成仍是原生
单 latent ODE，无需 reciprocal 推理适配器。

完整配置示例为 `configs/inference/janus_flow_sft_generation.yaml`：

```bash
PYTHONPATH=src python -m umm.cli.main infer --config configs/inference/janus_flow_sft_generation.yaml
```

## 验证

```bash
pip install pytest
# 不指定 JANUS_FLOW_TEST_MODEL 时跳过两个 tokenizer 集成测试。
JANUS_FLOW_TEST_MODEL=pretrained_models/JanusFlow-1.3B \
  python -m pytest src/umm/post_training/sft/Janus/train/test_flow.py -q

python -m torch.distributed.run --standalone --nproc_per_node=4 \
  src/umm/post_training/sft/Janus/train/smoke_distributed_flow.py

python src/umm/post_training/sft/Janus/train/smoke_flow.py \
  --processor pretrained_models/JanusFlow-1.3B --output output/janus_flow/fixture
```

分布式测试使用原生 Llama、SigLIP、UViT 的小配置，对照单模型参考梯度，覆盖两个分支、
梯度累积、不同 rank 的不等长回答和 activation checkpointing。fixture 用于真实训练入口
的保存/恢复测试，其中模型与 VAE 是随机初始化的小模型；它不代表完整权重的训练效果。

2026-12-08 本机验证：9 项测试通过；四卡原生模型的 93 个参数梯度与单模型参考一致，
包含图文/纯文本混合、不同回答长度、两次梯度累积、两个任务及非重入式重计算。
实际 `umm train` CLI 完成两步 BF16 联合训练（REPA、EMA 开启，每 rank 两个数据 worker），
从第一步恢复后的模型与 EMA safetensors 文件均与连续训练逐字节一致。EMA checkpoint
的生成和理解前向通过；复制整个 `Janus/` 后，在阻止所有 `umm` 导入的环境中完成四卡
独立训练。环境为 PyTorch 2.12.1+cu130、transformers 4.49.0、diffusers 0.32.2。
这些初始日志和恢复校验位于 `output/janus_flow/`，使用小型随机初始化模型与官方 tokenizer。

### 完整权重验证（2026-12-08）

随后下载完成官方 JanusFlow-1.3B 和 SDXL VAE，分别核对 Hugging Face SHA256。
官方模型的 587 个参数条目均匹配，无缺失、多余或形状不一致。用仓库原有、未经修改的
JanusFlow backbone 运行 30 步推理，采集第 0、15、29 步的条件/无条件输入与 velocity，
再由 SFT 模型计算：保持实际时间编码输入相同后，三处输出逐元素一致；三个问答输出
也与原有 backbone 一致。比较时使用 FP64 做时间缩放往返，避免 CUDA FP32 的
`968 / 1000 * 1000` 得到 `968.000061`，改变实际测试输入。

四张 A6000 上完成 8 次完整模型联合更新：2056858384 个可训练参数，384 分辨率，
FP32 参数/AdamW，BF16 autocast，REPA 第六层、EMA 0.99、梯度累积 2，
`sync_each_microbatch=true`。每步全局读取 8 条生成、8 条理解记录及 515 个答案 token。
正常训练的最大 CUDA allocated 为 42.35 GiB，reserved 为 43.81 GiB。

| 检查 | 实测结果 |
| --- | --- |
| 真实 VAE | latent 为 `[1,4,48,48]`，scaling factor 0.13025，编码/重建有限值 |
| 训练 CE | 第一步 1.19628，最后一步更新前 0.006751 |
| 固定后验采样、噪声、t 的 flow MSE | 训练前 0.612705，训练后 0.582259 |
| 固定理解数据的 CE | 训练前 1.196280，训练后 0.001141 |
| 参数更新 | LLM、SigLIP、理解/生成 aligner、生成 encoder 和起始 embedding 均发生更新 |
| 推理导出 | 普通及 EMA checkpoint 均通过现有 adapter 的生成和问答加载 |
| 默认模式恢复 | 从第 7 步恢复，第 8 步三项 loss 完全一致；权重最大差 1.65e-5，EMA 最大差 9.54e-7 |
| 确定性模式恢复 | 另外完成两步完整模型训练，从第一步恢复；第二步 loss、梯度范数、数据状态及普通/EMA 的四个 safetensors 分片均逐字节一致 |

默认模式的差异在同一完整模型、同一输入重复反向时也能复现，集中观察到 SigLIP
梯度不确定性；开启确定性算法后，所检查的重复梯度一致。因此不把默认混合精度恢复
宣称为逐字节一致。
确定性模式在同一四卡环境下的完整保存/恢复测试已验证逐字节一致，最大 allocated 为
42.39 GiB，记录在 `full-validation/deterministic-resume-comparison/report.json`。

此验证集来自 BAGEL 示例：生成侧 8 条记录实际只有 **1 张独立图片/1 个 caption**，
理解侧为 8 张不同图片。它验证完整模型的训练机制和小数据拟合，不是泛化评测，
也不验证 1:1 采样或当前 REPA 权重最优。

可复现脚本为仓库根目录的 `scripts/validate_janus_flow.py`，支持 `reference`（原有
backbone）、`compare`（SFT 前向对照和 VAE）、`evaluate`（固定噪声/答案损失）、
`checkpoint`（保存后推理）和 `resume`（逐文件/逐张量比较）。`resume` 遇到任何数值差异
会明确失败并保存差异报告。数据 manifest、配置、权重校验、日志和 JSON 报告在
`output/janus_flow/full-validation/`；权重 SHA 校验记录在 `output/janus_flow/`。

```bash
python scripts/validate_janus_flow.py --mode reference \
  --output output/janus_flow/full-validation/reference
python scripts/validate_janus_flow.py --mode compare \
  --output output/janus_flow/full-validation/compare
```
