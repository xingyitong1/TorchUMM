"""Small native BAGEL tests exercising real CUDA attention and gradient routing."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Native BAGEL uses CUDA FlashAttention")

from .modeling.bagel import Bagel, BagelConfig, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
from ..config import MethodConfig


def tiny_model(device="cuda", backend="sdpa"):
    llm = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
                      layer_module="Qwen2MoTDecoderLayer", qk_norm=True, freeze_und=False,
                      tie_word_embeddings=False)
    vit = SiglipVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                             num_attention_heads=4, image_size=56, patch_size=14, rope=False)
    language = Qwen2ForCausalLM(llm)
    config = BagelConfig(llm_config=llm, vit_config=vit, vae_config=SimpleNamespace(downsample=8, z_channels=4),
                         max_latent_size=4, vit_max_num_patch_per_side=4)
    method = MethodConfig(target_layers=(0, 1, 2), predictor_width=48, predictor_depth=2,
                           predictor_heads=3, mask_ratio=0.5, attention_backend=backend)
    model = Bagel(language, SiglipVisionModel(vit), config, method,
                            dict(bos_token_id=1, eos_token_id=2, start_of_image=3, end_of_image=4))
    model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit)
    # A pretrained generation head is nonzero; don't let fresh zero initialization
    # hide incorrect routing in tests.
    torch.nn.init.normal_(model.llm2vae.weight, std=0.02)
    torch.nn.init.normal_(model.semantic_head.weight, std=0.02)
    return model.to(dtype=torch.bfloat16) if device is None else model.to(device=device, dtype=torch.bfloat16)


def toy_batch(device="cuda", count=2):
    from .data.dataset_base import position_ids
    sg, zg = [(2, 3), (2, 2)][:count], [(2, 2), (1, 3)][:count]
    return dict(vit_grids=sg, latent_grids=zg,
                 vit_patches=[torch.randn(h * w, 588, device=device) for h, w in sg],
                 vit_positions=[position_ids(g, 4).to(device) for g in sg],
                 latent_positions=[position_ids(g, 4).to(device) for g in zg],
                 latents=[torch.randn(h * w, 16, device=device) for h, w in zg],
                 captions=[[5, 6], [7]][:count])


def loss_sum(losses):
    return sum(total / count for total, count in losses.values())


def grad_sum(module):
    return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)


def test_method_is_implemented_in_native_bagel_class():
    import inspect
    from pathlib import Path
    from transformers.modeling_utils import PreTrainedModel
    model = tiny_model()
    assert type(model) is Bagel
    assert Bagel.__bases__ == (PreTrainedModel,)
    native_file = Path(__file__).parent / "modeling" / "bagel" / "bagel.py"
    for method in (Bagel.forward, Bagel.g2u_loss, Bagel.generation_loss):
        assert Path(inspect.getfile(method)).resolve() == native_file.resolve()


def test_branch_freezing_teacher_stop_gradient_and_masked_input():
    torch.manual_seed(123)
    model, batch = tiny_model(), toy_batch()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses, teacher = model("generation", batch)
    loss_sum(losses).backward()
    assert grad_sum(model.vit_model) == grad_sum(model.connector) == 0
    assert grad_sum(model.language_model.model.layers[0].mlp_moe_gen) > 0
    assert all(not x.requires_grad for x in teacher["targets"])
    model.zero_grad(set_to_none=True)
    seen = []
    hook = model.vit_model.register_forward_pre_hook(lambda module, args, kwargs: seen.append(len(kwargs["packed_pixel_values"])), with_kwargs=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses, _ = model("g2u", batch, teacher)
    hook.remove()
    loss_sum(losses).backward()
    assert seen == [5]  # 3 of 6 patches and 2 of 4; no hidden patches enter SigLIP.
    assert grad_sum(model.vit_model) > 0 and grad_sum(model.connector) > 0
    assert grad_sum(model.language_model.model.layers[0].mlp) > 0
    assert grad_sum(model.language_model.model.layers[0].mlp_moe_gen) == 0
    model.zero_grad(set_to_none=True)
    model.method.freeze_generation_encoder = False
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses, _ = model("generation", batch)
    loss_sum(losses).backward()
    assert grad_sum(model.vit_model) > 0 and grad_sum(model.connector) > 0


def test_joint_velocity_cannot_leak_image_state_back_into_semantic_state():
    model, batch = tiny_model().eval(), toy_batch()
    s = [torch.randn(len(x), 64, device="cuda") for x in batch["vit_patches"]]
    times = torch.tensor([0.3, 0.6], device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        vs, vz, _ = model.joint_velocity(batch, s, batch["latents"], times, times)
        changed = [x + torch.randn_like(x) * 10 for x in batch["latents"]]
        vs2, vz2, _ = model.joint_velocity(batch, s, changed, times, times)
    for a, b in zip(vs, vs2):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not torch.equal(vz[0], vz2[0])


def test_normal_vqa_encodes_complete_images_and_supervises_answers():
    model, batch = tiny_model(), toy_batch()
    batch.update(image_counts=[1, 1], turns=[[([8, 9], False), ([10, 11], True)], [([12], False), ([13], True)]])
    seen = []
    hook = model.vit_model.register_forward_pre_hook(lambda module, args, kwargs: seen.append(len(kwargs["packed_pixel_values"])), with_kwargs=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses, _ = model("understanding", batch)
    hook.remove()
    assert seen == [10]
    assert losses["ce"][1] == 5  # answer tokens plus one EOS per answer
    loss_sum(losses).backward()
    assert grad_sum(model.vit_model) > 0
    assert grad_sum(model.language_model.lm_head) > 0


def test_native_cached_text_path_survives_packed_decoder_extension():
    from .modeling.bagel.qwen2_navit import NaiveCache
    model = tiny_model().eval()
    class Tokenizer:
        def encode(self, text):
            return [5, 6]
    inputs, lens, rope = model.prepare_prompts([0], [0], ["hello"], Tokenizer(), model.special_tokens)
    inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        cache = model.forward_cache_update_text(NaiveCache(3), **inputs)
        start = {k: v.cuda() for k, v in model.prepare_start_tokens(lens, rope, model.special_tokens).items()}
        result = model.generate_text(cache, **start, max_length=3, end_token_id=2)
    assert result.shape[1] == 1 and 1 <= result.shape[0] <= 3


def test_flex_tile_padding_matches_dense_attention():
    model, batch = tiny_model().eval(), toy_batch()
    s = [torch.randn(len(x), 64, device="cuda") for x in batch["vit_patches"]]
    times = torch.tensor([0.2, 0.6], device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        dense = model.joint_velocity(batch, s, batch["latents"], times, times)
        model.method.attention_backend = "flex"
        sparse = model.joint_velocity(batch, s, batch["latents"], times, times)
    for dense_stream, sparse_stream in zip(dense[:2], sparse[:2]):
        for a, b in zip(dense_stream, sparse_stream):
            torch.testing.assert_close(a, b, rtol=0.03, atol=0.01)
