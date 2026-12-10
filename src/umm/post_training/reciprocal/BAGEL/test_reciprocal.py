"""Small native BAGEL tests exercising real CUDA attention and gradient routing."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Native BAGEL uses CUDA FlashAttention")

from .modeling.bagel import Bagel, BagelConfig, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
from ..config import MethodConfig


def tiny_model(device="cuda", backend="flex"):
    llm = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
                      layer_module="Qwen2MoTDecoderLayer", qk_norm=True, freeze_und=False,
                      tie_word_embeddings=False)
    vit = SiglipVisionConfig(hidden_size=48, intermediate_size=128, num_hidden_layers=2,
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



def native_batch(device="cuda", pairs=True, count=2):
    """Use the actual native sequence_plan packer, with T2I and VQA together."""
    from .data.dataset_base import PackedDataset, DataConfig
    from .data.data_utils import get_flattened_position_ids_extrapolate
    packer = object.__new__(PackedDataset)
    packer.data_config = DataConfig({}, vit_patch_size=14, max_num_patch_per_side=4,
                                   max_latent_size=4, text_cond_dropout_prob=0)
    packer.get_flattened_position_ids = get_flattened_position_ids_extrapolate
    packer.use_flex = True
    packer.max_num_tokens = 256
    packer.bos_token_id, packer.eos_token_id = 1, 2
    packer.start_of_image, packer.end_of_image = 3, 4
    status = packer.set_sequence_status()
    def item(kind, loss=0, semantic=False):
        return dict(type=kind, loss=loss, enable_cfg=0, special_token_loss=0,
                    special_token_label=None, reciprocal_semantic=semantic)
    for j, (h, w) in enumerate([(2, 3), (2, 2)][:count]):
        plan = [item('text')]
        images = []
        if pairs:
            plan.append(item('vit_image', semantic=True))
            images.append(torch.randn(3, h * 14, w * 14))
        plan.append(item('vae_image', loss=1))
        images.append(torch.randn(3, 32, 32))
        packer.pack_sequence(dict(sequence_plan=plan, image_tensor_list=images,
                                  text_ids_list=[[5, 6]]), status)
    for answer in ([10, 11], [13]):
        packer.pack_sequence(dict(sequence_plan=[item('vit_image'), item('text'), item('text', loss=1)],
                                  image_tensor_list=[torch.randn(3, 28, 28)],
                                  text_ids_list=[[8, 9], list(answer)]), status)
    result = packer.to_tensor(status)
    result.pop('padded_images')
    result.pop('ce_loss_weights')
    result['padded_latent'] = torch.randn(count, 4, 4, 4)
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in result.items()}


def grad_sum(module):
    return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)


def test_method_is_implemented_in_native_bagel_class():
    import inspect
    from pathlib import Path
    from transformers.modeling_utils import PreTrainedModel
    model = tiny_model()
    assert type(model) is Bagel
    assert Bagel.__bases__ == (PreTrainedModel,)
    path = Path(__file__).parent / 'modeling/bagel/bagel.py'
    assert Path(inspect.getfile(Bagel.forward)).resolve() == path.resolve()


def test_g2u_teacher_is_paired_vae_backbone_states_not_siglip():
    from torch.nn import functional as F
    model, data = tiny_model(), native_batch()
    # Other generation/VQA images remain in the same pack. Capture only the
    # paired first VAE image, whose 2x2 grid differs from the 2x3 student grid.
    data['reciprocal_pairs'] = [(0, 0)]
    model.method.target_layers = (2, 0, 1)
    decoder_outputs, capture_args = {}, {}
    def record_layer(index):
        def hook(module, inputs, output):
            decoder_outputs[index] = output.detach().clone()
        return hook
    def record_capture(module, inputs, kwargs):
        capture_args['indexes'] = kwargs['capture_token_indexes'].clone()
        capture_args['layers'] = kwargs['capture_layer_indices']
    hooks = [layer.register_forward_hook(record_layer(i))
             for i, layer in enumerate(model.language_model.model.layers)]
    hooks.append(model.language_model.register_forward_pre_hook(record_capture, with_kwargs=True))
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(**data)
    finally:
        for hook in hooks:
            hook.remove()
    expected_indexes = data['packed_vae_token_indexes'][:4]
    torch.testing.assert_close(capture_args['indexes'], expected_indexes, rtol=0, atol=0)
    assert not torch.isin(capture_args['indexes'], data['packed_vit_token_indexes']).any()
    assert capture_args['layers'] == (2, 0, 1)
    expected = []
    for layer in (2, 0, 1):
        states = decoder_outputs[layer][expected_indexes].float()
        spatial = states.T.reshape(1, model.hidden_size, 2, 2)
        aligned = F.interpolate(spatial, size=(2, 3), mode='bilinear', align_corners=False)[0].flatten(1).T
        expected.append(F.layer_norm(aligned, (model.hidden_size,)))
    targets = output['teacher']['targets']
    assert len(targets) == 1 and targets[0].shape == (6, 3 * model.hidden_size)
    assert not targets[0].requires_grad
    torch.testing.assert_close(targets[0], torch.cat(expected, dim=-1), rtol=0, atol=0)
    assert output['semantic'].shape == (6, model.vit_hidden_size)


def test_native_mixed_forward_and_branch_gradient_routing():
    model, data = tiny_model(), native_batch()
    seen = []
    hook = model.vit_model.register_forward_pre_hook(lambda m,a,k: seen.append(len(k['packed_pixel_values'])), with_kwargs=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        losses = model(**data)
    hook.remove()
    assert seen == [18]  # 10 paired T2I patches + 8 full VQA patches, encoded once.
    assert len(losses['ce']) == 5
    assert losses['semantic'].shape == (10, 48)
    assert all(not x.requires_grad for x in losses['teacher']['targets'])
    (losses['mse'].mean() + losses['semantic'].mean()).backward()
    assert grad_sum(model.vit_model) == grad_sum(model.connector) == 0
    assert grad_sum(model.language_model.model.layers[0].mlp_moe_gen) > 0
    teacher = losses['teacher']
    model.zero_grad(set_to_none=True)
    seen = []
    hook = model.vit_model.register_forward_pre_hook(lambda m,a,k: seen.append(len(k['packed_pixel_values'])), with_kwargs=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        auxiliary, _ = model(task='g2u', g2u_batch=teacher['batch'], teacher=teacher)
    hook.remove()
    total, count = auxiliary['g2u']
    assert seen == [5] and count == 5
    (total / count).backward()
    assert grad_sum(model.vit_model) > 0 and grad_sum(model.connector) > 0
    assert grad_sum(model.language_model.model.layers[0].mlp_moe_gen) == 0
    model.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        losses = model(**data)
    losses['ce'].mean().backward()
    assert grad_sum(model.vit_model) > 0 and grad_sum(model.language_model.lm_head) > 0


def test_generation_unfreeze_ablation_and_empty_pair_auxiliary():
    model, data = tiny_model(), native_batch()
    model.method.freeze_generation_encoder = False
    model.method.freeze_generation_connector = False
    with torch.autocast('cuda', dtype=torch.bfloat16):
        losses = model(**data)
    (losses['mse'].mean() + losses['semantic'].mean()).backward()
    assert grad_sum(model.vit_model) > 0 and grad_sum(model.connector) > 0
    model.zero_grad(set_to_none=True)
    data = native_batch(pairs=False)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        losses = model(**data)
        auxiliary, _ = model(task='g2u')
    assert losses['semantic'].shape[0] == 0 and losses['teacher'] is None
    assert auxiliary['g2u'][0].item() == 0 and auxiliary['g2u'][1] == 0
    auxiliary['g2u'][0].backward()


@pytest.mark.parametrize('freeze_encoder', [True, False])
@pytest.mark.parametrize('freeze_connector', [True, False])
def test_generation_encoder_and_connector_freezes_are_independent(freeze_encoder, freeze_connector):
    model, data = tiny_model(), native_batch()
    model.method.freeze_generation_encoder = freeze_encoder
    model.method.freeze_generation_connector = freeze_connector
    with torch.autocast('cuda', dtype=torch.bfloat16):
        losses = model(**data)
    (losses['mse'].mean() + losses['semantic'].mean()).backward()
    assert (grad_sum(model.vit_model) == 0) == freeze_encoder
    assert (grad_sum(model.connector) == 0) == freeze_connector
    assert grad_sum(model.semantic_head) > 0


@pytest.mark.parametrize('logit', [float('-inf'), 0., float('inf')])
def test_noise_is_added_before_connector_and_target_is_siglip_velocity(monkeypatch, logit):
    import importlib
    module = importlib.import_module(Bagel.__module__)
    real_corrupt = module.corrupt
    model, data = tiny_model(), native_batch(count=1)
    data['packed_timesteps'].fill_(logit)
    vit, connector_inputs, predictions = [], [], []
    hooks = [
        model.vit_model.register_forward_hook(lambda m,a,o: vit.append(o.detach())),
        model.connector.register_forward_pre_hook(lambda m,a: connector_inputs.append(a[0].detach())),
        model.semantic_head.register_forward_hook(lambda m,a,o: predictions.append(o.detach())),
    ]
    monkeypatch.setattr(module, 'corrupt', lambda clean, time: real_corrupt(clean, time, noise=torch.ones_like(clean)))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        losses = model(**data)
    for hook in hooks:
        hook.remove()
    assert len(vit) == len(connector_inputs) == 1
    count = data['vit_token_seqlens'][0].item()
    clean = vit[0][:count]
    time = torch.tensor(logit).sigmoid().item()
    torch.testing.assert_close(connector_inputs[0][:count], (1 - time) * clean + time)
    torch.testing.assert_close(connector_inputs[0][count:], vit[0][count:], rtol=0, atol=0)
    assert model.semantic_dim == 48 and model.hidden_size == 64
    expected = (predictions[0].float() - (torch.ones_like(clean) - clean).float()).square()
    torch.testing.assert_close(losses['semantic'], expected)


@pytest.mark.parametrize('shift', [1., 3.])
def test_paired_times_reuse_native_worker_timesteps_and_shift(shift):
    model, data = tiny_model(), native_batch()
    model.timestep_shift = shift
    semantic_times, image_times = [], []
    hs = model.semantic_time_embedder.register_forward_pre_hook(lambda m,a: semantic_times.append(a[0].detach()))
    hz = model.time_embedder.register_forward_pre_hook(lambda m,a: image_times.append(a[0].detach()))
    progress = data['packed_timesteps'].sigmoid()
    expected = shift * progress / (1 + (shift - 1) * progress)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        model(**data)
    hs.remove()
    hz.remove()
    torch.testing.assert_close(image_times[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(semantic_times[0], expected[[0, 4]], rtol=0, atol=0)


def test_joint_sampling_projects_siglip_state_and_returns_siglip_velocity():
    from .inferencer import generate
    model = tiny_model()
    seen = []
    hook = model.connector.register_forward_pre_hook(lambda m,a: seen.append(a[0].shape[-1]))
    class Tokenizer:
        def encode(self, *args, **kwargs):
            return [5, 6]
    class VAE:
        def decode(self, latent):
            return torch.zeros(1, 3, 32, 32, device=latent.device)
    image = generate(model, VAE(), Tokenizer(), 'hello', height=32, width=32,
                     vit_edge=28, steps=2, cfg_scale=2.)
    hook.remove()
    assert image.size == (32, 32) and seen == [48, 48]


def test_native_causal_mask_prevents_vae_to_semantic_leakage():
    model, data = tiny_model(), native_batch()
    captured = []
    handle = model.semantic_head.register_forward_hook(lambda m,a,o: captured.append(o.detach().clone()))
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        torch.manual_seed(12); first = model(**data)
        data['padded_latent'] = data['padded_latent'] + 10
        torch.manual_seed(12); second = model(**data)
    handle.remove()
    torch.testing.assert_close(captured[0], captured[1], rtol=0, atol=0)
    assert not torch.equal(first['mse'], second['mse'])


def test_disabled_method_matches_original_bagel_forward():
    import ast, textwrap, importlib
    from pathlib import Path
    source = Path(__file__).resolve().parents[5] / 'src/umm/backbones/bagel/Bagel/modeling/bagel/bagel.py'
    if not source.exists():
        pytest.skip('Original reference source is available in the TorchUMM checkout')
    code = source.read_text(); tree = ast.parse(code)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'Bagel')
    fn = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'forward')
    lines = code.splitlines(); function = textwrap.dedent('\n'.join(lines[fn.lineno-1:fn.end_lineno]))
    module = importlib.import_module(Bagel.__module__)
    namespace = dict(vars(module)); exec(function, namespace)
    model, data = tiny_model(), native_batch(pairs=False)
    model.method.enabled = False
    native = {k:v for k,v in data.items() if k not in ('reciprocal_pairs','vit_grids')}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        torch.manual_seed(9); expected = namespace['forward'](model, **native)
        torch.manual_seed(9); actual = model(**data)
    for key in ('ce','mse'):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_native_cached_text_decoding():
    from .modeling.bagel.qwen2_navit import NaiveCache
    model = tiny_model().eval()
    class Tokenizer:
        def encode(self, text): return [5, 6]
    inputs, lens, rope = model.prepare_prompts([0], [0], ['hello'], Tokenizer(), model.special_tokens)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        cache = model.forward_cache_update_text(NaiveCache(3), **{k:v.cuda() for k,v in inputs.items()})
        start = {k:v.cuda() for k,v in model.prepare_start_tokens(lens, rope, model.special_tokens).items()}
        result = model.generate_text(cache, **start, max_length=3, end_token_id=2)
    assert result.shape[1] == 1


def test_uniform_endpoint_keeps_explicit_generation_loss_positions(monkeypatch):
    model, data = tiny_model(), native_batch()
    model.method.time_distribution = 'uniform'
    monkeypatch.setattr(torch, 'rand_like', lambda x: torch.zeros_like(x))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        output = model(**data)
    assert output['mse'].shape[0] == len(data['mse_loss_indexes'])
    assert torch.isfinite(output['mse']).all()


def test_full_width_flex_forward_backward_matches_dense_attention():
    from torch.nn.functional import scaled_dot_product_attention
    from ..attention import block_causal_rule, packed_attention_mask, flex_kernel_options
    from .modeling.bagel.qwen2_navit import flex_attention
    q = torch.randn(1, 28, 256, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    k, v = [torch.randn(1, 4, 256, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
            for _ in range(2)]
    mask_args = ([128, 128], [64, 64, 128], ['causal', 'full', 'full'])
    mask = packed_attention_mask(*mask_args, device=q.device)
    output = flex_attention(q, k, v, block_mask=mask, enable_gqa=True,
                            kernel_options=flex_kernel_options(q))
    upstream = torch.randn_like(output)
    gradients = torch.autograd.grad(output, (q, k, v), upstream)
    reference_inputs = [x.detach().float().requires_grad_() for x in (q, k, v)]
    rule = block_causal_rule(*mask_args, device=q.device)
    positions = torch.arange(256, device=q.device)
    dense = rule(0, 0, positions[:, None], positions[None, :])
    expected = scaled_dot_product_attention(reference_inputs[0],
        reference_inputs[1].repeat_interleave(7, dim=1),
        reference_inputs[2].repeat_interleave(7, dim=1), attn_mask=dense)
    reference_gradients = torch.autograd.grad(expected, reference_inputs, upstream.float())
    torch.testing.assert_close(output.float(), expected, rtol=0.03, atol=0.015)
    for actual, reference in zip(gradients, reference_gradients):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.float(), reference, rtol=0.03, atol=0.025)


def test_production_1024_predictor_at_full_siglip_grid():
    from ..predictor import MaskedPredictor
    head = MaskedPredictor(3584, 4 * 3584).cuda()
    assert head.width == 1024 and len(head.blocks) == 10 and head.blocks[0].heads == 16
    indexes = torch.arange(1225, device='cuda')
    visible = torch.randn(1225, 3584, device='cuda', requires_grad=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        predictions, masked = head([visible], [indexes], [(70, 70)], torch.tensor([0.4], device='cuda'))
        loss = torch.nn.functional.smooth_l1_loss(predictions.float(), torch.zeros_like(predictions, dtype=torch.float32))
    assert predictions.shape == (3675, 14336) and len(masked) == 3675
    loss.backward()
    assert torch.isfinite(loss) and visible.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
