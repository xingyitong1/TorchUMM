"""Native-layer tests; tokenizer integration uses JANUS_FLOW_TEST_MODEL when set."""
import copy
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from janus.janusflow.models import MultiModalityCausalLM, VLChatProcessor
from janus.janusflow.models.modeling_vlm import MultiModalityConfig
from flow_data import GenerationCollator, UnderstandingCollator, drop_condition, generation_tokens
from post_train_flow import FlowArguments, make_scheduler

torch.set_num_threads(2)


def tiny_config():
    return MultiModalityConfig(
        language_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=4, vocab_size=128,
                             max_position_embeddings=4096, attention_dropout=0.0),
        vision_und_enc_config=dict(cls="CLIPVisionTower", params=dict(
            model_name="siglip_large_patch16_384", image_size=32, width=1024, select_layer=1)),
        vision_gen_enc_config=dict(cls="ShallowUViTEncoder", params=dict(
            input_channels=4, stride=2, kernel_size=2, padding=0, block_out_channels=[32],
            hidden_size=32, layers_in_middle=1)),
        vision_gen_dec_config=dict(cls="ShallowUViTDecoder", params=dict(
            in_channels=32, out_channels=4, block_out_channels=[32], hidden_size=32,
            layers_in_middle=1, upsamples=1)),
    )


@pytest.fixture
def model():
    torch.manual_seed(7)
    model = MultiModalityCausalLM(tiny_config())
    model.enable_repa(1)
    return model


def gen_batch():
    return dict(task="generation", input_ids=torch.tensor([[1, 2, 3], [1, 4, 5]]),
                attention_mask=torch.ones(2, 3, dtype=torch.long), latents=torch.randn(2, 4, 4, 4),
                timesteps=torch.tensor([0.0, 1.0]), noise=torch.randn(2, 4, 4, 4))


def test_flow_endpoints_sign_and_time_scaling(model):
    batch = gen_batch()
    captured = {}
    def prediction(ids, mask, noisy, t, repa):
        captured["noisy"] = noisy
        return batch["latents"] - batch["noise"], None
    with patch.object(model, "predict_velocity", side_effect=prediction):
        assert model(**batch)["flow_sum"].item() == 0
    torch.testing.assert_close(captured["noisy"][0], batch["noise"][0])
    torch.testing.assert_close(captured["noisy"][1], batch["latents"][1])
    times = []
    hook = model.vision_gen_enc_model.register_forward_pre_hook(lambda _, inputs: times.append(inputs[1].detach()))
    model(**batch)
    hook.remove()
    torch.testing.assert_close(times[0], batch["timesteps"] * 1000)


def test_generation_gradients_and_repa_teacher_detach(model):
    batch = gen_batch()
    batch["repa_pixel_values"] = torch.randn(2, 3, 32, 32)
    output = model(**batch)
    (output["flow_sum"] + output["repa_sum"]).backward()
    assert model.vision_und_enc_aligner.weight.grad is None
    assert all(p.grad is None for p in model.vision_und_enc_model.parameters())
    for module in (model.language_model.model, model.vision_gen_enc_model,
                   model.vision_gen_dec_model, model.vision_gen_enc_aligner, model.repa_head):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_understanding_gradients_masking_and_no_input_mutation(model):
    ids = torch.tensor([[1, -1, -1, -1, -1, -1, 2, 3, 4]])
    original = ids.clone()
    image_mask = ids == -1
    labels = torch.full_like(ids, -100)
    labels[:, -2:] = ids[:, -2:]
    batch = dict(task="understanding", input_ids=ids, attention_mask=torch.ones_like(ids),
                 pixel_values=torch.randn(1, 1, 3, 32, 32), images_seq_mask=image_mask,
                 images_emb_mask=torch.ones(1, 1, 5, dtype=torch.bool), labels=labels)
    out = model(**batch)
    out["ce_sum"].backward()
    torch.testing.assert_close(ids, original)
    assert model.beg_of_und_embed.grad.abs().sum() > 0
    assert model.vision_und_enc_aligner.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.vision_und_enc_model.parameters())
    assert all(p.grad is None for p in model.vision_gen_enc_model.parameters())
    with torch.no_grad():
        embeds = model.prepare_inputs_embeds(**{k: v for k, v in batch.items() if k not in ("task", "labels", "attention_mask")})
        full = model.language_model(inputs_embeds=embeds, attention_mask=batch["attention_mask"], labels=labels)
    torch.testing.assert_close(out["ce_sum"], full.loss * 2)


def test_cfg_masks_all_text_except_bos_and_preserves_positions():
    ids = torch.tensor([[0, 0, 1, 4, 5], [1, 6, 7, 8, 9]])
    mask = (ids != 0).long()
    dropped, attention = drop_condition(ids, mask, 0, 1.0)
    assert dropped.tolist() == [[0, 0, 1, 0, 0], [1, 0, 0, 0, 0]]
    assert attention.tolist() == [[0, 0, 1, 0, 0], [1, 0, 0, 0, 0]]
    torch.testing.assert_close(drop_condition(ids, mask, 0, 0.0)[0], ids)


def test_native_inference_equivalence_and_checkpoint_roundtrip(model, tmp_path):
    model.eval()
    batch = gen_batch()
    z, t = batch["latents"], batch["timesteps"]
    ids, mask = batch["input_ids"], batch["attention_mask"]
    with torch.no_grad():
        actual, _ = model.predict_velocity(ids, mask, z, t)
        # Independent transcription of the released JanusFlow sampling forward.
        enc, temb, skips = model.vision_gen_enc_model(z, t * 1000)
        visual = model.vision_gen_enc_aligner(enc.flatten(2).transpose(1, 2))
        llm_input = torch.cat([model.language_model.get_input_embeddings()(ids), temb[:, None], visual], 1)
        hidden = model.language_model.model(inputs_embeds=llm_input,
                    attention_mask=torch.cat([mask, mask.new_ones((2, 5))], 1), use_cache=False).last_hidden_state[:, -4:]
        hidden = model.vision_gen_dec_aligner(model.vision_gen_dec_aligner_norm(hidden))
        expected = model.vision_gen_dec_model(hidden.transpose(1, 2).reshape(2, 32, 2, 2), skips, temb)
        torch.testing.assert_close(actual, expected)
        model.save_pretrained(tmp_path)
        restored = MultiModalityCausalLM.from_pretrained(tmp_path).eval()
        torch.testing.assert_close(restored.predict_velocity(ids, mask, z, t)[0], actual)


def test_accumulated_loss_matches_full_batch(model):
    model.vision_und_enc_model.requires_grad_(False)
    batch = gen_batch()
    model(**batch)["flow_sum"].div(2).backward()
    expected = model.vision_gen_enc_aligner.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    for i in range(2):
        micro = {k: v[i:i + 1] if torch.is_tensor(v) else v for k, v in batch.items()}
        model(**micro)["flow_sum"].div(2).backward()
    torch.testing.assert_close(model.vision_gen_enc_aligner.weight.grad, expected, atol=2e-6, rtol=2e-5)


@pytest.fixture
def processor():
    path = os.environ.get("JANUS_FLOW_TEST_MODEL")
    if not path:
        pytest.skip("Set JANUS_FLOW_TEST_MODEL to the official processor/tokenizer files.")
    processor = VLChatProcessor.from_pretrained(path)
    processor.image_processor.image_size = 32
    processor.num_image_tokens = 4
    return processor


def test_native_processor_multiturn_labels_padding_and_text_only(processor):
    image = Image.new("RGB", (32, 32))
    records = [dict(pil_images=[image], conversations=[
        {"from": "human", "value": "<image> What color?"},
        {"from": "gpt", "value": "Black."},
        {"from": "human", "value": "Is it bright?"},
        {"from": "gpt", "value": "No."}]),
        dict(pil_images=[], question="Say hello.", answer="Hello.")]
    batch = UnderstandingCollator(processor, 4096)(records)
    assert (batch["labels"][batch["images_seq_mask"]] == -100).all()
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()
    answer = processor.tokenizer.decode(batch["labels"][0][batch["labels"][0] != -100].tolist())
    assert "Black." in answer and "No." in answer and "What" not in answer and "bright" not in answer
    assert (batch["labels"][0] == processor.tokenizer.eos_token_id).sum() == 2
    with pytest.raises(ValueError, match="exceeds"):
        UnderstandingCollator(processor, 5)(records)


def test_generation_native_prompt_and_aligned_crop(processor):
    batch = GenerationCollator(processor, 4096, True)([
        {"image": Image.new("RGB", (32, 32)), "prompt": "A black square."}])
    text = processor.apply_sft_template_for_multi_turn_prompts(
        [{"role": "User", "content": "A black square."}, {"role": "Assistant", "content": ""}],
        sft_format=processor.sft_format, system_prompt="")
    assert batch["input_ids"][0].tolist() == processor.tokenizer.encode(text + processor.image_start_tag)[:-1]
    assert batch["images"].shape == batch["repa_pixel_values"].shape == (1, 3, 32, 32)


def test_scheduler_resume_keeps_warmup_and_floor():
    args = FlowArguments(total_steps=20, warmup_steps=4, lr_scheduler="cosine", lr=1e-4, min_lr=1e-6)
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=args.lr)
    scheduler = make_scheduler(optimizer, args)
    assert optimizer.param_groups[0]["lr"] == 0
    for _ in range(9):
        optimizer.step(); scheduler.step()
    saved = copy.deepcopy(scheduler.state_dict())
    expected = []
    for _ in range(11):
        optimizer.step(); scheduler.step()
        expected.append(scheduler.get_last_lr())
    scheduler.load_state_dict(saved)
    for lr in expected:
        optimizer.step(); scheduler.step()
        assert scheduler.get_last_lr() == lr
    assert scheduler.get_last_lr()[0] == pytest.approx(args.min_lr)
