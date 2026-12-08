"""Create small native models/data for exercising the real SFT CLI.

Requires pytest only because the native tiny config is shared with test_flow.
No full model weights are required; pass the official tokenizer directory.
"""
import argparse
import json
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from PIL import Image

from test_flow import tiny_config, MultiModalityCausalLM, VLChatProcessor
from flow_data import generation_tokens


@torch.inference_mode()
def infer(checkpoint, fixture, output):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiModalityCausalLM.from_pretrained(checkpoint).to(device).eval()
    processor = VLChatProcessor.from_pretrained(checkpoint)
    vae = AutoencoderKL.from_pretrained(Path(fixture) / "vae").to(device).eval()
    ids, mask = generation_tokens(processor, ["A red square."])
    ids, mask = ids.to(device), mask.to(device)
    torch.manual_seed(123)
    z = torch.randn(1, 4, 4, 4, device=device)
    for step in range(4):
        v, _ = model.predict_velocity(ids, mask, z, torch.tensor([step / 4], device=device))
        z += v / 4
    pixels = vae.decode(z / vae.config.scaling_factor).sample
    assert torch.isfinite(pixels).all()
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    array = ((pixels[0].clamp(-1, 1).permute(1, 2, 0).cpu() + 1) * 127.5).byte().numpy()
    Image.fromarray(array).save(root / "generation.png")
    with Image.open(Path(fixture) / "0.png") as image:
        image = image.convert("RGB")
        prepared = processor(conversations=[
            {"role": "User", "content": "<image_placeholder> What color is this?"},
            {"role": "Assistant", "content": ""}], images=[image], force_batchify=True).to(device, dtype=torch.float32)
    embeds = model.prepare_inputs_embeds(**prepared)
    ids = model.language_model.generate(inputs_embeds=embeds, attention_mask=prepared.attention_mask,
                                         max_new_tokens=4, do_sample=False,
                                         pad_token_id=processor.pad_id, eos_token_id=processor.tokenizer.eos_token_id)
    (root / "understanding.json").write_text(json.dumps({"token_ids": ids.tolist()}, indent=2))
    print("PASS: checkpoint generation and understanding inference", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processor")
    parser.add_argument("--checkpoint")
    parser.add_argument("--fixture")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.checkpoint:
        if not args.fixture:
            parser.error("--checkpoint needs --fixture")
        infer(args.checkpoint, args.fixture, args.output)
        return
    if not args.processor:
        parser.error("Provide --processor to create fixtures or --checkpoint for inference")
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    processor = VLChatProcessor.from_pretrained(args.processor)
    processor.image_processor.image_size = 32
    processor.image_processor.min_size = 16
    processor.num_image_tokens = 4
    config = tiny_config()
    config.language_config.vocab_size = len(processor.tokenizer)
    model = MultiModalityCausalLM(config)
    model.save_pretrained(root / "model")
    processor.save_pretrained(root / "model")
    vae = AutoencoderKL(in_channels=3, out_channels=3,
                        down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4,
                        block_out_channels=(32, 32, 32, 32), layers_per_block=1,
                        latent_channels=4, norm_num_groups=8, sample_size=32, scaling_factor=0.13025)
    vae.save_pretrained(root / "vae")
    generation, understanding = [], []
    for i, color in enumerate(("red", "green", "blue", "black", "white", "yellow", "pink", "orange")):
        Image.new("RGB", (40 + i * 2, 36 + i), color).save(root / f"{i}.png")
        generation.append({"image": f"{i}.png", "caption": f"A {color} square."})
        understanding.append({"image": f"{i}.png", "question": "What color is this square?",
                              "answer": f"The square is {color}." + " It has one solid color." * (i % 3)})
    for name, records in (("generation", generation), ("understanding", understanding)):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


if __name__ == "__main__":
    main()
