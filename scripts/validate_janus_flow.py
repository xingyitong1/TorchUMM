"""Validate released JanusFlow weights against the existing inference adapter.

Run reference and compare in separate processes to isolate the two janus source
trees. Reference uses the unmodified backbone implementation; compare uses SFT.
All weights, example data and reports are external to the source tree.
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from umm.backbones.janus_flow.adapter import JanusFlowBackbone


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_checkpoints(args):
    """Report file identity and, if necessary, numerical tensor differences."""
    from safetensors import safe_open
    torch.set_num_threads(4)
    left, right = Path(args.reference), Path(args.model_path)
    files = sorted([*left.glob("*.safetensors"), *left.glob("ema/*.safetensors")])
    assert files, f"No safetensors in {left}"
    report = {"reference": str(left), "resumed": str(right), "files": []}
    for source in files:
        name = str(source.relative_to(left))
        target = right / name
        assert target.is_file(), target
        first, second = file_sha256(source), file_sha256(target)
        item = {"name": name, "reference_sha256": first, "resumed_sha256": second,
                "file_equal": first == second, "tensor_equal": True, "differences": []}
        if first != second:
            with safe_open(source, framework="pt") as a, safe_open(target, framework="pt") as b:
                assert set(a.keys()) == set(b.keys())
                for key in a.keys():
                    x, y = a.get_tensor(key), b.get_tensor(key)
                    if not torch.equal(x, y):
                        delta = x.float() - y.float()
                        item["tensor_equal"] = False
                        item["differences"].append({"key": key, "max_abs": delta.abs().max().item(),
                                                     "rms": delta.square().mean().sqrt().item()})
        report["files"].append(item)
    report["all_tensors_equal"] = all(item["tensor_equal"] for item in report["files"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    assert report["all_tensors_equal"], "Resume differs; inspect per-tensor diagnostics."


def tensor_stats(value):
    value = value.float()
    return {"mean": value.mean().item(), "std": value.std().item(),
            "min": value.min().item(), "max": value.max().item(),
            "finite": bool(torch.isfinite(value).all())}


@torch.inference_mode()
def evaluate_losses(args):
    """Same examples, posterior draws, noise and times before/after SFT."""
    native = ROOT / "src/umm/post_training/sft/Janus"
    sys.path.insert(0, str(native))
    sys.path.insert(0, str(native / "train"))
    from janus.janusflow.models import MultiModalityCausalLM, VLChatProcessor
    from diffusers import AutoencoderKL
    from flow_data import FlowDataset, GenerationCollator, UnderstandingCollator
    model, loading = MultiModalityCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float32, output_loading_info=True)
    assert not any(loading[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), loading
    loading = {key: sorted(value) if isinstance(value, set) else value for key, value in loading.items()}
    model.cuda().eval()
    vae = AutoencoderKL.from_pretrained(args.vae_path, torch_dtype=torch.float32).cuda().eval()
    processor = VLChatProcessor.from_pretrained(args.model_path)
    data = Path(args.data_root)
    generation = FlowDataset(str(data / "generation.jsonl"), image_size=384, generation=True)
    understanding = FlowDataset(str(data / "understanding.jsonl"))
    gen_collate = GenerationCollator(processor, 4096, False)
    und_collate = UnderstandingCollator(processor, 4096)
    report = {"model_path": args.model_path, "loading": loading,
              "seed": 123, "times": [0.2, 0.5, 0.8], "generation": [], "understanding": []}
    for index in range(len(generation)):
        batch = {k: v.cuda() for k, v in gen_collate([generation[index]]).items()}
        torch.manual_seed(123 + index)
        latents = (vae.encode(batch.pop("images")).latent_dist.sample() * vae.config.scaling_factor).bfloat16()
        noise = torch.randn_like(latents.float())
        losses = []
        for time in report["times"]:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(task="generation", **batch, latents=latents, noise=noise,
                             timesteps=torch.tensor([time], device="cuda"))["flow_sum"]
            losses.append(loss.item())
        report["generation"].append({"index": index, "flow": losses})
    for index in range(len(understanding)):
        batch = {k: v.cuda() for k, v in und_collate([understanding[index]]).items()}
        count = (batch["labels"][:, 1:] != -100).sum().item()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(task="understanding", **batch)["ce_sum"]
        report["understanding"].append({"index": index, "ce_sum": loss.item(), "answer_tokens": count})
    report["mean_flow"] = sum(sum(r["flow"]) for r in report["generation"]) / (len(generation) * len(report["times"]))
    report["mean_ce"] = sum(r["ce_sum"] for r in report["understanding"]) / sum(r["answer_tokens"] for r in report["understanding"])
    report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("reference", "compare", "checkpoint", "evaluate", "resume"), required=True)
    parser.add_argument("--model_path", default=str(ROOT / "pretrained_models/JanusFlow-1.3B"))
    parser.add_argument("--vae_path", default=str(ROOT / "pretrained_models/sdxl-vae"))
    parser.add_argument("--data_root", default=str(ROOT / "output/janus_flow/full-validation"))
    parser.add_argument("--reference", default=str(ROOT / "output/janus_flow/full-validation/reference"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.mode == "evaluate":
        evaluate_losses(args)
        return
    if args.mode == "resume":
        compare_checkpoints(args)
        return
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    native = (ROOT / "src/umm/backbones/janus_flow/Janus" if args.mode == "reference"
              else ROOT / "src/umm/post_training/sft/Janus")
    adapter = JanusFlowBackbone(model_path=args.model_path, janus_root=str(native), vae_path=args.vae_path)
    adapter.load({})
    model = adapter.model
    report = {"mode": args.mode, "model_path": args.model_path, "native_source": str(native)}
    if args.mode != "checkpoint":
        with (Path(args.model_path) / "model.safetensors").open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(size))
        original = {k: v for k, v in header.items() if k != "__metadata__"}
        current = model.state_dict()
        missing, unexpected = sorted(set(original) - set(current)), sorted(set(current) - set(original))
        mismatched = [k for k in original.keys() & current.keys() if original[k]["shape"] != list(current[k].shape)]
        report["native_keys"] = {"count": len(original), "missing": missing,
                                 "unexpected": unexpected, "mismatched_shapes": mismatched}
        assert not missing and not unexpected and not mismatched, report["native_keys"]

    prompt = "A red ceramic teapot on a wooden table, soft daylight."
    cases = []
    handles = []
    if args.mode == "reference":
        state = {"step": -1}
        def encoder_inputs(module, inputs):
            state["step"] += 1
            if state["step"] in (0, 15, 29):
                cases.append({"step": state["step"], "z": inputs[0].cpu().clone(),
                              "encoded_time": inputs[1].cpu().clone()})
        def decoder_output(module, inputs, value):
            if state["step"] in (0, 15, 29):
                cases[-1]["velocity"] = value.cpu().clone()
        handles = [model.vision_gen_enc_model.register_forward_pre_hook(encoder_inputs),
                   model.vision_gen_dec_model.register_forward_hook(decoder_output)]
    if args.mode in ("reference", "checkpoint"):
        adapter.generation(prompt, str(output / "generation.png"),
                           {"parallel_size": 1, "num_inference_steps": 30, "cfg_weight": 2.0})
        for handle in handles:
            handle.remove()
    if args.mode == "reference":
        ids = torch.tensor(adapter.tokenizer.encode(adapter._build_generation_prompt(prompt)))
        ids = torch.stack([ids, ids])
        ids[1, 1:] = adapter.vl_chat_processor.pad_id
        ids = ids[:, :-1]
        mask = torch.ones_like(ids)
        mask[1, 1:] = 0
        torch.save({"input_ids": ids, "attention_mask": mask, "cases": cases}, output / "velocities.pt")
    if args.mode == "compare":
        reference = torch.load(Path(args.reference) / "velocities.pt", weights_only=True)
        report["velocity_comparison"] = []
        for case in reference["cases"]:
            predicted, _ = model.predict_velocity(reference["input_ids"].cuda(),
                                                  reference["attention_mask"].cuda(), case["z"].cuda(),
                                                  # Preserve the exact encoder input. FP32 division
                                                  # and multiplication can perturb 968 by 6e-5;
                                                  # that is a different sinusoidal time embedding.
                                                  case["encoded_time"].double().cuda() / 1000)
            expected = case["velocity"].cuda()
            delta = predicted.float() - expected.float()
            report["velocity_comparison"].append({"step": case["step"], "max_abs": delta.abs().max().item(),
                                                  "relative_rms": (delta.square().mean().sqrt() /
                                                    expected.float().square().mean().sqrt().clamp_min(1e-8)).item()})
        # Persist diagnostics even if a numerical assertion fails.
        (output / "report.json").write_text(json.dumps(report, indent=2))
        assert all(item["max_abs"] == 0 for item in report["velocity_comparison"]), report

    rows = [json.loads(line) for line in (Path(args.data_root) / "understanding.jsonl").read_text().splitlines()]
    answers = []
    for row in rows[:3]:
        question = row["conversations"][0]["value"].replace("<image>", "").strip()
        answer = adapter.understanding(question, images=[row["image"]],
                                       understanding_cfg={"max_new_tokens": 128, "do_sample": False})["text"]
        answers.append({"question": question, "answer": answer,
                        "reference_answer": row["conversations"][1]["value"]})
    report["answers"] = answers
    if args.mode == "compare":
        previous = json.loads((Path(args.reference) / "report.json").read_text())
        assert [r["answer"] for r in previous["answers"]] == [r["answer"] for r in answers]
        report["understanding_matches_reference"] = True

        sys.path.insert(0, str(ROOT / "src/umm/post_training/sft/Janus/train"))
        from flow_data import FlowDataset
        dataset = FlowDataset(str(Path(args.data_root) / "generation.jsonl"), image_size=384, generation=True)
        crop = dataset[0]["image"]
        pixels = (TF.to_tensor(crop) * 2 - 1)[None].cuda()
        vae = adapter.vae.float()
        posterior = vae.encode(pixels).latent_dist
        torch.manual_seed(123)
        clean = posterior.sample() * vae.config.scaling_factor
        decoded = vae.decode(posterior.mode()).sample
        report["vae"] = {"scaling_factor": vae.config.scaling_factor, "shape": list(clean.shape),
                         "scaled_latent": tensor_stats(clean), "reconstruction": tensor_stats(decoded),
                         "reconstruction_mse": (decoded - pixels).square().mean().item()}
        assert report["vae"]["scaled_latent"]["finite"] and report["vae"]["reconstruction"]["finite"]
        crop.save(output / "vae-input.png")
        array = ((decoded[0].clamp(-1, 1).permute(1, 2, 0).cpu() + 1) * 127.5).byte().numpy()
        Image.fromarray(array).save(output / "vae-reconstruction.png")
    report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
