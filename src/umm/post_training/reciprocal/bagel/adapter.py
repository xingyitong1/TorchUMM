"""TorchUMM inference/evaluation adapter for reciprocal BAGEL checkpoints."""

import json
import os
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from PIL import Image

from ..config import MethodConfig
from .loading import build_model
from .inference import generate
from .data import image_tensor


class ReciprocalBagelBackbone:
    name = "bagel_reciprocal"

    def load(self, cfg):
        checkpoint = Path(cfg["checkpoint_path"])
        if not (checkpoint / "complete.json").exists():
            raise ValueError(f"Checkpoint is not complete: {checkpoint}")
        saved = json.loads((checkpoint / "config.json").read_text())
        method = MethodConfig(**saved.get("method", {}))
        self.model, self.vae, self.tokenizer = build_model(cfg.get("model_path", saved["model_path"]), method, dtype=torch.bfloat16)
        state = {"model": self.model.state_dict()}
        # Evaluation workers may own independent process groups; each loads a
        # complete inference model without cross-worker collectives.
        dcp.load_state_dict(state, storage_reader=dcp.FileSystemReader(checkpoint / "shards"), no_dist=True)
        self.model.load_state_dict(state["model"], strict=True)
        del state
        self.device = torch.device(cfg.get("device", f"cuda:{os.environ.get('LOCAL_RANK', 0)}"))
        torch.cuda.set_device(self.device)
        self.model.to(self.device).eval()
        self.vae.to(self.device).eval()
        self.vit_edge = saved.get("data", {}).get("vit_edge", 448)
        self.seed = cfg.get("seed", 42)
        self.sample_index = 0
        self.defaults = cfg.get("generation_cfg", {})
        self.understanding_defaults = cfg.get("understanding_cfg", {})

    def generation(self, prompt, output_path=None, generation_cfg=None):
        cfg = {**self.defaults, **(generation_cfg or {})}
        seed = cfg.get("seed", self.seed + self.sample_index)
        self.sample_index += 1
        height, width = cfg.get("image_shapes", (cfg.get("height", 512), cfg.get("width", 512)))
        image = generate(self.model, self.vae, self.tokenizer, prompt, height=height, width=width,
                         vit_edge=self.vit_edge, steps=cfg.get("num_timesteps", 50),
                         cfg_scale=cfg.get("cfg_text_scale", 4.0), solver=cfg.get("solver", "euler"),
                         seed=seed, timestep_shift=cfg.get("timestep_shift"))
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            image.save(output_path)
        return {"image": image}

    def understanding(self, prompt=None, images=None, videos=None, understanding_cfg=None):
        options = {**self.understanding_defaults, **(understanding_cfg or {})}
        if videos:
            raise NotImplementedError("The reciprocal adapter currently handles image understanding")
        image_list = []
        for path in images or []:
            with Image.open(path) as image:
                image_list.append(image.convert("RGB"))
        if options.get("think", False):
            from inferencer import VLM_THINK_SYSTEM_PROMPT
            prompt = VLM_THINK_SYSTEM_PROMPT + "\n" + (prompt or "")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            text = self.model.chat(
                self.tokenizer, self.model.special_tokens,
                lambda image: image_tensor(image, self.vit_edge, self.model.vit_patch_size),
                image_list, prompt or "", max_length=options.get("max_think_token_n", 1000),
                do_sample=options.get("do_sample", False), temperature=options.get("text_temperature", 0.3),
            )
        return {"text": text}

    def editing(self, **kwargs):
        raise NotImplementedError("Reciprocal training defines text-to-image generation and VQA; editing needs an explicit conditioning recipe")
