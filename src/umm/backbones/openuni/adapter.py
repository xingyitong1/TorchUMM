"""OpenUni adapter backed by the official OpenUni repository."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image


class OpenUniBackbone:
    """Run OpenUni generation and image-conditioned inference in-process.

    OpenUni's public checkpoint is a state dict layered on top of the Hugging
    Face InternVL/SANA components declared by its model config.  The official
    repository is imported lazily so installing TorchUMM alone does not pull
    OpenUni's model-specific dependencies into every command.
    """

    name = "openuni"

    _DEFAULT_CHECKPOINT = (
        "checkpoints/openuni_b_internvl3_1b_sana_0_6b_512_hf_blip3o60k.pth"
    )

    def __init__(
        self,
        model_path: Optional[str] = None,
        openuni_root: Optional[str] = None,
        config_path: str = "configs/models/openuni_b_internvl3_1b_sana_0_6b_512_hf.py",
        checkpoint_path: Optional[str] = None,
        device: str = "cuda:0",
        torch_dtype: str = "bfloat16",
        seed: int = 42,
        output_dir: Optional[str] = None,
    ) -> None:
        repo_root = Path(__file__).resolve().parents[4]
        self.openuni_root = (
            Path(openuni_root).expanduser().resolve()
            if openuni_root
            else repo_root.parent / "OpenUni"
        )
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path or model_path
        if self.checkpoint_path is None:
            self.checkpoint_path = str(self.openuni_root / self._DEFAULT_CHECKPOINT)
        self._uses_default_checkpoint = checkpoint_path is None and model_path is None
        self.device = device
        self.torch_dtype = torch_dtype
        self.seed = seed
        self.output_dir = self._resolve_output_dir(
            output_dir or str(repo_root / "output" / "openuni_images")
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.default_generation_cfg: dict[str, Any] = {
            "cfg_scale": 4.5,
            "num_steps": 20,
            "height": 512,
            "width": 512,
            "progress_bar": False,
        }
        self.default_understanding_cfg: dict[str, Any] = {
            "max_new_tokens": 128,
            "do_sample": False,
            "image_size": 448,
        }

        self.model: Any = None
        self._config: Any = None
        self._generated_index = 0

    @staticmethod
    def _resolve_output_dir(path_value: str) -> Path:
        path = Path(path_value).expanduser()
        return path if path.is_absolute() else (Path.cwd() / path).resolve()

    @staticmethod
    def _resolve_dtype(name: str) -> torch.dtype:
        value = str(name).lower()
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        try:
            return mapping[value]
        except KeyError as exc:
            raise ValueError(f"Unsupported OpenUni torch_dtype: {name}") from exc

    def _resolve_rooted(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else (self.openuni_root / path).resolve()

    def _register_external_repo(self) -> None:
        root = self.openuni_root.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"OpenUni repository not found: {root}")
        root_text = str(root)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)

    def load(self, cfg: dict[str, Any]) -> None:
        """Apply config and load the official model once."""
        previous = (
            self.openuni_root,
            self.config_path,
            self.checkpoint_path,
            self.device,
            self.torch_dtype,
        )

        if isinstance(cfg.get("openuni_root"), str):
            old_root = self.openuni_root
            self.openuni_root = Path(cfg["openuni_root"]).expanduser().resolve()
            if self._uses_default_checkpoint and self.checkpoint_path == str(old_root / self._DEFAULT_CHECKPOINT):
                self.checkpoint_path = str(self.openuni_root / self._DEFAULT_CHECKPOINT)
        if isinstance(cfg.get("config_path"), str):
            self.config_path = cfg["config_path"]
        elif isinstance(cfg.get("model_config"), str):
            self.config_path = cfg["model_config"]

        checkpoint = cfg.get("checkpoint_path")
        if checkpoint is None:
            checkpoint = cfg.get("checkpoint")
        if checkpoint is None:
            checkpoint = cfg.get("model_path")
        if isinstance(checkpoint, str):
            self.checkpoint_path = checkpoint
            self._uses_default_checkpoint = False
        if isinstance(cfg.get("device"), str):
            self.device = cfg["device"]
        if isinstance(cfg.get("torch_dtype"), str):
            self.torch_dtype = cfg["torch_dtype"]
        if "seed" in cfg:
            self.seed = int(cfg["seed"])
        if isinstance(cfg.get("output_dir"), str):
            self.output_dir = self._resolve_output_dir(cfg["output_dir"])
            self.output_dir.mkdir(parents=True, exist_ok=True)
        for key, defaults in (
            ("generation_cfg", self.default_generation_cfg),
            ("understanding_cfg", self.default_understanding_cfg),
        ):
            value = cfg.get(key)
            if isinstance(value, dict):
                defaults.update(value)

        current = (
            self.openuni_root,
            self.config_path,
            self.checkpoint_path,
            self.device,
            self.torch_dtype,
        )
        if self.model is None or current != previous:
            self._build_model()

    def _build_model(self) -> None:
        self._register_external_repo()
        config_path = self._resolve_rooted(self.config_path)
        checkpoint_path = self._resolve_rooted(self.checkpoint_path)
        if not config_path.is_file():
            raise FileNotFoundError(f"OpenUni model config not found: {config_path}")
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"OpenUni checkpoint not found: {checkpoint_path}. "
                "Download one from the official wusize/openuni model repository."
            )

        target_device = torch.device(self.device)
        if target_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("OpenUni is configured for CUDA, but CUDA is unavailable.")

        from mmengine.config import Config
        from xtuner.model.utils import guess_load_checkpoint
        from xtuner.registry import BUILDER

        print(f"[openuni] loading config: {config_path}", flush=True)
        config = Config.fromfile(str(config_path))
        model = BUILDER.build(config.model)
        state_dict = guess_load_checkpoint(str(checkpoint_path))
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[openuni] missing checkpoint keys: {len(missing)}", flush=True)
        if unexpected:
            print(f"[openuni] unexpected checkpoint keys: {len(unexpected)}", flush=True)

        model = model.to(device=target_device, dtype=self._resolve_dtype(self.torch_dtype))
        model.eval()
        self._config = config
        self.model = model
        print("[openuni] model loaded", flush=True)

    def _ensure_loaded(self) -> None:
        if self.model is None:
            self.load({})

    def _model_device(self) -> torch.device:
        device = getattr(self.model, "device", None)
        return torch.device(device) if device is not None else torch.device(self.device)

    def _model_dtype(self) -> torch.dtype:
        dtype = getattr(self.model, "dtype", None)
        return dtype if isinstance(dtype, torch.dtype) else self._resolve_dtype(self.torch_dtype)

    @staticmethod
    def _image_tensor(
        image: Image.Image,
        size: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        import numpy as np

        image = image.convert("RGB").resize(size)
        values = torch.from_numpy(np.asarray(image)).permute(2, 0, 1).contiguous()
        return (values.to(device=device, dtype=dtype) / 255.0 * 2.0 - 1.0).unsqueeze(0)

    def _image_conditioned_prompts(
        self,
        instruction: str,
        cfg_prompt: str,
        token_count: int,
    ) -> list[str]:
        template = self.model.prompt_template
        image_tokens = (
            template["IMG_START_TOKEN"]
            + template["IMG_CONTEXT_TOKEN"] * token_count
            + template["IMG_END_TOKEN"]
        )
        prompts = []
        for text in (instruction, cfg_prompt):
            value = template["INSTRUCTION"].format(input=f"{image_tokens}\n{text}")
            if template.get("IMG_START_TOKEN_FOR_GENERATION", True):
                value += template["IMG_START_TOKEN"]
            prompts.append(value)
        return prompts

    def _tokenize(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.model.tokenizer(
            prompts,
            add_special_tokens=True,
            return_tensors="pt",
            padding=True,
        )
        device = self._model_device()
        return encoded.input_ids.to(device), encoded.attention_mask.to(device)

    def _num_images(self, cfg: dict[str, Any]) -> int:
        if "num_images_per_prompt" in cfg:
            count = int(cfg["num_images_per_prompt"])
        else:
            count = int(cfg.get("grid_size", 1)) ** 2
        if count < 1:
            raise ValueError("OpenUni num_images_per_prompt must be >= 1.")
        return count

    @staticmethod
    def _to_images(samples: Any) -> list[Image.Image]:
        if isinstance(samples, Image.Image):
            return [samples.convert("RGB")]
        if not torch.is_tensor(samples):
            raise TypeError(f"OpenUni returned unsupported image output: {type(samples)!r}")
        if samples.ndim == 3:
            samples = samples.unsqueeze(0)
        if samples.ndim != 4 or samples.shape[1] not in (1, 3, 4):
            raise ValueError(f"OpenUni returned unexpected image tensor shape: {tuple(samples.shape)}")
        samples = samples.detach().float().clamp(-1, 1)
        samples = (127.5 * samples + 128.0).to(torch.uint8).cpu().permute(0, 2, 3, 1).numpy()
        return [Image.fromarray(sample[..., :3], mode="RGB") for sample in samples]

    def _save_images(
        self,
        images: list[Image.Image],
        output_path: Optional[str],
        prefix: str,
    ) -> list[str]:
        explicit = Path(output_path).expanduser() if output_path else None
        if explicit is not None and not explicit.is_absolute():
            explicit = (Path.cwd() / explicit).resolve()
        paths: list[str] = []
        for index, image in enumerate(images):
            if explicit is not None and index == 0:
                path = explicit
            elif explicit is not None:
                suffix = explicit.suffix or ".png"
                path = explicit.with_name(f"{explicit.stem}_{index}{suffix}")
            else:
                path = self.output_dir / f"{prefix}_{self._generated_index:06d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path, format="PNG")
            paths.append(str(path.resolve()))
            self._generated_index += 1
        return paths

    def generation(
        self,
        prompt: str,
        output_path: Optional[str] = None,
        generation_cfg: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("OpenUni generation requires a non-empty prompt.")
        self._ensure_loaded()
        cfg = dict(self.default_generation_cfg)
        if generation_cfg:
            cfg.update(generation_cfg)

        conditions = self.model.prepare_text_conditions(prompt, cfg.get("cfg_prompt"))
        count = self._num_images(cfg)
        input_ids = torch.cat(
            [conditions["input_ids"][:1].expand(count, -1), conditions["input_ids"][1:].expand(count, -1)]
        )
        attention_mask = torch.cat(
            [conditions["attention_mask"][:1].expand(count, -1), conditions["attention_mask"][1:].expand(count, -1)]
        )
        generator = torch.Generator(device=str(self._model_device())).manual_seed(
            int(cfg.get("seed", self.seed))
        )
        with torch.inference_mode():
            samples = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                cfg_scale=float(cfg.get("cfg_scale", 4.5)),
                num_steps=int(cfg.get("num_steps", 20)),
                generator=generator,
                height=int(cfg.get("height", 512)),
                width=int(cfg.get("width", 512)),
                progress_bar=bool(cfg.get("progress_bar", False)),
            )
        images = self._to_images(samples)
        paths = self._save_images(images, output_path, "openuni_generated")
        return {"images": images, "image_paths": paths, "saved_paths": paths}

    def generate(self, batch: dict[str, Any], gen_cfg: dict[str, Any]) -> Any:
        return self.generation(
            prompt=batch.get("prompt"),
            output_path=batch.get("output_path"),
            generation_cfg=gen_cfg,
        )

    def editing(
        self,
        prompt: Optional[str] = None,
        images: Optional[list[str]] = None,
        output_path: Optional[str] = None,
        editing_cfg: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        cfg = dict(self.default_generation_cfg)
        if editing_cfg:
            cfg.update(editing_cfg)
        instruction = (prompt or cfg.get("instruction") or "Keep the image as it is.").strip()
        image_paths = images or []
        image_path = cfg.get("image_path") if not image_paths else image_paths[0]
        if not image_path:
            raise ValueError("OpenUni editing requires one input image.")
        source = Path(image_path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"OpenUni input image not found: {source}")

        height = int(cfg.get("height", 512))
        width = int(cfg.get("width", 512))
        device = self._model_device()
        pixel_values = self._image_tensor(
            Image.open(source).convert("RGB"), (width, height), device, self._model_dtype()
        )
        semantic = self.model.get_semantic_features(pixel_values)
        if isinstance(semantic, tuple):
            image_embeds, image_grid_thw = semantic[0], semantic[1]
        else:
            image_embeds, image_grid_thw = semantic, None

        cfg_prompt = str(cfg.get("cfg_prompt") or instruction)
        prompts = self._image_conditioned_prompts(instruction, cfg_prompt, image_embeds.shape[1])
        input_ids, attention_mask = self._tokenize(prompts)
        input_embeds = self.model.llm.get_input_embeddings()(input_ids)
        selected = input_ids == int(self.model.image_token_id)
        visual_embeds = image_embeds.expand(2, -1, -1).flatten(0, 1).to(input_embeds.device)
        if int(selected.sum()) != visual_embeds.shape[0]:
            raise ValueError(
                "OpenUni image token count does not match semantic features: "
                f"tokens={int(selected.sum())}, features={visual_embeds.shape[0]}"
            )
        input_embeds[selected] = visual_embeds

        count = self._num_images(cfg)
        input_embeds = input_embeds[:, None].expand(-1, count, -1, -1).flatten(0, 1)
        attention_mask = attention_mask[:, None].expand(-1, count, -1).flatten(0, 1)
        repeated_input_ids = input_ids[:, None].expand(-1, count, -1).flatten(0, 1)
        extra: dict[str, Any] = {}
        if image_grid_thw is not None:
            extra["image_grid_thw"] = image_grid_thw.expand(2 * count, -1)

        generator = torch.Generator(device=str(device)).manual_seed(int(cfg.get("seed", self.seed)))
        with torch.inference_mode():
            samples = self.model.generate(
                input_ids=repeated_input_ids,
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                cfg_scale=float(cfg.get("cfg_scale", 4.5)),
                num_steps=int(cfg.get("num_steps", 20)),
                generator=generator,
                height=height,
                width=width,
                progress_bar=bool(cfg.get("progress_bar", False)),
                **extra,
            )
        images_out = self._to_images(samples)
        paths = self._save_images(images_out, output_path, "openuni_edited")
        return {"images": images_out, "image_paths": paths, "saved_paths": paths}

    def edit(self, batch: dict[str, Any], edit_cfg: dict[str, Any]) -> Any:
        return self.editing(
            prompt=batch.get("prompt"),
            images=batch.get("images", []),
            output_path=batch.get("output_path"),
            editing_cfg=edit_cfg,
        )

    def _vision_values(self, pixel_values: torch.Tensor) -> torch.Tensor:
        values = (pixel_values + 1.0) / 2.0
        values = values - self.model.vit_mean.view(1, 3, 1, 1)
        return values / self.model.vit_std.view(1, 3, 1, 1)

    def understanding(
        self,
        prompt: Optional[str] = None,
        images: Optional[list[str]] = None,
        videos: Optional[list[str]] = None,
        understanding_cfg: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if videos:
            raise NotImplementedError("OpenUni does not support video understanding.")
        self._ensure_loaded()
        if not images:
            raise ValueError("OpenUni understanding requires one image.")
        if not hasattr(self.model.lmm, "conv_template"):
            raise NotImplementedError(
                "OpenUni understanding is currently implemented for InternVL3 variants only."
            )

        cfg = dict(self.default_understanding_cfg)
        if understanding_cfg:
            cfg.update(understanding_cfg)
        image_path = Path(images[0]).expanduser()
        if not image_path.is_file():
            raise FileNotFoundError(f"OpenUni input image not found: {image_path}")
        size = int(cfg.get("image_size", 448))
        pixel_values = self._image_tensor(
            Image.open(image_path).convert("RGB"), (size, size), self._model_device(), self._model_dtype()
        )
        pixel_values = self._vision_values(pixel_values)

        tokenizer = self.model.tokenizer
        lmm = self.model.lmm
        question = (prompt or "Describe this image.").strip()
        if "<image>" not in question:
            question = "<image>\n" + question
        template = lmm.conv_template.copy()
        template.system_message = lmm.system_message
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        image_tokens = (
            "<img>" + "<IMG_CONTEXT>" * int(lmm.num_image_token) + "</img>"
        )
        query = query.replace("<image>", image_tokens, 1)

        lmm.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        encoded = tokenizer(query, return_tensors="pt")
        input_ids = encoded.input_ids.to(self._model_device())
        attention_mask = encoded.attention_mask.to(self._model_device())
        eos_token_id = tokenizer.convert_tokens_to_ids(str(template.sep).strip())
        generate_cfg: dict[str, Any] = {
            "max_new_tokens": int(cfg.get("max_new_tokens", 128)),
            "do_sample": bool(cfg.get("do_sample", False)),
            "eos_token_id": eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "use_cache": True,
        }
        if generate_cfg["do_sample"]:
            generate_cfg["temperature"] = float(cfg.get("temperature", 1.0))
            generate_cfg["top_p"] = float(cfg.get("top_p", 1.0))

        with torch.inference_mode():
            output_ids = lmm.generate(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generate_cfg,
            )
        if output_ids.shape[1] > input_ids.shape[1]:
            output_ids = output_ids[:, input_ids.shape[1] :]
        text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
        separator = str(template.sep).strip()
        if separator:
            text = text.split(separator, 1)[0]
        return {"text": text.strip()}

    def understand(self, batch: dict[str, Any], understanding_cfg: dict[str, Any]) -> Any:
        return self.understanding(
            prompt=batch.get("prompt"),
            images=batch.get("images", []),
            videos=batch.get("videos", []),
            understanding_cfg=understanding_cfg,
        )
