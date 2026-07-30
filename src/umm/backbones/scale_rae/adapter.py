from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Optional

from PIL import Image


class ScaleRAEBackbone:
    name = "scale_rae"

    def __init__(
        self,
        model_path: str = "nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B",
        scale_rae_root: str | None = None,
        decoder_repo: str = "nyu-visionx/siglip2_decoder",
        seed: int = 42,
    ) -> None:
        repo_root = Path(__file__).resolve().parents[4]
        self.model_path = model_path
        self.scale_rae_root = (
            Path(scale_rae_root).expanduser()
            if scale_rae_root
            else repo_root.parent / "Scale-RAE"
        )
        self.decoder_repo = decoder_repo
        self.seed = seed
        self.default_generation_cfg: dict[str, Any] = {
            "guidance_level": 1.0,
            "max_new_tokens": 1024,
        }
        self.default_understanding_cfg: dict[str, Any] = {
            "guidance_level": 1.0,
            "max_new_tokens": 512,
        }

        self._cli: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._image_processor: Any = None
        self._special_token_ids: tuple[int, int, int] | None = None
        self._decoder_bundle: Any = None

    def load(self, cfg: dict[str, Any]) -> None:
        previous = (self.model_path, self.scale_rae_root, self.decoder_repo)
        self.model_path = str(cfg.get("model_path", self.model_path))
        self.scale_rae_root = Path(cfg.get("scale_rae_root", self.scale_rae_root)).expanduser()
        self.decoder_repo = str(cfg.get("decoder_repo", self.decoder_repo))
        self.seed = int(cfg.get("seed", self.seed))
        for name, defaults in (
            ("generation_cfg", self.default_generation_cfg),
            ("understanding_cfg", self.default_understanding_cfg),
        ):
            value = cfg.get(name)
            if isinstance(value, dict):
                defaults.update(value)

        if not (self.scale_rae_root / "inference" / "cli.py").is_file():
            raise FileNotFoundError(f"Scale-RAE inference CLI not found: {self.scale_rae_root / 'inference' / 'cli.py'}")
        if previous != (self.model_path, self.scale_rae_root, self.decoder_repo):
            self._reset_model()

    def generation(
        self,
        prompt: str,
        output_path: Optional[str] = None,
        generation_cfg: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected prompt as a non-empty string.")
        self._ensure_loaded()

        cfg = dict(self.default_generation_cfg)
        if generation_cfg:
            cfg.update(generation_cfg)
        self._cli.set_seed(int(cfg.get("seed", self.seed)))

        prompt_text = prompt.replace(self._cli.IMAGE_PLACEHOLDER, "")
        formatted_prompt = self._cli.build_prompt(prompt_text, model_config=self._model.config, with_image=False)
        input_ids = self._cli.tokenize_prompt(formatted_prompt, self._tokenizer, device=self._model.device)
        start_id, end_id, eos_id = self._special_token_ids

        with self._cli.torch.inference_mode():
            output_ids, image_embeds = self._model.generate(
                input_ids,
                images=None,
                **self._cli._common_gen_kwargs(
                    start_id,
                    end_id,
                    eos_id,
                    float(cfg.get("guidance_level", 1.0)),
                    int(cfg.get("max_new_tokens", 1024)),
                ),
            )

        images = self._cli.decode_image_embeds(self._model, image_embeds, self._ensure_decoder())
        if not images:
            raise RuntimeError("Scale-RAE generated no decodable image.")
        image = images[0].convert("RGB")
        saved_paths: list[str] = []
        if output_path:
            destination = Path(output_path).expanduser()
            destination.parent.mkdir(parents=True, exist_ok=True)
            image.save(destination)
            saved_paths.append(str(destination))

        return {
            "image": image,
            "images": [image],
            "image_paths": saved_paths,
            "text": self._tokenizer.decode(output_ids[0], skip_special_tokens=True),
        }

    def generate(self, batch: dict[str, Any], gen_cfg: dict[str, Any]) -> Any:
        return self.generation(
            prompt=batch.get("prompt"),
            output_path=batch.get("output_path"),
            generation_cfg=gen_cfg,
        )

    def understanding(
        self,
        prompt: Optional[str] = None,
        images: Optional[list[str]] = None,
        videos: Optional[list[str]] = None,
        understanding_cfg: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if videos:
            raise NotImplementedError("Scale-RAE does not currently support video understanding.")
        image_paths = images or []
        if not image_paths:
            raise ValueError("Scale-RAE understanding requires one image.")
        image_path = Path(image_paths[0]).expanduser()
        if not image_path.is_file():
            raise FileNotFoundError(f"Input image not found: {image_path}")
        self._ensure_loaded()

        cfg = dict(self.default_understanding_cfg)
        if understanding_cfg:
            cfg.update(understanding_cfg)
        self._cli.set_seed(int(cfg.get("seed", self.seed)))

        question = prompt.strip() if isinstance(prompt, str) and prompt.strip() else "Describe this image."
        image = self._cli.load_image_rgb(str(image_path))
        image_tensor, _ = self._cli.preprocess_single_image(
            image,
            self._image_processor,
            device=self._model.device,
            dtype=self._model.dtype,
        )
        formatted_prompt = self._cli.build_prompt(question, model_config=self._model.config, with_image=True)
        input_ids = self._cli.tokenize_prompt(formatted_prompt, self._tokenizer, device=self._model.device)
        start_id, end_id, eos_id = self._special_token_ids

        with self._cli.torch.inference_mode():
            output_ids, _ = self._model.generate(
                input_ids,
                images=image_tensor,
                **self._cli._common_gen_kwargs(
                    start_id,
                    end_id,
                    eos_id,
                    float(cfg.get("guidance_level", 1.0)),
                    int(cfg.get("max_new_tokens", 512)),
                ),
            )
        return {"text": self._tokenizer.decode(output_ids[0], skip_special_tokens=True)}

    def understand(self, batch: dict[str, Any], understanding_cfg: dict[str, Any]) -> Any:
        return self.understanding(
            prompt=batch.get("prompt"),
            images=batch.get("images", []),
            videos=batch.get("videos", []),
            understanding_cfg=understanding_cfg,
        )

    def editing(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Scale-RAE does not provide native image editing.")

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        root = self.scale_rae_root.resolve()
        inference_dir = root / "inference"
        for path in (str(inference_dir), str(root)):
            if path not in sys.path:
                sys.path.insert(0, path)

        spec = importlib.util.spec_from_file_location("_torchumm_scale_rae_cli", inference_dir / "cli.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to import Scale-RAE CLI from {inference_dir}")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)

        self._cli = cli
        self._tokenizer, self._model, self._image_processor, _ = cli.load_model(self.model_path)
        self._special_token_ids = cli.prepare_special_token_ids(self._tokenizer)
        self._model.eval()

    def _ensure_decoder(self) -> Any:
        if self._decoder_bundle is None:
            self._decoder_bundle = self._cli.build_decoder(
                self._model,
                model_path=self.model_path,
                decoder_repo_id=self.decoder_repo,
            )
        return self._decoder_bundle

    def _reset_model(self) -> None:
        self._cli = None
        self._tokenizer = None
        self._model = None
        self._image_processor = None
        self._special_token_ids = None
        self._decoder_bundle = None
