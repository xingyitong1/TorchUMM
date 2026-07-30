"""Data handling for OmniGen2 joint SFT.

The dataset deliberately supports only two public, stable schemas:
``generation`` is OmniGen2's official image-supervision JSONL and ``vqa`` is
the LLaVA conversation JSONL used by common visual-understanding datasets.
They are batched separately because one optimizes a diffusion loss and the
other a causal-LM loss.
"""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import torch
import yaml
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler


_SYSTEM_PROMPT = "You are a helpful assistant that generates high-quality images based on user instructions."


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def _read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return payload["data"]
    raise ValueError(f"{path} must contain a JSON list or a JSONL record per line.")


def load_sources(config_path: str | Path) -> list[dict[str, Any]]:
    """Load ``sources`` from a data YAML, including nested source YAML files."""
    config_path = Path(config_path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = _expand(yaml.safe_load(handle) or {})
    sources = config.get("sources", config.get("data", []))
    if not isinstance(sources, list) or not sources:
        raise ValueError("Data config requires a non-empty `sources` list.")

    output: list[dict[str, Any]] = []
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Every data source must be a mapping.")
        item = dict(source)
        raw_path = item.get("path")
        if not raw_path:
            raise ValueError("Every data source needs `path`.")
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = config_path.parent / path
        if path.suffix in {".yaml", ".yml"}:
            output.extend(load_sources(path))
            continue
        kind = str(item.get("kind", item.get("type", ""))).lower()
        if kind not in {"generation", "vqa"}:
            raise ValueError(f"Unsupported source kind `{kind}`; use `generation` or `vqa`.")
        weight = float(item.get("weight", item.get("ratio", 1.0)))
        if weight <= 0:
            raise ValueError("Every data-source `weight` must be positive.")
        image_root = Path(item.get("image_root", path.parent)).expanduser()
        if not image_root.is_absolute():
            image_root = config_path.parent / image_root
        for record in _read_records(path):
            record = dict(record)
            record["_kind"] = kind
            record["_image_root"] = str(image_root)
            record["_weight"] = weight
            output.append(record)
    return output


def _image_path(value: str, root: str) -> str:
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else Path(root) / path)


class OmniGen2JointDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        data_config: str | Path,
        tokenizer: Any,
        processor: Any,
        max_input_pixels: int | list[int] | None,
        max_output_pixels: int | None,
        max_side_length: int | None,
    ) -> None:
        from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2ImageProcessor

        self.records = load_sources(data_config)
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_input_pixels = max_input_pixels
        self.max_output_pixels = max_output_pixels
        self.max_side_length = max_side_length
        self.image_processor = OmniGen2ImageProcessor(vae_scale_factor=16, do_resize=True)
        self.indices_by_task: dict[str, list[int]] = defaultdict(list)
        source_weights: dict[str, list[float]] = defaultdict(list)
        for index, record in enumerate(self.records):
            task = str(record["_kind"])
            self.indices_by_task[task].append(index)
            source_weights[task].append(float(record["_weight"]))
        # A source's weight is an objective-mixing weight, not a multiplier
        # for its row count.  Otherwise a larger JSONL would silently dominate
        # a smaller source even when both YAML weights are 1.0.
        self.task_weights = {
            task: sum(weights) / len(weights) for task, weights in source_weights.items()
        }

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, path: str, max_pixels: int | None) -> torch.Tensor:
        image = Image.open(path).convert("RGB")
        return self.image_processor.preprocess(
            image, max_pixels=max_pixels, max_side_length=self.max_side_length
        )

    def _generation_prompt(self, instruction: str) -> str:
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

    def _generation_item(self, record: dict[str, Any]) -> dict[str, Any]:
        instruction = record.get("instruction")
        output = record.get("output_image")
        if not isinstance(instruction, str) or not isinstance(output, str):
            raise ValueError("Generation records require string `instruction` and `output_image`.")
        image_root = str(record["_image_root"])
        input_paths = record.get("input_images") or []
        if not isinstance(input_paths, list):
            raise ValueError("`input_images` must be a list when present.")
        if isinstance(self.max_input_pixels, list):
            index = min(max(len(input_paths) - 1, 0), len(self.max_input_pixels) - 1)
            max_input_pixels = self.max_input_pixels[index]
        else:
            max_input_pixels = self.max_input_pixels
        return {
            "task": "generation",
            "prompt": self._generation_prompt(instruction),
            "input_images": [
                self._load_image(_image_path(path, image_root), max_input_pixels)
                for path in input_paths
            ],
            "output_image": self._load_image(
                _image_path(output, image_root), self.max_output_pixels
            ),
        }

    @staticmethod
    def _conversation(record: dict[str, Any]) -> tuple[str, str]:
        turns = record.get("conversations")
        if not isinstance(turns, list):
            raise ValueError("VQA records require a `conversations` list.")
        question = next(
            (turn.get("value", "") for turn in turns if turn.get("from") in {"human", "user"}),
            "",
        )
        answer = next(
            (turn.get("value", "") for turn in reversed(turns) if turn.get("from") in {"gpt", "assistant"}),
            "",
        )
        if not isinstance(question, str) or not isinstance(answer, str) or not question or not answer:
            raise ValueError("VQA conversations need one user question and one assistant answer.")
        return question, answer

    def _vqa_item(self, record: dict[str, Any]) -> dict[str, Any]:
        question, answer = self._conversation(record)
        image_field = record.get("image", record.get("images", []))
        images = [image_field] if isinstance(image_field, str) else list(image_field or [])
        image_root = str(record["_image_root"])
        pil_images = [Image.open(_image_path(path, image_root)).convert("RGB") for path in images]
        content: list[dict[str, str]] = [{"type": "image"} for _ in pil_images]
        content.append({"type": "text", "text": question.replace("<image>", "")})
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = self.processor(
            text=[prompt], images=pil_images or None, padding=True, return_tensors="pt"
        )
        answer_ids = self.processor.tokenizer(
            answer, add_special_tokens=False, return_tensors="pt"
        ).input_ids.squeeze(0)
        return {
            "task": "vqa",
            "input_ids": model_inputs.input_ids.squeeze(0),
            "attention_mask": model_inputs.attention_mask.squeeze(0),
            "pixel_values": model_inputs.get("pixel_values"),
            "image_grid_thw": model_inputs.get("image_grid_thw"),
            "labels": answer_ids,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        return self._vqa_item(record) if record["_kind"] == "vqa" else self._generation_item(record)


class TaskBatchSampler(Sampler[list[int]]):
    """Yield homogeneous, weighted task batches in identical rank order.

    Each rank receives a disjoint slice of every task's examples.  Tasks are
    then sampled with replacement within an epoch, which makes YAML `weight`
    a genuine batch-level mixing ratio even when source JSONLs have different
    sizes.  The task-choice RNG is shared across ranks, keeping FSDP/DDP
    collectives aligned.
    """

    def __init__(
        self,
        dataset: OmniGen2JointDataset,
        batch_size: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _local_indices(self) -> dict[str, list[int]]:
        rng = random.Random(self.seed + self.epoch)
        output: dict[str, list[int]] = {}
        for task, indices in self.dataset.indices_by_task.items():
            shuffled = list(indices)
            rng.shuffle(shuffled)
            usable = len(shuffled) // self.world_size * self.world_size
            local = shuffled[:usable][self.rank:usable:self.world_size]
            if len(local) >= self.batch_size:
                output[task] = local
        return output

    def _steps_per_epoch(self) -> int:
        return sum(
            len(indices) // self.batch_size
            for indices in self._local_indices().values()
        )

    def __iter__(self) -> Iterator[list[int]]:
        indices_by_task = self._local_indices()
        positions = defaultdict(int)
        rng = random.Random(self.seed + self.epoch)
        tasks = list(indices_by_task)
        if not tasks:
            return
        weights = [self.dataset.task_weights[task] for task in tasks]
        for _ in range(self._steps_per_epoch()):
            task = rng.choices(tasks, weights=weights, k=1)[0]
            indices = indices_by_task[task]
            start = positions[task]
            yield [indices[(start + offset) % len(indices)] for offset in range(self.batch_size)]
            positions[task] = (start + self.batch_size) % len(indices)

    def __len__(self) -> int:
        return self._steps_per_epoch()


class OmniGen2JointCollator:
    def __init__(self, tokenizer: Any, max_text_tokens: int) -> None:
        self.tokenizer = tokenizer
        self.max_text_tokens = max_text_tokens

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        tasks = {item["task"] for item in batch}
        if len(tasks) != 1:
            raise RuntimeError("TaskBatchSampler must produce homogeneous batches.")
        task = tasks.pop()
        if task == "generation":
            prompts = [item["prompt"] for item in batch]
            tokenized = self.tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=self.max_text_tokens,
                return_tensors="pt",
            )
            return {
                "task": task,
                "input_ids": tokenized.input_ids,
                "attention_mask": tokenized.attention_mask,
                "input_images": [item["input_images"] or None for item in batch],
                "output_images": [item["output_image"] for item in batch],
            }

        pad_id = getattr(self.tokenizer, "pad_token_id", None) or getattr(self.tokenizer, "eos_token_id", 0)
        return {
            "task": task,
            "input_ids": pad_sequence([item["input_ids"] for item in batch], batch_first=True, padding_value=pad_id),
            "attention_mask": pad_sequence([item["attention_mask"] for item in batch], batch_first=True, padding_value=0),
            "labels": pad_sequence([item["labels"] for item in batch], batch_first=True, padding_value=-100),
            "pixel_values": _concat_optional(batch, "pixel_values"),
            "image_grid_thw": _concat_optional(batch, "image_grid_thw"),
            "pad_token_id": pad_id,
        }


def _concat_optional(batch: list[dict[str, Any]], key: str) -> torch.Tensor | None:
    tensors = [item[key] for item in batch if item.get(key) is not None]
    return torch.cat(tensors, dim=0) if tensors else None
