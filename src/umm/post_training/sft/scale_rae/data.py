"""Phase-3 Scale-RAE SFT data loading.

The official Stage-2 JSONL convention is retained: each row has an ``image``
and ``conversations``.  An assistant ``<image>`` denotes a generation target;
otherwise the row is visual understanding supervision.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
IMAGE_TOKEN = "<image>"
IMAGE_START_TOKEN = "<im_start>"
IMAGE_END_TOKEN = "<im_end>"


@dataclass(frozen=True)
class JsonlSource:
    path: Path
    image_folder: Path | None
    weight: float
    offsets: tuple[int, ...]

    @property
    def size(self) -> int:
        return len(self.offsets)

    def read(self, index: int) -> dict[str, Any]:
        with self.path.open("rb") as handle:
            handle.seek(self.offsets[index])
            row = json.loads(handle.readline())
        if not isinstance(row, dict):
            raise ValueError(f"Expected a JSON object in {self.path} at row {index + 1}.")
        return row


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def _offsets(path: Path) -> tuple[int, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"SFT JSONL file not found: {path}")
    result: list[int] = []
    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if line.strip():
                result.append(offset)
    if not result:
        raise ValueError(f"SFT JSONL file is empty: {path}")
    return tuple(result)


def sources_from_config(data_cfg: dict[str, Any], config_dir: Path) -> list[JsonlSource]:
    """Build one official source or an explicitly weighted source mixture."""
    has_single = data_cfg.get("data_path") is not None
    raw_sources = data_cfg.get("sources")
    if has_single and raw_sources is not None:
        raise ValueError("Use either `data.data_path` or `data.sources`, not both.")
    if has_single:
        raw_sources = [{
            "data_path": data_cfg["data_path"],
            "image_folder": data_cfg.get("image_folder"),
            "weight": 1.0,
        }]
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("`data` needs one `data_path` or a non-empty `sources` list.")

    sources: list[JsonlSource] = []
    for index, item in enumerate(raw_sources):
        if not isinstance(item, dict):
            raise ValueError(f"data.sources[{index}] must be a mapping.")
        value = item.get("data_path", item.get("path"))
        if not isinstance(value, str) or not value:
            raise ValueError(f"data.sources[{index}] needs `data_path`.")
        image_folder = item.get("image_folder")
        if image_folder is not None and not isinstance(image_folder, str):
            raise ValueError(f"data.sources[{index}].image_folder must be a string.")
        weight = float(item.get("weight", 1.0))
        if weight <= 0:
            raise ValueError(f"data.sources[{index}].weight must be positive.")
        path = _resolve_path(value, config_dir)
        sources.append(JsonlSource(
            path=path,
            image_folder=_resolve_path(image_folder, config_dir) if image_folder else None,
            weight=weight,
            offsets=_offsets(path),
        ))
    return sources


def _turn_role(turn: dict[str, Any]) -> str:
    raw = turn.get("role", turn.get("from"))
    if not isinstance(raw, str):
        raise ValueError("Every conversation turn needs `from`/`role`.")
    role = raw.lower()
    if role in {"human", "user"}:
        return "user"
    if role in {"gpt", "assistant"}:
        return "assistant"
    if role == "system":
        return "system"
    raise ValueError(f"Unsupported conversation role: {raw}")


def _turn_content(turn: dict[str, Any]) -> str:
    content = turn.get("content", turn.get("value"))
    if not isinstance(content, str):
        raise ValueError("Every conversation turn needs string `value`/`content`.")
    return content


def _image_path(value: Any, source: JsonlSource) -> Path:
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError("Phase-3 Scale-RAE SFT currently supports one image per row.")
        value = value[0]
    if not isinstance(value, str) or not value:
        raise ValueError("Generation and visual-understanding rows require `image`.")
    path = Path(value).expanduser()
    if not path.is_absolute():
        if source.image_folder is None:
            raise ValueError(
                f"Relative image path `{value}` needs image_folder in source {source.path}."
            )
        path = source.image_folder / path
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    return path


class ScaleRAESFTDataset(Dataset[dict[str, torch.Tensor]]):
    """JSONL SFT dataset with deterministic weighted source sampling per epoch."""

    def __init__(
        self,
        sources: Sequence[JsonlSource],
        tokenizer: Any,
        image_processor: Any,
        max_length: int,
        seed: int,
        samples_per_epoch: int | None = None,
        wrap_image_tokens: bool = False,
    ) -> None:
        self.sources = tuple(sources)
        self.seed = int(seed)
        self.epoch = 0
        self.max_length = int(max_length)
        self.image_processor = image_processor
        self.wrap_image_tokens = bool(wrap_image_tokens)
        self.tokens_per_image = int(getattr(image_processor, "crop_size", {}).get("height", 0))
        # Scale-RAE's token count is model-defined, not crop size. The trainer
        # replaces this after reading the model config.
        self.tokens_per_image = 0
        self._set_tokenizer(tokenizer)
        self.length = int(samples_per_epoch or sum(source.size for source in self.sources))
        if self.length < 1:
            raise ValueError("samples_per_epoch must be positive.")
        self._weights = tuple(source.weight for source in self.sources)

    def _set_tokenizer(self, tokenizer: Any) -> None:
        self.tokenizer = copy.deepcopy(tokenizer)
        self.tokenizer.padding_side = "right"
        if getattr(self.tokenizer, "pad_token", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.model_max_length = self.max_length
        self.tokenizer.add_tokens([IMAGE_TOKEN], special_tokens=True)
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        image_start_id = self.tokenizer.convert_tokens_to_ids(IMAGE_START_TOKEN)
        image_end_id = self.tokenizer.convert_tokens_to_ids(IMAGE_END_TOKEN)
        if image_start_id == self.tokenizer.unk_token_id or image_end_id == self.tokenizer.unk_token_id:
            raise ValueError("Scale-RAE Qwen tokenizer is missing image start/end special tokens.")
        self.unmask_token_ids = {198, image_start_id, image_end_id}
        self.tokenizer.chat_template = (
            "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' "
            "+ message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}"
        )

    def set_tokens_per_image(self, value: int) -> None:
        if value < 1:
            raise ValueError("Scale-RAE model must expose a positive vision token count.")
        self.tokens_per_image = int(value)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def _select_row(self, index: int) -> tuple[JsonlSource, dict[str, Any]]:
        if len(self.sources) == 1:
            source = self.sources[0]
            return source, source.read(index % source.size)
        rng = random.Random(self.seed + self.epoch * 1_000_003 + int(index))
        source = rng.choices(self.sources, weights=self._weights, k=1)[0]
        return source, source.read(rng.randrange(source.size))

    def _tokenize(self, turns: Sequence[dict[str, str]]) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids = list(self.tokenizer.apply_chat_template([
            {"role": "system", "content": "You are a helpful assistant."}
        ]))
        labels = [IGNORE_INDEX] * len(input_ids)
        for turn in turns:
            encoded = list(self.tokenizer.apply_chat_template([turn]))
            input_ids.extend(encoded)
            labels.extend(encoded if turn["role"] == "assistant" else [IGNORE_INDEX] * len(encoded))
        for index, token_id in enumerate(input_ids):
            if token_id in self.unmask_token_ids:
                labels[index] = token_id
            if token_id == self.image_token_id:
                input_ids[index] = IMAGE_TOKEN_INDEX
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

    def _format_image_tokens(self, turns: Sequence[dict[str, str]]) -> list[dict[str, str]]:
        if not self.wrap_image_tokens:
            return list(turns)
        replacement = f"{IMAGE_START_TOKEN}{IMAGE_TOKEN}{IMAGE_END_TOKEN}"
        return [
            {"role": turn["role"], "content": turn["content"].replace(IMAGE_TOKEN, replacement)}
            for turn in turns
        ]

    def _row_to_sample(self, source: JsonlSource, row: dict[str, Any]) -> dict[str, torch.Tensor]:
        raw_turns = row.get("conversations")
        if not isinstance(raw_turns, list) or not raw_turns:
            raise ValueError(f"Row in {source.path} needs non-empty `conversations`.")
        turns = [{"role": _turn_role(turn), "content": _turn_content(turn)} for turn in raw_turns]
        assistant_image_count = sum(
            turn["content"].count(IMAGE_TOKEN) for turn in turns if turn["role"] == "assistant"
        )
        user_image_count = sum(
            turn["content"].count(IMAGE_TOKEN) for turn in turns if turn["role"] == "user"
        )
        has_image = row.get("image") not in (None, "", "None", "none")
        is_generation = assistant_image_count > 0

        if is_generation:
            if assistant_image_count != 1 or user_image_count:
                raise ValueError(
                    "A generation row needs exactly one assistant `<image>` and no input `<image>`. "
                    "Image editing is not supported by Scale-RAE."
                )
            image_path = _image_path(row.get("image"), source)
        elif has_image:
            if user_image_count == 0:
                for turn in turns:
                    if turn["role"] == "user":
                        turn["content"] = f"{IMAGE_TOKEN}\\n{turn['content']}"
                        user_image_count = 1
                        break
            if user_image_count != 1:
                raise ValueError("A visual-understanding row needs exactly one user `<image>`.")
            image_path = _image_path(row.get("image"), source)
        else:
            if user_image_count:
                raise ValueError("A row with user `<image>` needs an `image` field.")
            image_path = None

        input_ids, labels = self._tokenize(self._format_image_tokens(turns))
        answer_token_mask = input_ids.eq(IMAGE_TOKEN_INDEX) & labels.ne(IGNORE_INDEX)
        image_count = int(input_ids.eq(IMAGE_TOKEN_INDEX).sum())
        if is_generation and (image_count != 1 or int(answer_token_mask.sum()) != 1):
            raise ValueError("Generation row did not produce exactly one assistant image token.")
        if not is_generation and image_count > 1:
            raise ValueError("Phase-3 Scale-RAE SFT currently supports one input image per row.")
        expanded_length = input_ids.numel() + image_count * (self.tokens_per_image - 1)
        if expanded_length > self.max_length:
            raise ValueError(
                f"Sample expands to {expanded_length} tokens, exceeding data.max_length={self.max_length}."
            )

        if image_path is None:
            height = int(self.image_processor.crop_size["height"])
            width = int(self.image_processor.crop_size["width"])
            image = torch.zeros((3, height, width), dtype=torch.float32)
        else:
            with Image.open(image_path) as source_image:
                image = self.image_processor.preprocess(
                    source_image.convert("RGB"), return_tensors="pt"
                )["pixel_values"][0]
        return {
            "input_ids": input_ids,
            "labels": labels,
            "answer_token_mask": answer_token_mask,
            "answer_img_mask": torch.tensor([is_generation], dtype=torch.bool),
            "images": image,
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        source, row = self._select_row(index)
        return self._row_to_sample(source, row)


class ScaleRAESFTCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, rows: Iterable[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        items = list(rows)
        input_ids = pad_sequence(
            [item["input_ids"] for item in items], batch_first=True, padding_value=self.pad_token_id
        )
        labels = pad_sequence(
            [item["labels"] for item in items], batch_first=True, padding_value=IGNORE_INDEX
        )
        answer_token_mask = pad_sequence(
            [item["answer_token_mask"] for item in items], batch_first=True, padding_value=False
        )
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": input_ids.ne(self.pad_token_id),
            "answer_token_mask": answer_token_mask,
            "answer_img_mask": torch.stack([item["answer_img_mask"] for item in items]),
            "images": torch.stack([item["images"] for item in items]),
        }
