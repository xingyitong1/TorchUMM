"""JSON/JSONL inputs for native JanusFlow SFT, independent of TorchUMM."""
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF, InterpolationMode


class FlowDataset(Dataset):
    def __init__(self, manifest, image_root=None, image_size=384, seed=42, generation=False):
        path = Path(manifest).expanduser().resolve()
        with path.open() as stream:
            self.records = [json.loads(line) for line in stream if line.strip()] if path.suffix == ".jsonl" else json.load(stream)
        if not isinstance(self.records, list) or not self.records:
            raise ValueError(f"Expected a nonempty JSON list/JSONL: {path}")
        self.root = Path(image_root).expanduser().resolve() if image_root else path.parent
        self.image_size, self.seed, self.generation = image_size, seed, generation
        self.epoch = 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = dict(self.records[index])
        paths = record.get("image", record.get("images", []))
        paths = [paths] if isinstance(paths, str) else paths
        images = []
        for path in paths:
            with Image.open(self.root / path) as image:
                images.append(image.convert("RGB"))
        if self.generation:
            if len(images) != 1:
                raise ValueError("Generation records require one image.")
            prompt = record.get("prompt", record.get("caption"))
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Generation records require a nonempty prompt or caption.")
            image = TF.resize(images[0], self.image_size, InterpolationMode.BICUBIC)
            # Deterministic per sample/epoch, including worker prefetch and resume.
            generator = torch.Generator().manual_seed(self.seed + self.epoch * len(self) + index)
            top = torch.randint(image.height - self.image_size + 1, (), generator=generator).item()
            left = torch.randint(image.width - self.image_size + 1, (), generator=generator).item()
            image = TF.crop(image, top, left, self.image_size, self.image_size)
            return {"image": image, "prompt": prompt}
        record["pil_images"] = images
        return record


def generation_tokens(processor, prompts):
    sequences = []
    for prompt in prompts:
        text = processor.apply_sft_template_for_multi_turn_prompts(
            [{"role": "User", "content": prompt}, {"role": "Assistant", "content": ""}],
            sft_format=processor.sft_format, system_prompt="",
        )
        ids = processor.tokenizer.encode(text + processor.image_start_tag)
        if ids[-1] != processor.image_start_id:
            raise ValueError("Expected a single final generation boundary token.")
        sequences.append(ids[:-1])  # official inference replaces this token by t_emb
    length = max(map(len, sequences))
    ids = torch.full((len(sequences), length), processor.pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, sequence in enumerate(sequences):
        ids[i, -len(sequence):] = torch.tensor(sequence)
        mask[i, -len(sequence):] = 1
    return ids, mask


def drop_condition(input_ids, attention_mask, pad_id, probability):
    """Keep BOS and absolute positions, exactly as the official CFG branch."""
    ids, mask = input_ids.clone(), attention_mask.clone()
    dropped = torch.rand(ids.shape[0], device=ids.device) < probability
    for i in dropped.nonzero().flatten():
        bos = mask[i].nonzero()[0, 0]
        ids[i, bos + 1:] = pad_id
        mask[i, bos + 1:] = 0
    return ids, mask


class GenerationCollator:
    def __init__(self, processor, max_length, repa):
        self.processor, self.max_length, self.repa = processor, max_length, repa

    def __call__(self, records):
        ids, mask = generation_tokens(self.processor, [r["prompt"] for r in records])
        images = [r["image"] for r in records]
        n_visual = (images[0].height // 16) ** 2 + 1
        if ids.shape[1] + n_visual > self.max_length:
            raise ValueError("Generation prompt + image exceeds max_length; shorten the prompt.")
        batch = {"input_ids": ids, "attention_mask": mask,
                 "images": torch.stack([TF.to_tensor(image) * 2 - 1 for image in images])}
        if self.repa:
            batch["repa_pixel_values"] = self.processor.image_processor(images, return_tensors="pt").pixel_values
        return batch


def understanding_example(processor, record, max_length):
    images = record["pil_images"]
    turns = record.get("conversations", record.get("messages"))
    if turns is None:
        turns = [{"role": "User", "content": record["question"]},
                 {"role": "Assistant", "content": record["answer"]}]
    roles = {"human": "User", "user": "User", "gpt": "Assistant", "assistant": "Assistant", "system": "System"}
    conversation, system = [], processor.system_prompt
    for turn in turns:
        role = turn.get("role", turn.get("from"))
        role = roles.get(role, role)
        content = turn.get("content", turn.get("value"))
        if not isinstance(content, str):
            raise ValueError("Each conversation turn must contain text.")
        content = content.replace("<image>", processor.image_tag)
        if role == "System" and not conversation:
            system = content
        elif role in ("User", "Assistant"):
            expected = "User" if len(conversation) % 2 == 0 else "Assistant"
            if role != expected or not content.strip():
                raise ValueError("Expected alternating nonempty User/Assistant turns.")
            conversation.append({"role": role, "content": content})
        else:
            raise ValueError(f"Unsupported conversation role: {role}")
    if not conversation or conversation[-1]["role"] != "Assistant":
        raise ValueError("SFT conversations must end with an assistant answer.")
    count = sum(turn["content"].count(processor.image_tag) for turn in conversation)
    if count == 0 and images:
        conversation[0]["content"] = (processor.image_tag + "\n") * len(images) + conversation[0]["content"]
        count = len(images)
    if count != len(images):
        raise ValueError("Image placeholders and provided images must match.")

    def render(turns):
        return processor.apply_sft_template_for_multi_turn_prompts(
            turns, sft_format=processor.sft_format, system_prompt=system,
        )

    text = render(conversation)
    spans = []
    for i in range(1, len(conversation), 2):
        prefix = render(conversation[:i] + [{"role": "Assistant", "content": ""}])
        completed = render(conversation[:i + 1])
        if not text.startswith(prefix) or not text.startswith(completed):
            raise ValueError("Chat template must preserve turn prefixes for answer masking.")
        spans.append((len(prefix), len(completed)))
    encoded = processor.tokenizer(text, return_offsets_mapping=True)
    labels = [token if end > start and any(start >= lo and end <= hi for lo, hi in spans) else -100
              for token, (start, end) in zip(encoded.input_ids, encoded.offset_mapping)]
    # Expand the exact same image spans as the native processor, masking BOI too.
    expanded_labels = []
    for token, label in zip(encoded.input_ids, labels):
        if token == processor.image_id:
            expanded_labels.extend([-100] * (processor.num_image_tokens + 2 + int(processor.add_special_token)))
        else:
            expanded_labels.append(label)
    prepared = processor(prompt=text, images=images, force_batchify=False)
    if len(prepared.input_ids) != len(expanded_labels):
        raise ValueError("Tokenizer/processor expansion differs from the label mask.")
    if len(expanded_labels) > max_length:
        raise ValueError("Understanding sample exceeds max_length; filter/shorten it without cutting image spans.")
    if not any(label != -100 for label in expanded_labels[1:]):
        raise ValueError("Understanding sample has no supervised answer tokens.")
    return prepared, torch.tensor(expanded_labels)


class UnderstandingCollator:
    def __init__(self, processor, max_length):
        self.processor, self.max_length = processor, max_length

    def __call__(self, records):
        examples = [understanding_example(self.processor, r, self.max_length) for r in records]
        prepared = self.processor.batchify([example[0] for example in examples])
        batch = {key: prepared[key] for key in prepared.keys() if key != "sft_format"}
        labels = torch.full_like(batch["input_ids"], -100)
        for i, (_, targets) in enumerate(examples):
            labels[i, -len(targets):] = targets
        batch["labels"] = labels
        return batch
