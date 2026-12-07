"""Pack task inputs using BAGEL's boundary tokens and image RoPE convention."""

import torch


class SequenceBuilder:
    def __init__(self, device, tokens):
        self.device, self.tokens = device, tokens
        self.embeddings, self.positions = [], []
        self.sample_lens, self.split_lens, self.modes = [], [], []
        self.und_indexes, self.gen_indexes = [], []
        self.ce_indexes, self.labels = [], []
        self.offset = self.sample_start = self.rope = 0

    def text(self, ids, embed, *, supervise=False):
        ids = [self.tokens["bos_token_id"], *ids, self.tokens["eos_token_id"]]
        x = embed(torch.tensor(ids, device=self.device, dtype=torch.long))
        indexes = torch.arange(self.offset, self.offset + len(ids), device=self.device)
        self.embeddings.append(x)
        self.positions.extend(range(self.rope, self.rope + len(ids)))
        self.und_indexes.append(indexes)
        if supervise:
            self.ce_indexes.append(indexes[:-1])
            self.labels.extend(ids[1:])
        self.offset += len(ids)
        self.rope += len(ids)
        self.split_lens.append(len(ids))
        self.modes.append("causal")

    def image(self, x, embed, *, generation):
        boundaries = embed(torch.tensor([self.tokens["start_of_image"], self.tokens["end_of_image"]], device=self.device))
        n = x.shape[0]
        self.embeddings.append(torch.cat([boundaries[:1], x, boundaries[1:]]))
        indexes = torch.arange(self.offset + 1, self.offset + n + 1, device=self.device)
        self.und_indexes.append(torch.tensor([self.offset, self.offset + n + 1], device=self.device))
        (self.gen_indexes if generation else self.und_indexes).append(indexes)
        self.positions.extend([self.rope] * (n + 2))
        self.offset += n + 2
        self.rope += 1
        self.split_lens.append(n + 2)
        self.modes.append("full")
        return indexes

    def end_sample(self):
        self.sample_lens.append(self.offset - self.sample_start)
        self.sample_start = self.offset
        self.rope = 0

    def finish(self):
        def cat(items):
            return torch.cat(items) if items else torch.empty(0, dtype=torch.long, device=self.device)
        return dict(
            packed_sequence=torch.cat(self.embeddings),
            packed_position_ids=torch.tensor(self.positions, device=self.device),
            packed_und_token_indexes=cat(self.und_indexes),
            packed_gen_token_indexes=cat(self.gen_indexes),
            sample_lens=self.sample_lens,
            split_lens=self.split_lens,
            modes=self.modes,
            ce_indexes=cat(self.ce_indexes),
            labels=torch.tensor(self.labels, dtype=torch.long, device=self.device),
        )
