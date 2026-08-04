from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image


ROSS_BAGEL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROSS_BAGEL_ROOT))

from data.data_utils import create_sparse_mask, prepare_attention_mask_per_sample  # noqa: E402
from data.vlm_dataset import SftJSONLIterableDataset  # noqa: E402
from train.ross_utils import (  # noqa: E402
    assert_generation_expert_has_no_grad,
    freeze_generation_expert,
)


class _Transform:
    def __init__(self, stride: int, height: int, width: int):
        self.stride = stride
        self.height = height
        self.width = width

    def __call__(self, image, img_num=1):
        return torch.zeros(3, self.height, self.width)


class _Tokenizer:
    def encode(self, text: str) -> list[int]:
        return [len(text) or 1]


class _ToyMoT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.understanding = torch.nn.Linear(2, 2)
        self.mlp_moe_gen = torch.nn.Linear(2, 2)
        self.vae2llm = torch.nn.Linear(2, 2)
        self.llm2vae = torch.nn.Linear(2, 2)
        self.time_embedder = torch.nn.Linear(2, 2)
        self.latent_pos_embed = torch.nn.Embedding(2, 2)


class RossCheck(unittest.TestCase):
    def test_ross_vlm_keeps_sft_order_then_appends_paired_noise(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            Image.new("RGB", (20, 20), "white").save(root / "sample_0.png")
            Image.new("RGB", (20, 20), "black").save(root / "sample_1.png")
            (root / "data.jsonl").write_text(json.dumps({
                "image": ["sample_0.png", "sample_1.png"],
                "conversations": [
                    {"from": "human", "value": "Before <image> after."},
                    {"from": "gpt", "value": "First answer."},
                    {"from": "human", "value": "Then <image> again."},
                    {"from": "gpt", "value": "Second answer."},
                ],
            }) + "\n")
            dataset = SftJSONLIterableDataset(
                dataset_name="ross_vlm_sft",
                transform=_Transform(stride=16, height=512, width=512),
                vit_transform=_Transform(stride=14, height=378, width=378),
                ross_sequence=True,
                tokenizer=_Tokenizer(),
                frame_sampler=None,
                jsonl_path_list=[str(root / "data.jsonl")],
                data_dir_list=[str(root)],
                num_used_data=[1],
                num_workers=1,
            )
            sample = next(iter(dataset))

        self.assertEqual(
            [item["type"] for item in sample["sequence_plan"]],
            [
                "text", "vit_image", "text", "text", "text",
                "vit_image", "text", "text", "vae_image", "vae_image",
            ],
        )
        self.assertEqual(
            [item["ross_image_id"] for item in sample["sequence_plan"] if item["type"] != "text"],
            [0, 1, 0, 1],
        )
        self.assertTrue(all(item["loss"] == 1 for item in sample["sequence_plan"][-2:]))
        self.assertEqual(len(sample["image_tensor_list"]), 4)

    def test_ross_noise_attends_only_to_paired_vit_and_preserves_prefix(self):
        # text -> ViT_0 -> text -> ViT_1 -> text -> VAE_0 -> VAE_1
        split_lens = [2, 3, 2, 3, 2, 4, 4]
        attn_modes = [
            "causal", "ross_vit:0", "causal", "ross_vit:1", "causal",
            "ross_noise:0", "ross_noise:1",
        ]
        mask = prepare_attention_mask_per_sample(split_lens, attn_modes)
        visible = mask == 0

        prefix_mask = prepare_attention_mask_per_sample(
            split_lens[:5], ["causal", "full", "causal", "full", "causal"],
        )
        self.assertTrue(torch.equal(mask[:12, :12], prefix_mask))

        expected_vit_0 = set(range(2, 5)) | set(range(12, 16))
        expected_vit_1 = set(range(7, 10)) | set(range(16, 20))
        for query in range(12, 16):
            self.assertEqual(set(torch.where(visible[query])[0].tolist()), expected_vit_0)
        for query in range(16, 20):
            self.assertEqual(set(torch.where(visible[query])[0].tolist()), expected_vit_1)

        sparse_mask = create_sparse_mask([sum(split_lens)], split_lens, attn_modes, "cpu")
        for query in range(sum(split_lens)):
            for key in range(sum(split_lens)):
                sparse_visible = sparse_mask(0, 0, torch.tensor(query), torch.tensor(key)).item()
                self.assertEqual(sparse_visible, visible[query, key].item())

    def test_generation_parameters_are_frozen_but_understanding_trains(self):
        model = _ToyMoT()
        frozen_names = freeze_generation_expert(model)
        self.assertIn("mlp_moe_gen.weight", frozen_names)
        self.assertTrue(model.understanding.weight.requires_grad)
        self.assertFalse(model.mlp_moe_gen.weight.requires_grad)

        model.understanding(torch.ones(1, 2)).sum().backward()
        self.assertIsNotNone(model.understanding.weight.grad)
        assert_generation_expert_has_no_grad(model)

    def test_ross_python_sources_do_not_import_reca(self):
        forbidden_import = "post_training." + "recA"
        forbidden_runner = "run_" + "reca"
        for source in ROSS_BAGEL_ROOT.parent.rglob("*.py"):
            content = source.read_text()
            self.assertNotIn(forbidden_import, content, source)
            self.assertNotIn(forbidden_runner, content, source)


if __name__ == "__main__":
    unittest.main()
