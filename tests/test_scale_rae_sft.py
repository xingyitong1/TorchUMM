import tempfile
import unittest
from pathlib import Path

import torch

from umm.post_training.sft.scale_rae.data import (
    IMAGE_END_TOKEN,
    IMAGE_START_TOKEN,
    IMAGE_TOKEN,
    ScaleRAESFTDataset,
    sources_from_config,
)
from umm.post_training.sft.scale_rae.gpu_patch import _gather_from_concat
from umm.post_training.sft.scale_rae.pipeline import build_launch_command
from umm.post_training.sft.scale_rae.train import validate_config


class ScaleRAESFTTests(unittest.TestCase):
    def test_weighted_sources_index_nonempty_jsonl_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "generation.jsonl"
            second = root / "vqa.jsonl"
            first.write_text('{"image":"a.png","conversations":[]}\n', encoding="utf-8")
            second.write_text('\n{"image":"b.png","conversations":[]}\n', encoding="utf-8")
            sources = sources_from_config({"sources": [
                {"data_path": str(first), "weight": 2},
                {"data_path": str(second), "weight": 1},
            ]}, root)
            self.assertEqual([source.size for source in sources], [1, 1])
            self.assertEqual([source.weight for source in sources], [2.0, 1.0])

    def test_gpu_gather_matches_plain_indexing_and_backpropagates(self):
        left = torch.zeros((1, 2, 1), requires_grad=True)
        right = torch.tensor([[[3.0], [5.0]]], requires_grad=True)
        result = _gather_from_concat(left, right, torch.tensor([[3, 1]]))
        self.assertTrue(torch.equal(result.detach(), torch.tensor([[[5.0], [0.0]]])))
        result.sum().backward()
        self.assertEqual(right.grad.tolist(), [[[0.0], [1.0]]])

    def test_image_tokens_follow_stage2_start_end_setting(self):
        dataset = object.__new__(ScaleRAESFTDataset)
        dataset.wrap_image_tokens = True
        formatted = dataset._format_image_tokens([{"role": "assistant", "content": IMAGE_TOKEN}])
        self.assertEqual(formatted[0]["content"], f"{IMAGE_START_TOKEN}{IMAGE_TOKEN}{IMAGE_END_TOKEN}")

    def test_single_node_launch_uses_torchrun_standalone(self):
        command = build_launch_command({"distributed": {"nproc_per_node": 4}}, "/tmp/scale-rae.yaml")
        self.assertIn("--standalone", command)
        self.assertIn("umm.post_training.sft.scale_rae.train", command)

    def test_config_validation_accepts_single_jsonl_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scale_root = root / "Scale-RAE"
            source_file = scale_root / "scale_rae/model/language_model/scale_rae_qwen2.py"
            source_file.parent.mkdir(parents=True)
            source_file.write_text("# fixture\n", encoding="utf-8")
            data_path = root / "data.jsonl"
            data_path.write_text('{"conversations":[]}\n', encoding="utf-8")
            config = root / "train.yaml"
            config.write_text(
                "train:\n"
                "  pipeline: scale_rae_sft\n"
                f"  scale_rae_root: {scale_root}\n"
                "  output_dir: /tmp/output\n"
                "  model:\n    model_path: /tmp/model\n"
                f"  data:\n    data_path: {data_path}\n",
                encoding="utf-8",
            )
            validate_config(str(config))


if __name__ == "__main__":
    unittest.main()
