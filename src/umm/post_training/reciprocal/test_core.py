"""Run with: PYTHONPATH=src python -m pytest src/umm/post_training/reciprocal/test_core.py"""

import pytest
import torch

from .attention import block_causal_rule
from .flow import JointSchedule, corrupt, sample_joint
from .predictor import MaskedPredictor, resize_teacher, visible_patch_indexes


def test_checkpoint_semantic_space_is_explicit():
    from dataclasses import asdict
    from .config import MethodConfig
    method = MethodConfig()
    assert MethodConfig.from_checkpoint(asdict(method)) == method
    with pytest.raises(ValueError, match='connector-space'):
        MethodConfig.from_checkpoint({})


def test_generation_mask_blocks_reverse_leakage_and_cross_sample_attention():
    rule = block_causal_rule([9, 5], [3, 2, 4, 2, 1, 2], ["causal", "full", "full"] * 2, device="cpu")
    q = torch.arange(14)[:, None]
    k = torch.arange(14)[None, :]
    mask = rule(0, 0, q, k)
    assert torch.equal(mask[:3, :3], torch.ones(3, 3, dtype=torch.bool).tril())
    assert mask[3:5, :5].all()
    assert not mask[:5, 5:9].any()
    assert mask[5:9, :9].all()
    assert not mask[:9, 9:].any()
    assert not mask[9:, :9].any()
    assert not rule(0, 0, torch.tensor(127), torch.tensor(0))


@pytest.mark.parametrize("offset", [0, 0.25, 1])
def test_schedule_endpoints_and_semantic_precedence(offset):
    s, z = JointSchedule(offset, 3).times(torch.linspace(0, 1, 101))
    assert s[0] == z[0] == 0
    assert s[-1] == z[-1] == 1
    assert (s <= z).all()
    assert (s.diff() >= 0).all() and (z.diff() >= 0).all()


@pytest.mark.parametrize("offset", [0, 0.3, 1])
@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_joint_sampler_integrates_each_stream_time(offset, solver):
    s0, z0 = torch.randn(2, 3, 7), torch.randn(2, 4, 5)
    ns, nz = torch.randn_like(s0), torch.randn_like(z0)
    vs, vz = ns - s0, nz - z0
    s, z = sample_joint(lambda *_: (vs, vz), ns, nz, JointSchedule(offset, 3), steps=17, solver=solver)
    torch.testing.assert_close(s, s0)
    torch.testing.assert_close(z, z0)


def test_corruption_is_batched_and_has_native_velocity_sign():
    clean = torch.randn(2, 3, 5)
    noise = torch.randn_like(clean)
    x, v = corrupt(clean, torch.tensor([0., 1.]), noise=noise)
    torch.testing.assert_close(x[0], clean[0])
    torch.testing.assert_close(x[1], noise[1])
    torch.testing.assert_close(v, noise - clean)


def test_predictor_only_supervises_masked_positions_and_detaches_teacher():
    torch.manual_seed(4)
    head = MaskedPredictor(16, 24, width=24, depth=2, heads=3)
    visible = [torch.randn(2, 16, requires_grad=True), torch.randn(1, 16, requires_grad=True)]
    indexes = [torch.tensor([0, 3]), torch.tensor([1])]
    teacher = torch.randn(4, 24, requires_grad=True)
    target = resize_teacher(teacher, (2, 2), (2, 3))
    predictions, masked = head(visible, indexes, [(2, 3), (1, 3)], torch.tensor([0.2, 0.8]), backend="sdpa")
    assert masked.tolist() == [1, 2, 4, 5, 6, 8]
    loss = torch.nn.functional.smooth_l1_loss(predictions[:4], target[[1, 2, 4, 5]])
    loss.backward()
    assert teacher.grad is None
    assert visible[0].grad.abs().sum() > 0
    assert visible[1].grad.abs().sum() == 0  # no cross-image attention


def test_visible_subset_excludes_masked_patches():
    indexes = visible_patch_indexes(16, 0.75, "cpu")
    assert indexes.numel() == indexes.unique().numel() == 4
    assert (indexes.diff() > 0).all()


def test_launcher_preserves_resolved_cli_overrides(monkeypatch, tmp_path):
    import json
    from pathlib import Path
    from . import pipeline
    called = []
    def launch(cmd, *, cwd, env, check):
        saved = json.loads(Path(cmd[cmd.index("--config") + 1]).read_text())["train"]
        assert saved["method"]["semantic_offset"] == 0.3
        assert cmd[1:3] == ["-m", "torch.distributed.run"]
        assert Path(cmd[cmd.index("--config") - 1]).exists()
        assert Path(cwd).exists() and check
        called.append(True)
    monkeypatch.setattr(pipeline.subprocess, "run", launch)
    pipeline.run_reciprocal_train({"backbone": "bagel", "method": {"semantic_offset": 0.3}}, str(tmp_path / "source.yaml"))
    assert called


@pytest.mark.parametrize("extension", ["json", "yaml"])
def test_standalone_config_loads_nested_environment_paths(tmp_path, monkeypatch, extension):
    from .config import load_config
    monkeypatch.setenv("RECIPROCAL_TEST_DATA", str(tmp_path))
    config = tmp_path / f"recipe.{extension}"
    # JSON is also valid YAML.
    config.write_text('{"train": {"data": ["${RECIPROCAL_TEST_DATA}/images"], "method": {"mask_ratio": 0.75}}}')
    loaded = load_config(config)["train"]
    assert loaded["data"] == [str(tmp_path / "images")]
    assert loaded["method"]["mask_ratio"] == 0.75
