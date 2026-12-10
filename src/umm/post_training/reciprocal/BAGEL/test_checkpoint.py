"""Checkpoint interruption, publication and retention checks without GPUs."""

from contextlib import nullcontext
from copy import deepcopy
import json
import logging
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from .train.checkpoint_utils import checkpoint_is_complete, publish_checkpoint, prune_older_checkpoints
from .train.train_utils import get_latest_ckpt


def native_snapshot(path):
    path = Path(path)
    path.mkdir(parents=True)
    for name in ('model.safetensors', 'ema.safetensors'):
        save_file({'weight': torch.ones(2)}, path / name)
    torch.save({'state': {}}, path / 'optimizer.00000-of-00001.pt')
    torch.save({'last_epoch': 1}, path / 'scheduler.pt')
    torch.save([{'vlm_sft': {0: 4}}], path / 'data_status.pt')
    (path / 'reciprocal_config.json').write_text(json.dumps({'method': {'enabled': False}}))
    return path


def test_atomic_publish_and_retention_preserve_unrelated_directories(tmp_path):
    old = native_snapshot(tmp_path / '0000000')
    incomplete = tmp_path / '0009999'
    incomplete.mkdir()
    outside = native_snapshot(tmp_path / 'external-source')
    (tmp_path / '0008888').symlink_to(outside, target_is_directory=True)
    staging = native_snapshot(tmp_path / '.0000001.incomplete-test')
    assert get_latest_ckpt(tmp_path) == str(old)
    latest = tmp_path / '0000001'
    publish_checkpoint(staging, latest)
    assert old.exists() and checkpoint_is_complete(latest)
    assert get_latest_ckpt(tmp_path) == str(latest)
    archived = native_snapshot(tmp_path / 'archive' / '0000010')
    with pytest.raises(ValueError, match='managed directory'):
        prune_older_checkpoints(tmp_path, archived)
    assert old.exists()
    prune_older_checkpoints(tmp_path, latest)
    assert not old.exists() and not staging.exists()
    assert incomplete.exists() and outside.exists() and (tmp_path / '0008888').is_symlink()
    with pytest.raises(ValueError):
        prune_older_checkpoints(tmp_path, incomplete)


def test_incomplete_and_truncated_snapshots_are_not_resumed(tmp_path):
    old = native_snapshot(tmp_path / '0000000')
    stage = native_snapshot(tmp_path / '.0000001.incomplete-test')
    latest = tmp_path / '0000001'
    publish_checkpoint(stage, latest)
    (latest / 'model.safetensors').write_bytes(b'truncated')
    legacy_bad = native_snapshot(tmp_path / '0000002')
    (legacy_bad / 'optimizer.00000-of-00001.pt').unlink()
    broken_tensor = native_snapshot(tmp_path / '0000003')
    (broken_tensor / 'model.safetensors').write_bytes(b'broken')
    assert not checkpoint_is_complete(latest)
    assert not checkpoint_is_complete(legacy_bad)
    assert not checkpoint_is_complete(broken_tensor)
    assert get_latest_ckpt(tmp_path) == str(old)


def test_native_writer_failure_keeps_last_checkpoint_then_success_replaces_it(tmp_path, monkeypatch):
    from .train import fsdp_utils as module
    monkeypatch.setattr(module.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(module.dist, 'get_world_size', lambda: 1)
    monkeypatch.setattr(module.dist, 'barrier', lambda: None)
    monkeypatch.setattr(module.dist, 'broadcast_object_list', lambda *a, **kw: None)
    monkeypatch.setattr(module.dist, 'all_gather_object', lambda results, value: results.__setitem__(0, value))
    monkeypatch.setattr(module.FSDP, 'state_dict_type', lambda *a, **kw: nullcontext())
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    config = module.FSDPConfig('FULL_SHARD', 'BACKWARD_PRE', False, 1, 1)
    def save(step):
        module.FSDPCheckpoint.fsdp_save_ckpt(str(tmp_path), step, model, deepcopy(model),
            optimizer, scheduler, [{'vlm_sft': {0: step}}], logging.getLogger('checkpoint-test'),
            config, metadata={'method': {'enabled': False}})
    save(0)
    original = torch.save
    def disk_full(value, path, *a, **kw):
        if Path(path).name.startswith('optimizer.'):
            raise OSError('simulated disk full')
        return original(value, path, *a, **kw)
    with monkeypatch.context() as scope:
        scope.setattr(torch, 'save', disk_full)
        with pytest.raises(module.CheckpointIOError, match='simulated disk full'):
            save(1)
    assert get_latest_ckpt(tmp_path) == str(tmp_path / '0000000')
    assert not (tmp_path / '0000001').exists()
    assert not list(tmp_path.glob('.*.incomplete-*'))
    save(1)
    assert not (tmp_path / '0000000').exists()
    assert checkpoint_is_complete(tmp_path / '0000001')
    with pytest.raises(module.CheckpointIOError, match='new checkpoint directory'):
        save(0)
    assert checkpoint_is_complete(tmp_path / '0000001')


def test_streaming_init_rejects_old_predictor_shape_before_materialization(tmp_path, monkeypatch):
    from dataclasses import asdict
    from ..config import MethodConfig
    from .train import initialization
    model = torch.nn.Linear(2, 2)
    model.method = MethodConfig()
    old = MethodConfig(predictor_width=384, predictor_heads=12)
    (tmp_path / 'reciprocal_config.json').write_text(json.dumps({'method': asdict(old)}))
    monkeypatch.setattr(initialization.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(initialization.dist, 'broadcast_object_list', lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    with pytest.raises(ValueError, match='predictor_width=384'):
        with initialization.CheckpointMaterializer(model, tmp_path / 'model.safetensors'):
            raise AssertionError('Incompatible checkpoint should not enter materialization')
