"""Native recipe and sampler regression checks; no model weights required."""

import ast
from pathlib import Path

import pytest

from .train.train_utils import get_latest_ckpt


def original_root():
    path = Path(__file__).resolve().parents[5] / 'src/umm/backbones/bagel/Bagel'
    if not path.exists():
        pytest.skip('Native reference is only present in the TorchUMM checkout')
    return path


def node(path, classname, method=None):
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == classname)
    if method:
        cls = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method)
    return ast.dump(cls, include_attributes=False)


@pytest.mark.parametrize('method', ['__iter__', 'build_datasets', 'set_epoch'])
def test_native_sampler_implementation_is_preserved(method):
    original = original_root() / 'data/dataset_base.py'
    current = Path(__file__).parent / 'data/dataset_base.py'
    assert node(original, 'PackedDataset', method) == node(current, 'PackedDataset', method)


def test_native_preprocessing_is_preserved():
    assert (original_root() / 'data/transforms.py').read_bytes() == (Path(__file__).parent / 'data/transforms.py').read_bytes()


@pytest.mark.parametrize('name', ['ModelArguments', 'DataArguments', 'TrainingArguments'])
def test_native_training_arguments_and_defaults_are_preserved(name):
    original = original_root() / 'train/pretrain_unified_navit.py'
    current = Path(__file__).parent / 'train/pretrain_unified_navit.py'
    assert node(original, name) == node(current, name)


def test_auto_resume_returns_existing_path_once(tmp_path, monkeypatch):
    from .test_checkpoint import native_snapshot
    monkeypatch.chdir(tmp_path)
    assert get_latest_ckpt('checkpoints') is None
    native_snapshot('checkpoints/0000001')
    native_snapshot('checkpoints/0000009')
    Path('checkpoints/logs').mkdir()
    assert Path(get_latest_ckpt('checkpoints')) == Path('checkpoints/0000009')
    assert Path(get_latest_ckpt('checkpoints')).is_dir()


def test_restored_checkpoint_request_never_silently_starts_scratch(tmp_path):
    from .train.fsdp_utils import FSDPCheckpoint
    with pytest.raises(FileNotFoundError):
        FSDPCheckpoint.try_load_ckpt(str(tmp_path/'missing'), None, None)
    with pytest.raises(FileNotFoundError):
        FSDPCheckpoint.try_load_train_state(str(tmp_path/'missing'), None, None, None)


def test_old_connector_space_checkpoint_is_rejected_before_loading_weights(tmp_path):
    import json
    from .train.fsdp_utils import FSDPCheckpoint
    (tmp_path / 'reciprocal_config.json').write_text(json.dumps({'method': {'enabled': True}}))
    with pytest.raises(ValueError, match='connector-space'):
        FSDPCheckpoint.try_load_ckpt(str(tmp_path), None, None)
