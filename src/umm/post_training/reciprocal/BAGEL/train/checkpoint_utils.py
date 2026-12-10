"""Atomic publication and latest-only retention for native BAGEL checkpoints."""

import json
import os
from pathlib import Path
import re
import shutil
import zipfile

from safetensors import safe_open, SafetensorError


COMPLETION_FILE = 'checkpoint_complete.json'
FORMAT = 'reciprocal-bagel-native-v1'
OPTIMIZER_NAME = re.compile(r'optimizer\.(\d+)-of-(\d+)\.pt')


def checkpoint_is_complete(path):
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        return False
    marker = path / COMPLETION_FILE
    try:
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if saved.get('format') != FORMAT:
                return False
            files = saved['files']
            if not isinstance(files, dict) or 'model.safetensors' not in files:
                return False
            if any(Path(name).name != name or not (path / name).is_file()
                   or (path / name).stat().st_size != size for name, size in files.items()):
                return False
        else:
            # Backward compatibility for native snapshots written before atomic
            # saving. Check file headers/ZIP directories, never load large tensors.
            if not (path / 'reciprocal_config.json').is_file():
                return False
            for name in ('model.safetensors', 'ema.safetensors'):
                with safe_open(str(path / name), framework='pt', device='cpu'):
                    pass
            if not (path / 'scheduler.pt').is_file():
                return False
            for file in [*path.glob('optimizer.*.pt'), path / 'scheduler.pt', *path.glob('data_status.pt')]:
                with zipfile.ZipFile(file) as archive:
                    if not any(name.endswith('/data.pkl') for name in archive.namelist()):
                        return False
            files = {file.name: file.stat().st_size for file in path.iterdir() if file.is_file()}
        optimizer_files = [OPTIMIZER_NAME.fullmatch(name) for name in files if name.startswith('optimizer.')]
        if not optimizer_files or any(match is None for match in optimizer_files):
            return False
        totals = {int(match[2]) for match in optimizer_files}
        return len(totals) == 1 and {int(match[1]) for match in optimizer_files} == set(range(next(iter(totals))))
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, SafetensorError):
        return False


def complete_checkpoints(root):
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if p.name.isdigit() and checkpoint_is_complete(p)),
                  key=lambda p: int(p.name))


def publish_checkpoint(staging, destination):
    staging, destination = Path(staging), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Checkpoint already exists: {destination}')
    files = {p.name: p.stat().st_size for p in staging.iterdir() if p.is_file()}
    for name in files:
        sync_file(staging / name)
    (staging / COMPLETION_FILE).write_text(json.dumps({'format': FORMAT, 'files': files}, indent=2))
    sync_file(staging / COMPLETION_FILE)
    if not checkpoint_is_complete(staging):
        raise RuntimeError(f'Incomplete checkpoint cannot be published: {staging}')
    sync_directory(staging)
    staging.rename(destination)  # Same-parent rename publishes all files together.
    sync_directory(destination.parent)


def sync_file(path):
    with open(path, 'rb') as stream:
        os.fsync(stream.fileno())


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def prune_older_checkpoints(root, latest):
    latest = Path(latest)
    if latest.parent.resolve() != Path(root).resolve():
        raise ValueError('Latest checkpoint must be directly inside the managed directory')
    if not checkpoint_is_complete(latest):
        raise ValueError('Refusing retention cleanup without a complete new checkpoint')
    removed = []
    for path in complete_checkpoints(root):
        if int(path.name) < int(latest.name):
            shutil.rmtree(path)
            removed.append(str(path))
    if removed:
        sync_directory(root)
    return removed
