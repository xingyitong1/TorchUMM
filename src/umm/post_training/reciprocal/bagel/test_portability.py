"""Regression checks for copying reciprocal out of TorchUMM."""

import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_relocated_package_does_not_import_torchumm(tmp_path):
    source = Path(__file__).resolve().parents[1]
    moved = tmp_path / "reciprocal"
    shutil.copytree(source, moved, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    script = r'''
import importlib.abc
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
class NoTorchUMM(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "umm" or fullname.startswith("umm."):
            raise ImportError("TorchUMM must not be needed after relocation")
sys.meta_path.insert(0, NoTorchUMM())
import reciprocal.pipeline
import reciprocal.bagel.train
import reciprocal.bagel.infer
import reciprocal.bagel.adapter
import modeling.bagel.qwen2_navit
import modeling.autoencoder
import data.data_utils
import inferencer
source = Path(sys.argv[1]) / "reciprocal"
for name, module in list(sys.modules.items()):
    if name.split(".")[0] in ("reciprocal", "modeling", "data", "inferencer"):
        origin = getattr(module, "__file__", None)
        origins = [origin] if origin else list(module.__path__)
        assert origins and all(Path(p).resolve().is_relative_to(source) for p in origins), (name, origins)
assert not any(name == "umm" or name.startswith("umm.") for name in sys.modules)
'''
    subprocess.run([sys.executable, "-I", "-c", script, str(tmp_path)], cwd=tmp_path, check=True)
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    for entry in ("bagel/train.py", "bagel/infer.py", "BAGEL/gen.py"):
        result = subprocess.run([sys.executable, "-I", str(moved / entry), "--help"],
                                cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
        assert "--config" in result.stdout
