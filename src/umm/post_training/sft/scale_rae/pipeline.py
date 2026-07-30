"""Launch Scale-RAE Phase-3 SFT with ``torchrun``."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


def _repo_root(config_path: str) -> Path:
    config = Path(config_path).resolve()
    for parent in [config.parent, *config.parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


def _scale_rae_root(cfg: dict[str, Any]) -> Path:
    value = cfg.get("scale_rae_root")
    if not isinstance(value, str) or not value or "${" in value:
        raise ValueError("Scale-RAE SFT requires `train.scale_rae_root`.")
    root = Path(value).expanduser().resolve()
    if not (root / "scale_rae" / "model" / "language_model" / "scale_rae_qwen2.py").is_file():
        raise FileNotFoundError(
            "Scale-RAE source was not found at "
            f"{root}. Expected scale_rae/model/language_model/scale_rae_qwen2.py."
        )
    return root


def build_launch_command(cfg: dict[str, Any], config_path: str) -> list[str]:
    """Build the native PyTorch FSDP launch command without executing it."""
    distributed = cfg.get("distributed", {}) or {}
    if not isinstance(distributed, dict):
        raise ValueError("`train.distributed` must be a mapping.")

    nproc = int(distributed.get("nproc_per_node", 1))
    nnodes = int(distributed.get("nnodes", 1))
    if nproc < 1 or nnodes < 1:
        raise ValueError("`nproc_per_node` and `nnodes` must both be positive.")

    command = [sys.executable, "-m", "torch.distributed.run"]
    if nnodes == 1:
        command.append("--standalone")
    else:
        endpoint = distributed.get("rdzv_endpoint")
        if not isinstance(endpoint, str) or not endpoint:
            raise ValueError("Multi-node Scale-RAE SFT requires `distributed.rdzv_endpoint`.")
        command.extend([
            f"--nnodes={nnodes}",
            f"--node_rank={int(distributed.get('node_rank', 0))}",
            "--rdzv_backend=c10d",
            f"--rdzv_endpoint={endpoint}",
        ])
    command.extend([
        f"--nproc_per_node={nproc}",
        "-m",
        "umm.post_training.sft.scale_rae.train",
        "--config",
        str(Path(config_path).resolve()),
    ])
    return command


def run_scale_rae_sft_train(cfg: dict[str, Any], config_path: str | None = None) -> None:
    """Run Phase-3 SFT in a fresh distributed GPU process group."""
    if not config_path:
        raise ValueError("Scale-RAE SFT requires the source config path.")
    root = _repo_root(config_path)
    scale_rae_root = _scale_rae_root(cfg)
    command = build_launch_command(cfg, config_path)

    env = os.environ.copy()
    pythonpath = [str(root / "src"), str(root), str(scale_rae_root)]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    for key, value in (cfg.get("env", {}) or {}).items():
        if value is not None:
            env[str(key)] = str(value)

    print(f"[umm train] cwd: {root}")
    print(f"[umm train] Scale-RAE source: {scale_rae_root}")
    print(f"[umm train] running: {shlex.join(command)}")
    subprocess.run(command, cwd=root, env=env, check=True)
