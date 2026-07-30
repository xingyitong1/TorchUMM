"""Launch the in-tree OmniGen2 joint-SFT trainer through Accelerate."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


def _repo_root(config_path: str) -> Path:
    for parent in [Path(config_path).resolve().parent, *Path(config_path).resolve().parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def build_launch_command(cfg: dict[str, Any], config_path: str) -> list[str]:
    """Build a portable ``accelerate launch`` command from a train block."""
    launch = cfg.get("accelerate", {}) or {}
    if not isinstance(launch, dict):
        raise ValueError("`train.accelerate` must be a mapping.")

    command = [sys.executable, "-m", "accelerate.commands.launch"]
    options = {
        "num_processes": launch.get("num_processes", 1),
        "num_machines": launch.get("num_machines", 1),
        "machine_rank": launch.get("machine_rank", 0),
        "main_process_ip": launch.get("main_process_ip", "127.0.0.1"),
        "main_process_port": launch.get("main_process_port", 29500),
    }
    for name, value in options.items():
        command.extend([f"--{name}", str(value)])

    if bool(launch.get("use_fsdp", False)):
        command.append("--use_fsdp")
        fsdp = {
            "fsdp_sharding_strategy": "HYBRID_SHARD_ZERO2",
            "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
            "fsdp_transformer_layer_cls_to_wrap": "OmniGen2TransformerBlock",
            "fsdp_state_dict_type": "FULL_STATE_DICT",
            "fsdp_use_orig_params": "True",
            "fsdp_sync_module_states": "True",
        }
        fsdp.update(launch.get("fsdp", {}) or {})
        for name, value in fsdp.items():
            command.extend([f"--{name}", str(value)])

    command.extend([
        "-m",
        "umm.post_training.sft.omnigen2.train",
        "--config",
        str(Path(config_path).resolve()),
    ])
    return command


def run_omnigen2_sft_train(cfg: dict[str, Any], config_path: str | None = None) -> None:
    if not config_path:
        raise ValueError("OmniGen2 SFT requires the source config path.")
    command = build_launch_command(cfg, config_path)
    root = _repo_root(config_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src"), str(root), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    for key, value in (cfg.get("env", {}) or {}).items():
        if value is not None:
            env[str(key)] = str(value)

    print(f"[umm train] cwd: {root}")
    print(f"[umm train] running: {shlex.join(command)}")
    subprocess.run(command, cwd=root, env=env, check=True)
