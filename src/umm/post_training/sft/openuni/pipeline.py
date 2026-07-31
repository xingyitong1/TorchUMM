"""Launch the official OpenUni MMEngine SFT trainer from TorchUMM."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _repo_root(config_path: str) -> Path:
    config = Path(config_path).resolve()
    for parent in [config.parent, *config.parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


def _required_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or "${" in value:
        raise ValueError(f"OpenUni SFT requires a resolved `{name}`.")
    return value


def _resolve_local_path(
    root: Path, value: Any, name: str, *, file: bool = False
) -> Path:
    raw = _required_string(value, name)
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if file and not path.is_file():
        raise FileNotFoundError(f"OpenUni SFT {name} was not found: {path}")
    return path


def _resolve_data_value(root: Path, value: Any, name: str) -> str:
    """Resolve local dataset paths while leaving remote backends untouched."""
    raw = _required_string(value, name)
    if "://" in raw:
        return raw
    return str(_resolve_local_path(root, raw, name))


def _openuni_root(cfg: Mapping[str, Any], base_dir: Path | None = None) -> Path:
    value = cfg.get("openuni_root")
    root = _resolve_local_path(
        base_dir or Path.cwd(), value, "train.openuni_root"
    )
    if not (root / "scripts" / "train.py").is_file():
        raise FileNotFoundError(
            "OpenUni source was not found at "
            f"{root}. Expected scripts/train.py."
        )
    return root


def _format_cfg_value(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "None"
    if isinstance(value, str):
        return value
    return repr(value)


def _cfg_options(cfg: Mapping[str, Any], root: Path) -> dict[str, str]:
    raw = cfg.get("cfg_options", {}) or {}
    if not isinstance(raw, Mapping):
        raise ValueError("`train.cfg_options` must be a mapping.")
    options = {
        str(key): _format_cfg_value(value)
        for key, value in raw.items()
    }

    def set_default(key: str, value: Any) -> None:
        if value is not None and key not in options:
            options[key] = _format_cfg_value(value)

    checkpoint = cfg.get("checkpoint_path")
    if checkpoint is None:
        checkpoint = cfg.get("pretrained_checkpoint")
    if checkpoint is not None:
        set_default(
            "model.pretrained_pth",
            str(_resolve_local_path(root, checkpoint, "train.checkpoint_path")),
        )

    data = cfg.get("data", {}) or {}
    if not isinstance(data, Mapping):
        raise ValueError("`train.data` must be a mapping.")
    for name in ("data_path", "cap_folder", "image_folder", "image_latents_folder"):
        if data.get(name) is not None:
            set_default(
                f"train_dataloader.dataset.{name}",
                _resolve_data_value(root, data[name], f"train.data.{name}"),
            )
    for name in ("max_length", "unconditional", "debug"):
        if name in data:
            set_default(f"train_dataloader.dataset.{name}", data[name])

    optimization = cfg.get("optimization", {}) or {}
    if not isinstance(optimization, Mapping):
        raise ValueError("`train.optimization` must be a mapping.")
    direct_options = {
        "batch_size": "train_dataloader.batch_size",
        "num_workers": "train_dataloader.num_workers",
        "learning_rate": "optim_wrapper.optimizer.lr",
        "betas": "optim_wrapper.optimizer.betas",
        "weight_decay": "optim_wrapper.optimizer.weight_decay",
        "max_grad_norm": "optim_wrapper.clip_grad.max_norm",
        "accumulative_counts": "optim_wrapper.accumulative_counts",
        "loss_scale": "optim_wrapper.loss_scale",
        "dtype": "optim_wrapper.dtype",
        "checkpoint_every": "default_hooks.checkpoint.interval",
        "save_total_limit": "default_hooks.checkpoint.max_keep_ckpts",
        "activation_checkpointing": "model.use_activation_checkpointing",
        "freeze_transformer": "model.freeze_transformer",
        "freeze_lmm": "model.freeze_lmm",
        "num_queries": "model.num_queries",
    }
    for source, target in direct_options.items():
        if source in optimization:
            set_default(target, optimization[source])

    max_iters = optimization.get("max_iters")
    if max_iters is not None:
        set_default("train_cfg.max_iters", max_iters)
        set_default("param_scheduler.1.end", max_iters)
        warmup_steps = optimization.get("warmup_steps")
        if warmup_steps is None and optimization.get("warmup_ratio") is not None:
            warmup_steps = max(
                1, round(float(max_iters) * float(optimization["warmup_ratio"]))
            )
        if warmup_steps is not None:
            set_default("param_scheduler.0.end", warmup_steps)
            set_default("param_scheduler.1.begin", warmup_steps)

    return options


def _build_torchrun(cfg: Mapping[str, Any]) -> list[str]:
    distributed = cfg.get("torchrun", {}) or {}
    if not isinstance(distributed, Mapping):
        raise ValueError("`train.torchrun` must be a mapping.")

    nnodes = int(distributed.get("nnodes", 1))
    nproc_per_node = distributed.get("nproc_per_node", 1)
    node_rank = int(distributed.get("node_rank", 0))
    if nnodes < 1:
        raise ValueError("`train.torchrun.nnodes` must be positive.")

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nnodes={nnodes}",
        f"--node_rank={node_rank}",
        f"--nproc_per_node={nproc_per_node}",
    ]
    master_addr = distributed.get("master_addr", "127.0.0.1")
    master_port = distributed.get("master_port", 29500)
    if nnodes == 1:
        master_addr = _required_string(
            master_addr, "train.torchrun.master_addr"
        )
        command.extend([
            f"--master_addr={master_addr}",
            f"--master_port={master_port}",
        ])
    else:
        endpoint = distributed.get("rdzv_endpoint")
        if endpoint:
            command.extend(["--rdzv_backend=c10d", f"--rdzv_endpoint={endpoint}"])
        else:
            master_addr = _required_string(
                master_addr, "train.torchrun.master_addr"
            )
            master_port = distributed.get("master_port")
            if master_port is None:
                raise ValueError("Multi-node OpenUni SFT requires `master_port`.")
            command.extend([
                f"--master_addr={master_addr}",
                f"--master_port={master_port}",
            ])
    extra_args = distributed.get("extra_args", []) or []
    if not isinstance(extra_args, list):
        raise ValueError("`train.torchrun.extra_args` must be a list.")
    command.extend(str(value) for value in extra_args)
    return command


def _latest_checkpoint(output_dir: Path) -> Path:
    checkpoints = list(output_dir.glob("iter_*.pth"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No OpenUni checkpoint exists under `{output_dir}` for resume_from=latest."
        )

    def step(path: Path) -> int:
        match = re.search(r"iter_(\d+)\.pth$", path.name)
        return int(match.group(1)) if match else -1

    return max(checkpoints, key=step)


def build_launch_command(cfg: dict[str, Any], config_path: str) -> list[str]:
    """Build the OpenUni official training command without executing it."""
    repo_root = _repo_root(config_path)
    root = _openuni_root(cfg, repo_root)
    official_config = _resolve_local_path(
        root,
        cfg.get("config_path"),
        "train.config_path",
        file=True,
    )
    checkpoint = cfg.get("checkpoint_path")
    if checkpoint is None:
        checkpoint = cfg.get("pretrained_checkpoint")
    _resolve_local_path(root, checkpoint, "train.checkpoint_path", file=True)

    output_dir = _resolve_local_path(
        repo_root, cfg.get("output_dir"), "train.output_dir"
    )
    command = _build_torchrun(cfg)
    command.extend([
        str(root / "scripts" / "train.py"),
        str(official_config),
        "--launcher",
        "pytorch",
        "--work-dir",
        str(output_dir),
    ])

    resume_from = (cfg.get("optimization", {}) or {}).get("resume_from")
    if resume_from and resume_from != "latest":
        command.extend([
            "--resume",
            str(_resolve_local_path(
                root, resume_from, "train.optimization.resume_from"
            )),
        ])
    elif resume_from == "latest":
        command.extend(["--resume", str(_latest_checkpoint(output_dir))])

    deepspeed = cfg.get("deepspeed")
    if deepspeed:
        command.extend([
            "--deepspeed",
            str(_resolve_local_path(root, deepspeed, "train.deepspeed", file=True)),
        ])

    options = _cfg_options(cfg, root)
    if options:
        command.append("--cfg-options")
        command.extend(f"{key}={value}" for key, value in options.items())
    return command


def run_openuni_sft_train(cfg: dict[str, Any], config_path: str | None = None) -> None:
    """Run OpenUni's official SFT trainer from a TorchUMM config."""
    if not config_path:
        raise ValueError("OpenUni SFT requires the source config path.")
    root = _repo_root(config_path)
    openuni_root = _openuni_root(cfg, root)
    command = build_launch_command(cfg, config_path)

    env = os.environ.copy()
    pythonpath = [str(root / "src"), str(root), str(openuni_root)]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    for key, value in (cfg.get("env", {}) or {}).items():
        if value is not None:
            env[str(key)] = str(value)

    print(f"[umm train] OpenUni source: {openuni_root}")
    print(f"[umm train] cwd: {openuni_root}")
    print(f"[umm train] running: {shlex.join(command)}")
    subprocess.run(command, cwd=openuni_root, env=env, check=True)
