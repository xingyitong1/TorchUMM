"""Local launcher: no dependency on another post-training method."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def run_reciprocal_train(cfg, config_path=None):
    if cfg.get("backbone", "bagel") != "bagel":
        raise ValueError("Reciprocal post-training currently implements the BAGEL backbone")
    base = Path(config_path).resolve().parent if config_path else Path.cwd()
    root = next((p for p in (base, *base.parents) if (p / "pyproject.toml").is_file()), Path.cwd())
    cwd = Path(cfg.get("cwd", root))
    if not cwd.is_absolute():
        cwd = root / cwd
    launcher = cfg.get("torchrun") or {}
    cmd = [sys.executable, "-m", "torch.distributed.run"]
    for key, default in (("nnodes", 1), ("node_rank", 0), ("nproc_per_node", 1)):
        cmd.append(f"--{key}={launcher.get(key, default)}")
    for key in ("master_addr", "master_port", "rdzv_backend", "rdzv_endpoint"):
        if key in launcher:
            cmd.append(f"--{key}={launcher[key]}")
    cmd.extend(str(value) for value in launcher.get("extra_args", []))
    cmd.append(str(Path(__file__).parent / "BAGEL" / "train" / "pretrain_unified_navit.py"))
    env = os.environ.copy()
    env.update({str(key): str(value) for key, value in cfg.get("env", {}).items() if value is not None})
    # Preserve resolved CLI --set values rather than re-reading the original YAML.
    with tempfile.TemporaryDirectory(prefix="reciprocal-") as directory:
        resolved = Path(directory) / "config.json"
        resolved.write_text(json.dumps({"train": cfg}), encoding="utf-8")
        cmd.extend(["--config", str(resolved)])
        print(f"[reciprocal train] cwd: {cwd}", flush=True)
        print(f"[reciprocal train] running: {shlex.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(cwd), env=env, check=True)
