from pathlib import Path
import os
import shlex
import subprocess
import sys


def run_janus_flow_sft_train(cfg, config_path=None):
    config = dict(cfg)
    repo_root = Path(__file__).resolve().parents[5]
    cwd = Path(config.get("cwd", repo_root)).expanduser()
    config["cwd"] = str(cwd if cwd.is_absolute() else (repo_root / cwd).resolve())
    config.setdefault("script", str(Path(__file__).resolve().parents[1] / "Janus/train/post_train_flow.py"))
    config.setdefault("entrypoint", "torchrun")
    script = Path(config["script"])
    if not script.is_absolute():
        script = Path(config["cwd"]) / script
    if not script.is_file():
        raise FileNotFoundError(script)
    # Use the active environment even when a torchrun executable elsewhere on
    # PATH has a shebang pointing to a different Python installation.
    cmd = [sys.executable]
    if config["entrypoint"] == "torchrun":
        cmd += ["-m", "torch.distributed.run"]
        launch = {"nnodes": 1, "node_rank": 0, "nproc_per_node": 1, **config.get("torchrun", {})}
        for key, value in launch.items():
            if key == "extra_args":
                cmd.extend(map(str, value))
            elif value is not None:
                cmd.append(f"--{key}={value}")
    elif config["entrypoint"] != "python":
        raise ValueError("JanusFlow entrypoint must be python or torchrun.")
    cmd.append(str(script))
    for key, value in (config.get("args") or {}).items():
        if value is not None:
            cmd.extend([f"--{key}", str(value)])
    cmd.extend(map(str, config.get("extra_args", [])))
    env = {**os.environ, **{str(k): str(v) for k, v in config.get("env", {}).items() if v is not None}}
    print(f"[umm train] running: {shlex.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=config["cwd"], env=env, check=True)
