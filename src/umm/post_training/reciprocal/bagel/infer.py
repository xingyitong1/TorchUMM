"""Standalone generation/VQA CLI for a relocated reciprocal directory."""

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "reciprocal.bagel"

from ..config import load_config
from .adapter import ReciprocalBagelBackbone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    raw = load_config(args.config)
    config = raw.get("inference", raw)
    request = config["request"]
    adapter = ReciprocalBagelBackbone()
    adapter.load(config["backbone_cfg"])
    params = request.get("params", {})
    if request["task"] == "generation":
        result = adapter.generation(request["prompt"], output_path=request.get("output_path"), generation_cfg=params)
        output = {"output_path": request.get("output_path")}
    elif request["task"] == "understanding":
        result = adapter.understanding(request.get("prompt"), images=request.get("images", []), understanding_cfg=params)
        output = {"text": result["text"]}
    else:
        raise ValueError(f"Unsupported reciprocal inference task: {request['task']}")
    print(json.dumps(output, ensure_ascii=False))
    if config.get("output_json"):
        path = Path(config["output_json"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
