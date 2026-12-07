"""Import only the BAGEL source bundled with this post-training method."""

import sys
from pathlib import Path


def add_bagel_path():
    root = Path(__file__).resolve().parents[1] / "BAGEL"
    if not (root / "modeling" / "bagel").is_dir():
        raise FileNotFoundError(f"BAGEL source not found: {root}")
    for name in ("modeling", "data", "inferencer"):
        existing = sys.modules.get(name)
        if existing is not None:
            origin = getattr(existing, "__file__", None)
            origins = [origin] if origin else list(getattr(existing, "__path__", []))
            if not origins or any(not Path(path).resolve().is_relative_to(root) for path in origins):
                raise RuntimeError(f"Another source owns '{name}'; run reciprocal BAGEL in a fresh process")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
