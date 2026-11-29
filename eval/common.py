"""Paths and small helpers shared by the evaluation scripts."""

import json
import sys
from pathlib import Path

import torch
from ultralytics.utils import events as ultralytics_events

# No usage statistics sent to Ultralytics from evaluation or training runs either
# (see backend/app/vision.py). Every script imports this module.
ultralytics_events.events.enabled = False

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
BACKEND = ROOT.parent / "backend"
WEIGHTS = BACKEND / "weights"

# The segmenter is evaluated through the app's own code, not a copy of it.
sys.path.insert(0, str(BACKEND))


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def save_json(name: str, data) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(data, indent=2))
    print(f"wrote {path.relative_to(ROOT.parent)}")
    return path


def box_iou(a, b) -> float:
    """IoU of two boxes given as [x1, y1, x2, y2]."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
