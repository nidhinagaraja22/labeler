"""The two models behind the assist endpoints.

Detector: YOLO11n (Ultralytics), proposes boxes for a whole image.
Segmenter: MobileSAM, turns a few clicks into a mask of one object.

Both are loaded on first use and kept in memory.
"""

import os
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.sam import Predictor as SAMPredictor

WEIGHTS_DIR = Path(
    os.environ.get("LABELER_WEIGHTS", Path(__file__).resolve().parents[1] / "weights")
)
DEFAULT_DETECTOR = "yolo11n.pt"
SEGMENTER = "mobile_sam.pt"


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = os.environ.get("LABELER_DEVICE") or _pick_device()


class MissingWeights(RuntimeError):
    pass


# Requests arrive on a thread pool. The models aren't safe to call from two
# threads at once, and the SAM predictor also remembers which image it is on.
_lock = threading.Lock()
_detectors: dict[str, YOLO] = {}
_sam: SAMPredictor | None = None
_sam_image: str | None = None


def _weights(name: str) -> Path:
    path = WEIGHTS_DIR / name
    if not path.is_file():
        raise MissingWeights(f"{name} not found in {WEIGHTS_DIR}")
    return path


def detect(image_path: Path, weights: str = DEFAULT_DETECTOR, conf: float = 0.25) -> list[dict]:
    """Return [{name, score, box: [x1, y1, x2, y2]}] in image pixels."""
    with _lock:
        model = _detectors.get(weights)
        if model is None:
            model = _detectors[weights] = YOLO(_weights(weights))
        result = model.predict(str(image_path), conf=conf, device=DEVICE, verbose=False)[0]

    boxes = result.boxes
    return [
        {"name": result.names[int(cls)], "score": score, "box": xyxy}
        for xyxy, score, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
    ]


def _load_image(image_path: Path) -> None:
    """Point the SAM predictor at an image. Caller holds the lock.

    This runs the image encoder, which is nearly all of SAM's cost. The result
    stays inside the predictor, so further clicks on the same image only run
    the small prompt decoder.
    """
    global _sam, _sam_image
    if _sam is None:
        _sam = SAMPredictor(
            overrides=dict(
                task="segment",
                mode="predict",
                model=str(_weights(SEGMENTER)),
                imgsz=1024,
                conf=0.01,  # keep every candidate mask, we choose between them ourselves
                device=DEVICE,
                save=False,
                verbose=False,
            )
        )
    if _sam_image != str(image_path):
        _sam_image = None
        _sam.set_image(str(image_path))
        _sam_image = str(image_path)


def prepare(image_path: Path) -> None:
    """Encode an image ahead of the first click."""
    with _lock:
        _load_image(image_path)


def segment(image_path: Path, points: list, labels: list[int]) -> tuple[np.ndarray, float] | None:
    """Mask for the object described by the clicks.

    points are [x, y] in image pixels. labels are 1 for "part of the object"
    and 0 for "not part of it". Returns (mask as uint8 HxW, score) or None.
    """
    with _lock:
        _load_image(image_path)
        # One click is ambiguous (a wheel, or the whole car?), so SAM is asked
        # for its three guesses and the one it rates highest is kept. With more
        # clicks the intent is clear and a single mask is more stable.
        result = _sam(
            points=[points],
            labels=[labels],
            multimask_output=len(points) == 1,
        )[0]

    if result.masks is None or len(result.masks) == 0:
        return None
    scores = result.boxes.conf.cpu().numpy()
    best = int(scores.argmax())
    mask = result.masks.data[best].cpu().numpy().astype(np.uint8)
    return mask, float(scores[best])


def mask_to_polygon(mask: np.ndarray, detail: float = 0.0025) -> list[list[float]] | None:
    """Outline of the largest blob in the mask as a simplified polygon.

    A raw contour has a vertex on every pixel step, far too many to drag
    around by hand. Douglas-Peucker drops vertices that sit within a tolerance
    of the simplified line; the tolerance is a fraction of the perimeter so
    small and large objects end up with a similar number of points.

    Holes and detached fragments are discarded.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    tolerance = max(1.0, detail * cv2.arcLength(outline, True))
    outline = cv2.approxPolyDP(outline, tolerance, True)
    if len(outline) < 3:
        return None
    return outline.reshape(-1, 2).astype(float).tolist()
