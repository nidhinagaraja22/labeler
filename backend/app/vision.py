"""The models behind the assist endpoints.

Detectors propose boxes for a whole image. Two kinds are supported:
  YOLOE (open vocabulary)  looks for whatever the project's labels name, so it
                           works with classes it was never trained on
  YOLO11n and fine-tuned   fixed classes (COCO's 80 for the stock model);
  YOLO models              only labels named like those classes get boxes
Segmenter: MobileSAM, turns clicks or a box into a mask of one object of any kind.

Models are loaded on first use and kept in memory.
"""

import os
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO, YOLOE
from ultralytics.models.sam import Predictor as SAMPredictor
from ultralytics.nn.text_model import MobileCLIPTS
from ultralytics.utils import events as ultralytics_events

# Ultralytics sends anonymous usage statistics to Google Analytics after each
# prediction, training or validation run unless switched off. The app makes no
# outside calls while it runs, so it is switched off here for this process,
# without changing the user's global Ultralytics settings.
ultralytics_events.events.enabled = False

WEIGHTS_DIR = Path(
    os.environ.get("LABELER_WEIGHTS", Path(__file__).resolve().parents[1] / "weights")
)
DEFAULT_DETECTOR = "yolo11n.pt"
OPEN_VOCAB_DETECTOR = "yoloe-26s-seg.pt"
# YOLOE turns label names into embeddings with this text encoder. It is loaded
# from the weights folder; left to itself the library would download it into
# whatever the current directory is.
TEXT_ENCODER = "mobileclip2_b.ts"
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
# open-vocabulary detectors: the label set each is currently set to, and the
# text embeddings of every label set seen so far
_classes: dict[str, tuple[str, ...]] = {}
_embeddings: dict[tuple[str, ...], torch.Tensor] = {}
_sam: SAMPredictor | None = None
_sam_image: str | None = None


def _weights(name: str) -> Path:
    path = WEIGHTS_DIR / name
    if not path.is_file():
        raise MissingWeights(f"{name} not found in {WEIGHTS_DIR}")
    return path


def is_open_vocab(weights: str) -> bool:
    return Path(weights).name.startswith("yoloe")


def detectors() -> list[str]:
    """Detector weight files a project can choose from: everything in the
    weights folder except the segmenter."""
    return sorted(p.name for p in WEIGHTS_DIR.glob("*.pt") if p.name != SEGMENTER)


def default_detector() -> str:
    """Detector for a new project: open vocabulary when it is installed,
    because it works with whatever labels the user makes up."""
    return OPEN_VOCAB_DETECTOR if OPEN_VOCAB_DETECTOR in detectors() else DEFAULT_DETECTOR


def load_detector(weights: str, classes: list[str] | None = None) -> YOLO:
    """The detector for a weights file (a name in the weights folder, or a path).

    An open-vocabulary detector is pointed at `classes` first. Caller holds the
    lock, except single-threaded scripts such as the evaluation.
    """
    path = Path(weights) if Path(weights).is_file() else _weights(weights)
    key = str(path)
    model = _detectors.get(key)
    if model is None:
        if is_open_vocab(key):
            model = YOLOE(str(path))
            # on the CPU: the detector stays there until its first prediction,
            # and encoding a few label names is quick anyway
            model.model.clip_model = MobileCLIPTS(torch.device("cpu"), weight=str(_weights(TEXT_ENCODER)))
        else:
            model = YOLO(str(path))
        _detectors[key] = model

    if is_open_vocab(key):
        wanted = tuple(classes or ())
        if not wanted:
            raise ValueError("an open-vocabulary detector needs at least one class name")
        if _classes.get(key) != wanted:
            if wanted not in _embeddings:
                _embeddings[wanted] = model.model.get_text_pe(list(wanted), cache_clip_model=True)
            model.set_classes(list(wanted), _embeddings[wanted])
            _classes[key] = wanted
    return model


def detect(
    image_path: Path, weights: str = DEFAULT_DETECTOR, conf: float = 0.25, classes: list[str] | None = None
) -> list[dict]:
    """Return [{name, score, box: [x1, y1, x2, y2]}] in image pixels.

    classes are the project's label names. An open-vocabulary detector looks
    for exactly those; a fixed-class detector ignores them.
    """
    if is_open_vocab(weights) and not classes:
        return []
    with _lock:
        model = load_detector(weights, classes)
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


def segment(
    image_path: Path, points: list, labels: list[int], box: list[float] | None = None
) -> tuple[np.ndarray, float] | None:
    """Mask for the object described by clicks, a rough box, or both.

    points are [x, y] in image pixels. labels are 1 for "part of the object"
    and 0 for "not part of it". box is [x1, y1, x2, y2] drawn around the
    object. Returns (mask as uint8 HxW, score) or None.
    """
    prompts = {}
    if points:
        prompts.update(points=[points], labels=[labels])
    if box is not None:
        prompts["bboxes"] = [list(box)]
    with _lock:
        _load_image(image_path)
        # One click on its own is ambiguous (a wheel, or the whole car?), so SAM
        # is asked for its three guesses and the one it rates highest is kept.
        # A box, or several clicks, pin the object down and one mask is more stable.
        result = _sam(**prompts, multimask_output=box is None and len(points) == 1)[0]

    if result.masks is None or len(result.masks) == 0:
        return None
    scores = result.boxes.conf.cpu().numpy()
    best = int(scores.argmax())
    mask = result.masks.data[best].cpu().numpy().astype(np.uint8)
    # The score is SAM's own estimate of mask quality (predicted IoU). It is a
    # regression output and can land slightly outside 0..1.
    return mask, float(np.clip(scores[best], 0.0, 1.0))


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
