from collections import Counter

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .. import vision
from ..db import IMAGE_DIR, get_db, get_or_404
from ..models import Annotation, Image
from ..schemas import DetectIn, DetectOut, SegmentIn, SegmentOut

router = APIRouter(prefix="/api", tags=["assist"])

# a new detection overlapping an existing annotation of the same label by more
# than this is treated as the same object
SAME_OBJECT_IOU = 0.6


def _path(image: Image):
    # enforced here as well as in the UI, so a manual-only project stays manual
    if not image.project.assist:
        raise HTTPException(403, "AI assistance is switched off for this project")
    path = IMAGE_DIR / image.stored_as
    if not path.exists():
        raise HTTPException(404, "image file is missing from disk")
    return path


def _bbox(points) -> list[float]:
    xs, ys = zip(*points)
    return [min(xs), min(ys), max(xs), max(ys)]


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except vision.MissingWeights as err:
        raise HTTPException(503, str(err))


@router.post("/images/{image_id}/detect", response_model=DetectOut)
def detect(image_id: int, body: DetectIn, db: Session = Depends(get_db)):
    """Pre-label an image with the detector.

    Detections whose class matches one of the project's labels (by name) are
    saved as box annotations. The rest are counted in `skipped` so the UI can
    offer to add those labels. Running it again replaces the earlier
    suggestions, except ones the user has already corrected, and never adds a
    box on an object that already has one.
    """
    image = get_or_404(db, Image, image_id)
    project = image.project
    labels = [label.name for label in project.labels]
    found = _run(vision.detect, _path(image), project.detector, body.conf, labels)

    by_name = {label.name.lower(): label.id for label in project.labels}
    db.execute(
        delete(Annotation).where(
            Annotation.image_id == image.id,
            Annotation.source == "detector",
            Annotation.edited.is_(False),
        )
    )
    # what survived the delete: manual work and corrected suggestions
    kept = db.scalars(select(Annotation).where(Annotation.image_id == image.id)).all()
    # A corrected suggestion blocks any new detection at its place, whatever
    # the class: if the user changed "dog" to "cat", the model still says
    # "dog" there and must not add it back. Other shapes block only their own label.
    taken = [(None if a.source == "detector" else a.label_id, _bbox(a.points)) for a in kept]

    saved, skipped = [], Counter()
    for det in found:
        label_id = by_name.get(det["name"].lower())
        if label_id is None:
            skipped[det["name"]] += 1
            continue
        # the object is already annotated, don't put a second box on it
        if any(
            lid in (None, label_id) and _iou(det["box"], box) > SAME_OBJECT_IOU
            for lid, box in taken
        ):
            continue
        x1, y1, x2, y2 = (round(v, 2) for v in det["box"])
        ann = Annotation(
            image_id=image.id,
            label_id=label_id,
            kind="box",
            points=[[x1, y1], [x2, y2]],
            source="detector",
            score=round(det["score"], 4),
        )
        db.add(ann)
        saved.append(ann)
    db.commit()
    return DetectOut(annotations=saved, skipped=skipped)


@router.post("/images/{image_id}/prepare", status_code=204)
def prepare(image_id: int, db: Session = Depends(get_db)):
    """Encode the image for the segmenter so the first click doesn't have to wait for it."""
    _run(vision.prepare, _path(get_or_404(db, Image, image_id)))


@router.post("/images/{image_id}/segment", response_model=SegmentOut)
def segment(image_id: int, body: SegmentIn, db: Session = Depends(get_db)):
    """Turn clicks, a rough box, or both into a polygon. Nothing is saved; the
    client keeps refining and stores the final shape as a normal annotation."""
    image = get_or_404(db, Image, image_id)
    out = _run(vision.segment, _path(image), body.points, body.labels, body.box)
    polygon = vision.mask_to_polygon(out[0]) if out else None
    if polygon is None:
        raise HTTPException(422, "no object found there")
    return SegmentOut(points=polygon, score=round(out[1], 4))
