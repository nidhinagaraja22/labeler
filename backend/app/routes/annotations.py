from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import get_db, get_or_404
from ..models import Annotation, Image, Label
from ..schemas import AnnotationIn, AnnotationOut, AnnotationPatch, check_shape

router = APIRouter(prefix="/api", tags=["annotations"])


def _fit(kind: str, points, image: Image) -> list[list[float]]:
    """Clamp points to the image and put box corners in top-left, bottom-right order."""
    pts = [
        [min(max(x, 0), image.width), min(max(y, 0), image.height)]
        for x, y in points
    ]
    if kind == "box":
        (x1, y1), (x2, y2) = pts
        pts = [[min(x1, x2), min(y1, y2)], [max(x1, x2), max(y1, y2)]]
        if pts[0][0] == pts[1][0] or pts[0][1] == pts[1][1]:
            raise HTTPException(422, "box has no area")
    return [[round(x, 2), round(y, 2)] for x, y in pts]


def _count_rejection(source: str, image: Image, step: int):
    if source == "detector":
        image.rejected_detector = max(0, image.rejected_detector + step)
    elif source == "sam":
        image.rejected_sam = max(0, image.rejected_sam + step)


def _label_for(db: Session, label_id: int, image: Image) -> Label:
    label = get_or_404(db, Label, label_id)
    if label.project_id != image.project_id:
        raise HTTPException(422, "label belongs to a different project")
    return label


@router.get("/images/{image_id}/annotations", response_model=list[AnnotationOut])
def list_annotations(image_id: int, db: Session = Depends(get_db)):
    return get_or_404(db, Image, image_id).annotations


@router.post("/images/{image_id}/annotations", response_model=AnnotationOut, status_code=201)
def create_annotation(image_id: int, body: AnnotationIn, db: Session = Depends(get_db)):
    image = get_or_404(db, Image, image_id)
    _label_for(db, body.label_id, image)
    ann = Annotation(
        image_id=image.id,
        label_id=body.label_id,
        kind=body.kind,
        points=_fit(body.kind, body.points, image),
        source=body.source,
        score=body.score,
        edited=body.edited and body.source != "manual",
    )
    if body.undo_reject:
        _count_rejection(ann.source, image, -1)
    db.add(ann)
    db.commit()
    return ann


@router.patch("/annotations/{annotation_id}", response_model=AnnotationOut)
def update_annotation(annotation_id: int, body: AnnotationPatch, db: Session = Depends(get_db)):
    ann = get_or_404(db, Annotation, annotation_id)
    ai_made = ann.source != "manual"
    if body.label_id is not None and body.label_id != ann.label_id:
        _label_for(db, body.label_id, ann.image)
        ann.label_id = body.label_id
        # the model got the class wrong: that is a correction, same as fixing the shape
        if ai_made:
            ann.edited = True
    if body.points is not None:
        try:
            check_shape(ann.kind, body.points)
        except ValueError as err:
            raise HTTPException(422, str(err))
        points = _fit(ann.kind, body.points, ann.image)
        if points != ann.points:
            ann.points = points
            if ai_made:
                ann.edited = True
    if body.edited is not None:
        ann.edited = body.edited and ai_made
    db.commit()
    return ann


@router.delete("/annotations/{annotation_id}", status_code=204)
def delete_annotation(annotation_id: int, db: Session = Depends(get_db)):
    ann = get_or_404(db, Annotation, annotation_id)
    # a deleted AI suggestion is a rejected one; count it before the row disappears
    _count_rejection(ann.source, ann.image, +1)
    db.delete(ann)
    db.commit()
