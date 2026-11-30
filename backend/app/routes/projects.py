from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import Integer, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import vision
from ..db import IMAGE_DIR, get_db, get_or_404
from ..models import Image, Label, Project
from ..schemas import LabelIn, LabelOut, ProjectIn, ProjectOut, ProjectPatch

router = APIRouter(prefix="/api", tags=["projects"])

PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
    "#9a6324", "#800000", "#808000", "#000075", "#ffe119",
]


def _with_counts(db: Session, project: Project) -> ProjectOut:
    # done is a boolean column, so its sum has to be cast: otherwise SQLAlchemy
    # reads the total back as a boolean and every non-zero count becomes 1
    total, done = db.execute(
        select(
            func.count(Image.id),
            func.coalesce(func.sum(func.cast(Image.done, Integer)), 0),
        ).where(Image.project_id == project.id)
    ).one()
    out = ProjectOut.model_validate(project)
    out.image_count, out.done_count = total, int(done)
    return out


@router.get("/projects", response_model=list[ProjectOut])
def list_projects(db: Session = Depends(get_db)):
    projects = db.scalars(select(Project).order_by(Project.created_at.desc())).all()
    return [_with_counts(db, p) for p in projects]


@router.post("/projects", response_model=ProjectOut, status_code=201)
def create_project(body: ProjectIn, db: Session = Depends(get_db)):
    project = Project(name=body.name.strip(), assist=body.assist, detector=vision.default_detector())
    names = list(dict.fromkeys(n.strip() for n in body.labels if n.strip()))
    for i, name in enumerate(names):
        project.labels.append(Label(name=name, color=PALETTE[i % len(PALETTE)]))
    db.add(project)
    try:
        db.commit()
    except IntegrityError:
        raise HTTPException(409, "a project with that name already exists")
    return _with_counts(db, project)


@router.get("/projects/{project_id}", response_model=ProjectOut)
def get_project(project_id: int, db: Session = Depends(get_db)):
    return _with_counts(db, get_or_404(db, Project, project_id))


@router.patch("/projects/{project_id}", response_model=ProjectOut)
def update_project(project_id: int, body: ProjectPatch, db: Session = Depends(get_db)):
    project = get_or_404(db, Project, project_id)
    if body.assist is not None:
        project.assist = body.assist
    if body.detector is not None:
        if body.detector not in vision.detectors():
            raise HTTPException(422, f"no detector weights named {body.detector}")
        project.detector = body.detector
    db.commit()
    return _with_counts(db, project)


@router.get("/detectors", response_model=list[str])
def list_detectors():
    return vision.detectors()


@router.delete("/projects/{project_id}", status_code=204)
def delete_project(project_id: int, db: Session = Depends(get_db)):
    project = get_or_404(db, Project, project_id)
    files = [IMAGE_DIR / img.stored_as for img in project.images]
    db.delete(project)
    db.commit()
    for f in files:
        f.unlink(missing_ok=True)


@router.post("/projects/{project_id}/labels", response_model=LabelOut, status_code=201)
def add_label(project_id: int, body: LabelIn, db: Session = Depends(get_db)):
    project = get_or_404(db, Project, project_id)
    color = body.color or PALETTE[len(project.labels) % len(PALETTE)]
    label = Label(project_id=project.id, name=body.name.strip(), color=color)
    db.add(label)
    try:
        db.commit()
    except IntegrityError:
        raise HTTPException(409, "this project already has a label with that name")
    return label


@router.patch("/labels/{label_id}", response_model=LabelOut)
def update_label(label_id: int, body: LabelIn, db: Session = Depends(get_db)):
    label = get_or_404(db, Label, label_id)
    label.name = body.name.strip()
    if body.color:
        label.color = body.color
    try:
        db.commit()
    except IntegrityError:
        raise HTTPException(409, "this project already has a label with that name")
    return label


@router.delete("/labels/{label_id}", status_code=204)
def delete_label(label_id: int, db: Session = Depends(get_db)):
    # annotations using the label go with it (FK cascade)
    db.delete(get_or_404(db, Label, label_id))
    db.commit()
