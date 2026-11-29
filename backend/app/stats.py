"""Effort and suggestion-quality numbers computed from what the app has logged.

Effort is counted over images that are marked done and have logged work, so
half-finished images don't make the per-object figures look better than they are.
"""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .models import Annotation, Image, Project, WorkSession


def _ratio(a: float, b: float) -> float | None:
    return round(a / b, 2) if b else None


def _effort(rows: list[dict]) -> dict:
    """Pool per-image rows into totals and per-image / per-object averages."""
    seconds = sum(r["seconds"] for r in rows)
    actions = sum(r["clicks"] + r["keys"] for r in rows)
    objects = sum(r["objects"] for r in rows)
    return {
        "images": len(rows),
        "objects": objects,
        "seconds": round(seconds, 1),
        "actions": actions,
        "seconds_per_image": _ratio(seconds, len(rows)),
        "seconds_per_object": _ratio(seconds, objects),
        "actions_per_object": _ratio(actions, objects),
    }


def project_stats(db: Session, project: Project) -> dict:
    in_project = Image.project_id == project.id

    # Work logged under both settings of the AI switch means the switch was
    # flipped part-way through. Such a project is neither manual nor assisted.
    modes = db.scalars(
        select(WorkSession.assist)
        .join(Image, Image.id == WorkSession.image_id)
        .where(in_project)
        .distinct()
    ).all()

    worked = {
        image_id: (ms, clicks, keys)
        for image_id, ms, clicks, keys in db.execute(
            select(
                WorkSession.image_id,
                func.sum(WorkSession.active_ms),
                func.sum(WorkSession.clicks),
                func.sum(WorkSession.keys),
            )
            .join(Image, Image.id == WorkSession.image_id)
            .where(in_project)
            .group_by(WorkSession.image_id)
        )
    }
    objects = dict(
        db.execute(
            select(Annotation.image_id, func.count())
            .join(Image, Image.id == Annotation.image_id)
            .where(in_project)
            .group_by(Annotation.image_id)
        ).all()
    )

    per_image = []
    for image in project.images:
        if not image.done or image.id not in worked:
            continue
        ms, clicks, keys = worked[image.id]
        per_image.append(
            {
                "image_id": image.id,
                "filename": image.filename,
                "seconds": round(ms / 1000, 1),
                "clicks": clicks,
                "keys": keys,
                "objects": objects.get(image.id, 0),
            }
        )

    # What became of the AI's suggestions: left as they were, corrected, or deleted.
    suggestions = {s: {"kept": 0, "edited": 0, "rejected": 0} for s in ("detector", "sam")}
    manual = 0
    tally = db.execute(
        select(Annotation.source, Annotation.edited, func.count())
        .join(Image, Image.id == Annotation.image_id)
        .where(in_project)
        .group_by(Annotation.source, Annotation.edited)
    )
    for source, edited, n in tally:
        if source == "manual":
            manual += n
        else:
            suggestions[source]["edited" if edited else "kept"] = n
    suggestions["detector"]["rejected"] = sum(i.rejected_detector for i in project.images)
    suggestions["sam"]["rejected"] = sum(i.rejected_sam for i in project.images)

    return {
        "project": {"id": project.id, "name": project.name, "assist": project.assist},
        "mixed_modes": len(modes) > 1,
        "images": len(project.images),
        "done": sum(i.done for i in project.images),
        "manual_objects": manual,
        "effort": _effort(per_image),
        "suggestions": suggestions,
        "per_image": per_image,
    }


def _saved(manual: float | None, assisted: float | None) -> float | None:
    """Percent less effort with assistance. Negative means assistance cost more."""
    if not manual or assisted is None:
        return None
    return round((manual - assisted) / manual * 100, 1)


def overview(db: Session) -> dict:
    projects = [project_stats(db, p) for p in db.scalars(select(Project).order_by(Project.id))]

    pooled = {}
    for mode, assist in (("manual", False), ("assisted", True)):
        rows = [
            row
            for p in projects
            if p["project"]["assist"] == assist and not p["mixed_modes"]
            for row in p["per_image"]
        ]
        pooled[mode] = _effort(rows)

    manual, assisted = pooled["manual"], pooled["assisted"]
    return {
        "projects": projects,
        "comparison": {
            **pooled,
            "saved_percent": {
                key: _saved(manual[key], assisted[key])
                for key in ("seconds_per_image", "seconds_per_object", "actions_per_object")
            },
        },
    }
