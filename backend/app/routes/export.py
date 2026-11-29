import os
import re
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from .. import export
from ..db import get_db, get_or_404
from ..models import Project

router = APIRouter(prefix="/api", tags=["export"])


@router.get("/projects/{project_id}/export")
def export_project(
    project_id: int,
    format: Literal["coco", "yolo", "yolo-seg"] = "coco",
    only_done: bool = False,
    db: Session = Depends(get_db),
):
    project = get_or_404(db, Project, project_id)
    images = [image for image in project.images if image.done or not only_done]
    if not images:
        raise HTTPException(409, "no images to export")

    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp.close()
    try:
        export.write_zip(Path(tmp.name), project, images, format)
    except Exception:
        os.unlink(tmp.name)
        raise

    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", project.name).strip("_") or "project"
    return FileResponse(
        tmp.name,
        media_type="application/zip",
        filename=f"{slug}_{format}.zip",
        background=BackgroundTask(os.unlink, tmp.name),
    )
