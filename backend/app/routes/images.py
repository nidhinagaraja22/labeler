import io
import uuid

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image as PILImage
from PIL import ImageOps, UnidentifiedImageError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import IMAGE_DIR, get_db, get_or_404
from ..models import Annotation, Image, Project
from ..schemas import ImageOut, ImagePatch, UploadResult

router = APIRouter(prefix="/api", tags=["images"])

THUMB_SIZE = 320


def _save(upload: UploadFile) -> tuple[str, int, int]:
    """Write the upload into IMAGE_DIR and return (stored name, width, height).

    Phone photos carry their rotation in EXIF. Browsers honour it and most
    vision libraries don't, so the rotation is baked into the pixels here and
    every later consumer sees the same orientation.
    """
    img = PILImage.open(upload.file)
    keep_png = img.format == "PNG"
    img = ImageOps.exif_transpose(img)

    name = uuid.uuid4().hex
    if keep_png:
        name += ".png"
        if img.mode not in ("RGB", "RGBA", "L"):
            img = img.convert("RGBA")
        img.save(IMAGE_DIR / name)
    else:
        name += ".jpg"
        img.convert("RGB").save(IMAGE_DIR / name, quality=95)
    return name, img.width, img.height


@router.post("/projects/{project_id}/images", response_model=UploadResult, status_code=201)
def upload_images(project_id: int, files: list[UploadFile], db: Session = Depends(get_db)):
    project = get_or_404(db, Project, project_id)
    added, rejected = [], []
    for upload in files:
        try:
            stored_as, w, h = _save(upload)
        except (UnidentifiedImageError, PILImage.DecompressionBombError, OSError):
            # not an image, a damaged one, or one too large to decode safely
            rejected.append(upload.filename or "unnamed file")
            continue
        image = Image(
            project_id=project.id,
            filename=upload.filename or stored_as,
            stored_as=stored_as,
            width=w,
            height=h,
        )
        db.add(image)
        added.append(image)
    db.commit()
    return UploadResult(added=[ImageOut.model_validate(i) for i in added], rejected=rejected)


@router.get("/projects/{project_id}/images", response_model=list[ImageOut])
def list_images(project_id: int, db: Session = Depends(get_db)):
    get_or_404(db, Project, project_id)
    rows = db.execute(
        select(Image, func.count(Annotation.id))
        .outerjoin(Annotation)
        .where(Image.project_id == project_id)
        .group_by(Image.id)
        .order_by(Image.id)
    ).all()
    out = []
    for image, n in rows:
        item = ImageOut.model_validate(image)
        item.annotation_count = n
        out.append(item)
    return out


def _path(db: Session, image_id: int):
    path = IMAGE_DIR / get_or_404(db, Image, image_id).stored_as
    if not path.exists():
        raise HTTPException(404, "image file is missing from disk")
    return path


# a stored file never changes, so the browser may keep it
CACHE = {"Cache-Control": "private, max-age=86400"}


@router.get("/images/{image_id}/file")
def image_file(image_id: int, db: Session = Depends(get_db)):
    return FileResponse(_path(db, image_id), headers=CACHE)


@router.get("/images/{image_id}/thumb")
def image_thumb(image_id: int, db: Session = Depends(get_db)):
    """Small JPEG for the image grid, so it doesn't pull every full-size photo."""
    with PILImage.open(_path(db, image_id)) as img:
        img.thumbnail((THUMB_SIZE, THUMB_SIZE))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=80)
    return Response(buf.getvalue(), media_type="image/jpeg", headers=CACHE)


@router.patch("/images/{image_id}", response_model=ImageOut)
def update_image(image_id: int, body: ImagePatch, db: Session = Depends(get_db)):
    image = get_or_404(db, Image, image_id)
    image.done = body.done
    db.commit()
    out = ImageOut.model_validate(image)
    out.annotation_count = len(image.annotations)
    return out


@router.delete("/images/{image_id}", status_code=204)
def delete_image(image_id: int, db: Session = Depends(get_db)):
    image = get_or_404(db, Image, image_id)
    path = IMAGE_DIR / image.stored_as
    db.delete(image)
    db.commit()
    path.unlink(missing_ok=True)
