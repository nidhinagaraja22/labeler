from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from .. import stats
from ..db import get_db, get_or_404
from ..models import Image, WorkSession
from ..schemas import SessionIn

router = APIRouter(prefix="/api", tags=["stats"])


@router.post("/images/{image_id}/sessions", status_code=204)
def log_session(image_id: int, body: SessionIn, db: Session = Depends(get_db)):
    """The editor reports the effort of one visit to an image when the user leaves it."""
    image = get_or_404(db, Image, image_id)
    db.add(
        WorkSession(
            image_id=image.id,
            active_ms=body.active_ms,
            clicks=body.clicks,
            keys=body.keys,
            # taken from the project, not the client, so the mode can't be mislabelled
            assist=image.project.assist,
        )
    )
    db.commit()


@router.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    return stats.overview(db)
