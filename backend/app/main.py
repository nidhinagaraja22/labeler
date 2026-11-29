import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from . import models  # noqa: F401  (registers the tables on Base)
from .db import create_schema
from .routes import annotations, assist, export, images, projects, stats

create_schema()

app = FastAPI(title="Labeler")
app.include_router(projects.router)
app.include_router(images.router)
app.include_router(annotations.router)
app.include_router(assist.router)
app.include_router(export.router)
app.include_router(stats.router)


@app.get("/api/health")
def health():
    return {"ok": True}


# When the frontend has been built, serve it from here too, so the whole app
# is one process on one port. Mounted last: the API routes above take priority.
STATIC_DIR = Path(
    os.environ.get("LABELER_STATIC", Path(__file__).resolve().parents[2] / "frontend" / "dist")
)
if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
