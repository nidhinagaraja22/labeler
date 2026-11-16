from fastapi import FastAPI

from . import models  # noqa: F401  (registers the tables on Base)
from .db import Base, engine
from .routes import annotations, assist, images, projects

Base.metadata.create_all(engine)

app = FastAPI(title="Labeler")
app.include_router(projects.router)
app.include_router(images.router)
app.include_router(annotations.router)
app.include_router(assist.router)


@app.get("/api/health")
def health():
    return {"ok": True}
