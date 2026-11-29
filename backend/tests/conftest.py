import io
import os
import tempfile

# The app picks its data folder when it is imported, so this has to come first.
# Tests never touch backend/data.
os.environ["LABELER_DATA"] = tempfile.mkdtemp(prefix="labeler-tests-")

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import vision
from app.db import IMAGE_DIR, Base, create_schema, engine
from app.main import app


@pytest.fixture
def client():
    """API client on an empty database."""
    Base.metadata.drop_all(engine)
    create_schema()
    for leftover in IMAGE_DIR.iterdir():
        leftover.unlink()
    return TestClient(app)


def png(width=200, height=100, color="navy") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def project(client):
    """A project with labels cat (id 1) and dog (id 2) and one 200x100 image (id 1)."""
    body = client.post("/api/projects", json={"name": "pets", "labels": ["cat", "dog"]}).json()
    client.post(f"/api/projects/{body['id']}/images", files=[("files", ("a.png", png(), "image/png"))])
    return body


@pytest.fixture
def fake_detector(monkeypatch):
    """Replace the detector with fixed output, so tests need no weights and run instantly.

    Returns the list the fake will report; tests change it to script the model.
    """
    class Found(list):
        pass

    found = Found([
        {"name": "cat", "score": 0.9, "box": [10.0, 10.0, 60.0, 60.0]},
        {"name": "dog", "score": 0.8, "box": [100.0, 20.0, 180.0, 90.0]},
        {"name": "bus", "score": 0.7, "box": [0.0, 0.0, 30.0, 30.0]},
    ])
    calls = []

    def fake_detect(path, weights, conf, classes=None):
        calls.append({"weights": weights, "classes": classes})
        return [d for d in found if d["score"] >= conf]

    monkeypatch.setattr(vision, "detect", fake_detect)
    found.calls = calls  # what the app asked the model for, newest last
    return found
