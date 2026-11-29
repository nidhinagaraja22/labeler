from sqlalchemy import inspect, text

from app.db import create_schema, engine
from conftest import png


def make_project(client, name, assist, objects, seconds, clicks, done=True):
    """A project with one image, some boxes on it and one logged work session."""
    project = client.post("/api/projects", json={"name": name, "labels": ["cat"], "assist": assist}).json()
    files = [("files", ("a.png", png(), "image/png"))]
    image_id = client.post(f"/api/projects/{project['id']}/images", files=files).json()["added"][0]["id"]
    label_id = project["labels"][0]["id"]
    for i in range(objects):
        box = {"label_id": label_id, "kind": "box", "points": [[i * 20, 10], [i * 20 + 15, 60]]}
        client.post(f"/api/images/{image_id}/annotations", json=box)
    client.post(f"/api/images/{image_id}/sessions", json={"active_ms": seconds * 1000, "clicks": clicks, "keys": 0})
    client.patch(f"/api/images/{image_id}", json={"done": done})
    return image_id


def test_manual_against_assisted(client):
    make_project(client, "manual", assist=False, objects=4, seconds=60, clicks=40)
    make_project(client, "assisted", assist=True, objects=4, seconds=15, clicks=8)

    comparison = client.get("/api/stats").json()["comparison"]
    assert comparison["manual"]["seconds_per_object"] == 15
    assert comparison["assisted"]["seconds_per_object"] == 3.75
    assert comparison["assisted"]["actions_per_object"] == 2
    assert comparison["saved_percent"] == {
        "seconds_per_image": 75.0,
        "seconds_per_object": 75.0,
        "actions_per_object": 80.0,
    }


def test_unfinished_images_are_left_out(client):
    make_project(client, "half", assist=True, objects=2, seconds=500, clicks=99, done=False)
    effort = client.get("/api/stats").json()["projects"][0]["effort"]
    assert effort["images"] == 0
    assert effort["seconds_per_object"] is None


def test_sessions_on_one_image_add_up(client):
    image_id = make_project(client, "p", assist=True, objects=2, seconds=10, clicks=5)
    client.post(f"/api/images/{image_id}/sessions", json={"active_ms": 4000, "clicks": 1, "keys": 2})
    effort = client.get("/api/stats").json()["projects"][0]["effort"]
    assert (effort["seconds"], effort["actions"]) == (14.0, 8)


def test_what_happened_to_ai_suggestions(client, project, fake_detector):
    kept, corrected = client.post("/api/images/1/detect", json={}).json()["annotations"]
    client.patch(f"/api/annotations/{corrected['id']}", json={"points": [[100, 25], [180, 90]]})

    mask = {"label_id": 1, "kind": "polygon", "points": [[0, 0], [9, 0], [0, 9]], "source": "sam", "score": 0.5}
    mask_id = client.post("/api/images/1/annotations", json=mask).json()["id"]
    client.delete(f"/api/annotations/{mask_id}")

    suggestions = client.get("/api/stats").json()["projects"][0]["suggestions"]
    assert suggestions["detector"] == {"kept": 1, "edited": 1, "rejected": 0}
    assert suggestions["sam"] == {"kept": 0, "edited": 0, "rejected": 1}
    assert kept["edited"] is False


def test_project_switched_part_way_is_kept_out_of_the_comparison(client):
    image_id = make_project(client, "switched", assist=False, objects=2, seconds=30, clicks=10)
    client.patch("/api/projects/1", json={"assist": True})
    client.post(f"/api/images/{image_id}/sessions", json={"active_ms": 5000, "clicks": 2, "keys": 0})

    stats = client.get("/api/stats").json()
    assert stats["projects"][0]["mixed_modes"] is True
    assert stats["comparison"]["assisted"]["images"] == 0
    assert stats["comparison"]["manual"]["images"] == 0


def test_session_values_are_validated(client, project):
    bad = {"active_ms": -1, "clicks": 0, "keys": 0}
    assert client.post("/api/images/1/sessions", json=bad).status_code == 422


def test_old_database_gets_new_columns(client, project):
    # what a database from before the "assist" switch looked like
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE projects DROP COLUMN assist"))
    create_schema()

    columns = {col["name"] for col in inspect(engine).get_columns("projects")}
    assert "assist" in columns
    assert client.get(f"/api/projects/{project['id']}").json()["assist"] is True
