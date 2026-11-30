import io

from PIL import Image

from app.db import IMAGE_DIR
from conftest import png


def test_create_project_cleans_up_label_names(client):
    body = client.post("/api/projects", json={"name": "p", "labels": ["cat", " dog ", "cat", ""]}).json()
    assert [label["name"] for label in body["labels"]] == ["cat", "dog"]
    assert body["assist"] is True


def test_duplicate_names_are_refused(client, project):
    assert client.post("/api/projects", json={"name": "pets"}).status_code == 409
    assert client.post(f"/api/projects/{project['id']}/labels", json={"name": "cat"}).status_code == 409


def test_upload_skips_files_that_are_not_images(client, project):
    files = [
        ("files", ("b.png", png(), "image/png")),
        ("files", ("notes.txt", b"hello", "text/plain")),
    ]
    body = client.post(f"/api/projects/{project['id']}/images", files=files).json()
    assert [image["filename"] for image in body["added"]] == ["b.png"]
    assert body["rejected"] == ["notes.txt"]


def test_upload_rejects_an_image_too_large_to_decode(client, project, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # the test image has 20,000
    files = [("files", ("huge.png", png(), "image/png"))]
    body = client.post(f"/api/projects/{project['id']}/images", files=files).json()
    assert (body["added"], body["rejected"]) == ([], ["huge.png"])


def test_upload_applies_exif_rotation(client, project):
    # orientation 6 means "rotate 90 degrees to display": a 200x100 file is a 100x200 picture
    img = Image.new("RGB", (200, 100))
    exif = img.getexif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)

    files = [("files", ("phone.jpg", buf.getvalue(), "image/jpeg"))]
    added = client.post(f"/api/projects/{project['id']}/images", files=files).json()["added"][0]
    assert (added["width"], added["height"]) == (100, 200)


def test_thumbnail_is_small(client, project):
    big = [("files", ("big.png", png(1600, 800), "image/png"))]
    image_id = client.post(f"/api/projects/{project['id']}/images", files=big).json()["added"][0]["id"]
    thumb = Image.open(io.BytesIO(client.get(f"/api/images/{image_id}/thumb").content))
    assert thumb.size == (320, 160)


def test_deleting_a_project_removes_rows_and_files(client, project):
    client.post("/api/images/1/annotations", json={"label_id": 1, "kind": "box", "points": [[1, 1], [50, 50]]})
    assert len(list(IMAGE_DIR.iterdir())) == 1

    assert client.delete(f"/api/projects/{project['id']}").status_code == 204
    assert client.get("/api/projects").json() == []
    assert client.get("/api/images/1/annotations").status_code == 404
    assert list(IMAGE_DIR.iterdir()) == []


def test_project_counts_done_images(client, project):
    # three images, two of them done: one done image would also pass if the
    # count were a boolean rather than a sum
    files = [("files", (f"{name}.png", png(), "image/png")) for name in ("b", "c")]
    client.post(f"/api/projects/{project['id']}/images", files=files)
    for image_id in (1, 2):
        client.patch(f"/api/images/{image_id}", json={"done": True})

    body = client.get(f"/api/projects/{project['id']}").json()
    assert (body["image_count"], body["done_count"]) == (3, 2)
    listed = next(p for p in client.get("/api/projects").json() if p["id"] == project["id"])
    assert (listed["image_count"], listed["done_count"]) == (3, 2)
