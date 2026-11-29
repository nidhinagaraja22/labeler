import io
import json
import zipfile

import pytest

from conftest import png


def export(client, project, **params) -> zipfile.ZipFile:
    response = client.get(f"/api/projects/{project['id']}/export", params=params)
    assert response.status_code == 200
    return zipfile.ZipFile(io.BytesIO(response.content))


@pytest.fixture
def labelled(client, project):
    """One box (cat) and one triangle (dog) on the 200x100 image."""
    client.post("/api/images/1/annotations", json={"label_id": 1, "kind": "box", "points": [[20, 10], [120, 60]]})
    client.post(
        "/api/images/1/annotations",
        json={"label_id": 2, "kind": "polygon", "points": [[0, 0], [100, 0], [0, 50]], "source": "sam", "score": 0.9},
    )
    return project


def test_coco_export(client, labelled):
    zf = export(client, labelled, format="coco")
    assert sorted(zf.namelist()) == ["annotations.json", "images/a.png"]

    coco = json.loads(zf.read("annotations.json"))
    assert [(c["id"], c["name"]) for c in coco["categories"]] == [(1, "cat"), (2, "dog")]
    assert coco["images"] == [{"id": 1, "file_name": "a.png", "width": 200, "height": 100}]

    box, triangle = coco["annotations"]
    assert box["bbox"] == [20, 10, 100, 50]  # x, y, width, height
    assert box["area"] == 5000
    assert box["segmentation"] == []
    assert triangle["segmentation"] == [[0, 0, 100, 0, 0, 50]]
    assert triangle["area"] == 2500  # half of 100 x 50
    assert triangle["attributes"] == {"source": "sam", "edited": False}


def test_yolo_export_uses_centre_and_size_as_fractions(client, labelled):
    zf = export(client, labelled, format="yolo")
    lines = zf.read("labels/a.txt").decode().splitlines()
    # box 20..120 x 10..60 in a 200x100 image: centre (70, 35), size (100, 50)
    assert lines[0] == "0 0.350000 0.350000 0.500000 0.500000"
    assert lines[1].startswith("1 ")
    assert "0: \"cat\"" in zf.read("data.yaml").decode()


def test_yolo_seg_export_writes_polygons(client, labelled):
    zf = export(client, labelled, format="yolo-seg")
    box, triangle = zf.read("labels/a.txt").decode().splitlines()
    assert len(box.split()) == 1 + 8  # a box becomes its four corners
    assert triangle == "1 0.000000 0.000000 0.500000 0.000000 0.000000 0.500000"


def test_images_with_the_same_name_do_not_overwrite_each_other(client, project):
    again = [("files", ("a.png", png(color="olive"), "image/png"))]
    client.post(f"/api/projects/{project['id']}/images", files=again)
    names = export(client, project, format="yolo").namelist()
    assert {"images/a.png", "images/a_2.png", "labels/a.txt", "labels/a_2.txt"} <= set(names)


def test_only_done_filter(client, project):
    more = [("files", ("b.png", png(), "image/png"))]
    client.post(f"/api/projects/{project['id']}/images", files=more)
    client.patch("/api/images/2", json={"done": True})
    assert export(client, project, only_done=True).namelist() == ["images/b.png", "annotations.json"]


def test_nothing_to_export(client):
    project = client.post("/api/projects", json={"name": "empty"}).json()
    assert client.get(f"/api/projects/{project['id']}/export").status_code == 409
