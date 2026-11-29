import numpy as np

from app import vision


def boxes(client):
    return [ann["points"] for ann in client.get("/api/images/1/annotations").json()]


def test_detect_saves_known_classes_and_reports_the_rest(client, project, fake_detector):
    body = client.post("/api/images/1/detect", json={}).json()
    assert [(a["label_id"], a["source"], a["score"]) for a in body["annotations"]] == [
        (1, "detector", 0.9),
        (2, "detector", 0.8),
    ]
    assert body["skipped"] == {"bus": 1}  # the project has no "bus" label


def test_the_project_labels_are_what_the_detector_looks_for(client, project, fake_detector):
    client.post(f"/api/projects/{project['id']}/labels", json={"name": "scratch on metal"})
    client.post("/api/images/1/detect", json={})
    assert fake_detector.calls[-1]["classes"] == ["cat", "dog", "scratch on metal"]


def test_new_projects_get_the_open_vocabulary_detector_when_installed(client, monkeypatch):
    monkeypatch.setattr(vision, "detectors", lambda: ["yolo11n.pt", "yoloe-26s-seg.pt"])
    assert client.post("/api/projects", json={"name": "a"}).json()["detector"] == "yoloe-26s-seg.pt"
    monkeypatch.setattr(vision, "detectors", lambda: ["yolo11n.pt"])
    assert client.post("/api/projects", json={"name": "b"}).json()["detector"] == "yolo11n.pt"


def test_open_vocabulary_detector_without_labels_finds_nothing():
    # no labels means nothing to look for; the model is not even loaded
    assert vision.detect("unused.jpg", "yoloe-26s-seg.pt", 0.1, []) == []


def test_confidence_threshold_is_passed_to_the_model(client, project, fake_detector):
    body = client.post("/api/images/1/detect", json={"conf": 0.85}).json()
    assert len(body["annotations"]) == 1


def test_detect_again_replaces_untouched_suggestions(client, project, fake_detector):
    client.post("/api/images/1/detect", json={})
    client.post("/api/images/1/detect", json={})
    assert len(boxes(client)) == 2


def test_detect_again_keeps_corrected_boxes_without_duplicating(client, project, fake_detector):
    first = client.post("/api/images/1/detect", json={}).json()["annotations"][0]
    client.patch(f"/api/annotations/{first['id']}", json={"points": [[12, 12], [60, 60]]})

    client.post("/api/images/1/detect", json={})
    # still one cat box (the corrected one) and one dog box
    assert sorted(boxes(client)) == [[[12, 12], [60, 60]], [[100, 20], [180, 90]]]


def test_detect_does_not_box_an_object_drawn_by_hand(client, project, fake_detector):
    client.post("/api/images/1/annotations", json={"label_id": 1, "kind": "box", "points": [[11, 11], [61, 61]]})
    body = client.post("/api/images/1/detect", json={}).json()
    assert [a["label_id"] for a in body["annotations"]] == [2]


def test_manual_project_refuses_ai(client, project, fake_detector):
    client.patch(f"/api/projects/{project['id']}", json={"assist": False})
    assert client.post("/api/images/1/detect", json={}).status_code == 403
    assert client.post("/api/images/1/segment", json={"points": [[5, 5]], "labels": [1]}).status_code == 403


def test_segment_returns_a_polygon(client, project, monkeypatch):
    mask = np.zeros((100, 200), np.uint8)
    mask[20:60, 30:90] = 1
    seen = {}

    def fake_segment(path, points, labels, box=None):
        seen.update(points=points, box=box)
        return mask, 0.93

    monkeypatch.setattr(vision, "segment", fake_segment)

    body = client.post("/api/images/1/segment", json={"points": [[50, 40]], "labels": [1]}).json()
    assert body["score"] == 0.93
    assert sorted(body["points"]) == [[30, 20], [30, 59], [89, 20], [89, 59]]

    # a box on its own is enough, and reaches the model
    response = client.post("/api/images/1/segment", json={"box": [25, 15, 95, 65]})
    assert response.status_code == 200
    assert seen == {"points": [], "box": (25, 15, 95, 65)}


def test_segment_needs_a_box_or_a_positive_click(client, project):
    only_negative = {"points": [[5, 5]], "labels": [0]}
    assert client.post("/api/images/1/segment", json=only_negative).status_code == 422
    assert client.post("/api/images/1/segment", json={}).status_code == 422


def test_detect_again_does_not_undo_a_class_correction(client, project, fake_detector):
    cat = client.post("/api/images/1/detect", json={}).json()["annotations"][0]
    client.patch(f"/api/annotations/{cat['id']}", json={"label_id": 2})  # it was a dog

    client.post("/api/images/1/detect", json={})
    labels = sorted(ann["label_id"] for ann in client.get("/api/images/1/annotations").json())
    assert labels == [2, 2]  # the model's "cat" at that spot was not added back


def test_unknown_detector_weights_are_refused(client, project):
    response = client.patch(f"/api/projects/{project['id']}", json={"detector": "missing.pt"})
    assert response.status_code == 422


# mask_to_polygon is plain geometry, so it is tested for real


def test_polygon_keeps_only_the_largest_blob():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:50, 10:50] = 1  # the object
    mask[80:84, 80:84] = 1  # a stray speck
    polygon = vision.mask_to_polygon(mask)
    assert max(x for x, _ in polygon) < 60


def test_polygon_of_a_circle_is_simplified():
    yy, xx = np.mgrid[:200, :200]
    mask = ((xx - 100) ** 2 + (yy - 100) ** 2 < 80**2).astype(np.uint8)
    polygon = vision.mask_to_polygon(mask)
    assert 8 <= len(polygon) <= 60  # the raw contour has several hundred points


def test_empty_mask_gives_no_polygon():
    assert vision.mask_to_polygon(np.zeros((50, 50), np.uint8)) is None
