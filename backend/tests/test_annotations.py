import pytest


def add(client, **body):
    body = {"label_id": 1, "kind": "box", "points": [[10, 10], [60, 60]], **body}
    return client.post("/api/images/1/annotations", json=body)


def test_box_is_ordered_and_clipped_to_the_image(client, project):
    # drawn bottom-right to top-left, and past the edges of the 200x100 image
    body = add(client, points=[[250, 80], [20, -5]]).json()
    assert body["points"] == [[20, 0], [200, 80]]


@pytest.mark.parametrize(
    "kind, points",
    [
        ("box", [[5, 5], [5, 90]]),  # no width
        ("box", [[1, 1], [2, 2], [3, 3]]),  # a box has two corners
        ("polygon", [[1, 1], [2, 2]]),  # a polygon needs three points
    ],
)
def test_impossible_shapes_are_refused(client, project, kind, points):
    assert add(client, kind=kind, points=points).status_code == 422


def test_label_must_belong_to_the_same_project(client, project):
    other = client.post("/api/projects", json={"name": "other", "labels": ["car"]}).json()
    assert add(client, label_id=other["labels"][0]["id"]).status_code == 422


def test_moving_an_ai_shape_marks_it_edited(client, project):
    ann = add(client, source="detector", score=0.9).json()
    assert ann["edited"] is False

    same = client.patch(f"/api/annotations/{ann['id']}", json={"points": ann["points"]}).json()
    assert same["edited"] is False  # saved again without a change

    moved = client.patch(f"/api/annotations/{ann['id']}", json={"points": [[12, 10], [60, 60]]}).json()
    assert moved["edited"] is True


def test_manual_shapes_are_never_marked_edited(client, project):
    ann = add(client).json()
    moved = client.patch(f"/api/annotations/{ann['id']}", json={"points": [[12, 10], [60, 60]]}).json()
    assert moved["edited"] is False


def test_deleting_a_label_deletes_its_annotations(client, project):
    add(client, label_id=1)
    add(client, label_id=2)
    client.delete("/api/labels/1")
    remaining = client.get("/api/images/1/annotations").json()
    assert [ann["label_id"] for ann in remaining] == [2]


def test_changing_the_class_of_an_ai_shape_marks_it_edited(client, project):
    ann = add(client, source="detector", score=0.9).json()
    same = client.patch(f"/api/annotations/{ann['id']}", json={"label_id": 1}).json()
    assert same["edited"] is False  # same label as before
    fixed = client.patch(f"/api/annotations/{ann['id']}", json={"label_id": 2}).json()
    assert fixed["edited"] is True


def test_undo_can_return_a_shape_to_untouched(client, project):
    ann = add(client, source="detector", score=0.9).json()
    client.patch(f"/api/annotations/{ann['id']}", json={"points": [[12, 10], [60, 60]]})

    restored = client.patch(
        f"/api/annotations/{ann['id']}",
        json={"points": ann["points"], "label_id": ann["label_id"], "edited": False},
    ).json()
    assert (restored["points"], restored["edited"]) == (ann["points"], False)


def test_undoing_a_delete_takes_back_the_rejection(client, project):
    ann = add(client, source="detector", score=0.9).json()
    client.delete(f"/api/annotations/{ann['id']}")
    rejected = lambda: client.get("/api/stats").json()["projects"][0]["suggestions"]["detector"]["rejected"]
    assert rejected() == 1

    body = {k: ann[k] for k in ("label_id", "kind", "points", "source", "score", "edited")}
    add(client, **body, undo_reject=True)
    assert rejected() == 0
