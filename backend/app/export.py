"""Write a project out as a zip of images plus annotations.

coco      annotations.json + images/
yolo      data.yaml + images/ + labels/, every annotation as a box
yolo-seg  same layout, every annotation as a polygon
"""

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .db import IMAGE_DIR
from .models import Image, Project

FORMATS = ("coco", "yolo", "yolo-seg")


def archive_names(images: list[Image]) -> dict[int, str]:
    """Name of each image inside the zip.

    Users expect their own file names back, but two uploads can share a name
    and the stored format can differ from the uploaded one (a .webp is kept as
    .jpg). So: original stem, stored extension, image id added on a clash.
    """
    names, used = {}, set()
    for image in images:
        stem = Path(image.filename.replace("\\", "/")).stem or "image"
        suffix = Path(image.stored_as).suffix
        name = f"{stem}{suffix}"
        if name.lower() in used:
            name = f"{stem}_{image.id}{suffix}"
        used.add(name.lower())
        names[image.id] = name
    return names


def _bbox(points) -> tuple[float, float, float, float]:
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _polygon_area(points) -> float:
    # shoelace formula
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def coco(project: Project, images: list[Image], names: dict[int, str]) -> dict:
    # COCO category ids start at 1
    category = {label.id: i for i, label in enumerate(project.labels, start=1)}
    out = {
        "info": {
            "description": project.name,
            "date_created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "licenses": [],
        "categories": [
            {"id": category[label.id], "name": label.name, "supercategory": ""}
            for label in project.labels
        ],
        "images": [],
        "annotations": [],
    }
    for image in images:
        out["images"].append(
            {"id": image.id, "file_name": names[image.id], "width": image.width, "height": image.height}
        )
        for ann in image.annotations:
            x1, y1, x2, y2 = _bbox(ann.points)
            w, h = x2 - x1, y2 - y1
            if ann.kind == "polygon":
                segmentation = [[v for point in ann.points for v in point]]
                area = _polygon_area(ann.points)
            else:
                segmentation, area = [], w * h
            out["annotations"].append(
                {
                    "id": ann.id,
                    "image_id": image.id,
                    "category_id": category[ann.label_id],
                    "bbox": [round(v, 2) for v in (x1, y1, w, h)],
                    "area": round(area, 2),
                    "segmentation": segmentation,
                    "iscrowd": 0,
                    # not part of COCO; readers ignore unknown keys
                    "attributes": {"source": ann.source, "edited": ann.edited},
                }
            )
    return out


def yolo_labels(project: Project, image: Image, as_polygons: bool) -> str:
    """Label file for one image: a line per object, coordinates as fractions of the image size."""
    index = {label.id: i for i, label in enumerate(project.labels)}
    lines = []
    for ann in image.annotations:
        x1, y1, x2, y2 = _bbox(ann.points)
        if as_polygons:
            points = ann.points if ann.kind == "polygon" else [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            values = [v for x, y in points for v in (x / image.width, y / image.height)]
        else:
            values = [
                (x1 + x2) / 2 / image.width,
                (y1 + y2) / 2 / image.height,
                (x2 - x1) / image.width,
                (y2 - y1) / image.height,
            ]
        lines.append(f"{index[ann.label_id]} " + " ".join(f"{v:.6f}" for v in values))
    return "\n".join(lines) + ("\n" if lines else "")


def yolo_yaml(project: Project) -> str:
    # json.dumps gives a quoted string that is also valid YAML, whatever the label contains
    names = "\n".join(f"  {i}: {json.dumps(label.name)}" for i, label in enumerate(project.labels))
    # No "path:" entry on purpose. Ultralytics then resolves images/ next to
    # this file; a relative path would be looked up in its global datasets dir.
    return f"train: images\nval: images\nnames:\n{names}\n"


def write_zip(dest: Path, project: Project, images: list[Image], fmt: str) -> None:
    names = archive_names(images)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for image in images:
            # jpg and png are already compressed, deflating them again only costs time
            zf.write(IMAGE_DIR / image.stored_as, f"images/{names[image.id]}", zipfile.ZIP_STORED)

        if fmt == "coco":
            zf.writestr("annotations.json", json.dumps(coco(project, images, names)))
            return

        zf.writestr("data.yaml", yolo_yaml(project))
        for image in images:
            stem = Path(names[image.id]).stem
            zf.writestr(f"labels/{stem}.txt", yolo_labels(project, image, fmt == "yolo-seg"))
