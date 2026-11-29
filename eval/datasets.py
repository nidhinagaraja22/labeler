"""The evaluation datasets, one per image domain.

The app is meant for any kind of image, so the assistance is scored on
several unrelated domains, not on one dataset it might have been tuned for.
Apart from COCO, each is a small YOLO-format set hosted by Ultralytics. Its
class names and download link are read from the dataset file that ships with
the library rather than copied in here.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import ultralytics
import yaml

from common import DATA
from scoring import yolo_ground_truth


@dataclass(frozen=True)
class Dataset:
    key: str  # name on the command line and in result files
    domain: str
    short: str  # axis label in the figures
    folder: str  # under eval/data/; also the dataset's name in Ultralytics
    test: str  # the split that is scored and never trained on
    masks: bool  # labels are polygons, so the segmenter can be scored as well


DATASETS = {
    d.key: d
    for d in (
        Dataset("coco", "street scenes and everyday objects", "Street, everyday\n(COCO)", "coco", "val2017", True),
        Dataset("wildlife", "animals", "Animals", "african-wildlife", "test", False),
        Dataset("brain-tumor", "medical scans (MRI)", "Medical MRI", "brain-tumor", "val", False),
        Dataset("signature", "documents", "Documents", "signature", "val", False),
        Dataset("package-seg", "products and packaging", "Packages", "package-seg", "test", True),
        Dataset("crack-seg", "infrastructure inspection", "Cracks", "crack-seg", "test", True),
    )
}


def library_config(key: str) -> dict:
    path = Path(ultralytics.__file__).parent / "cfg" / "datasets" / f"{DATASETS[key].folder}.yaml"
    return yaml.safe_load(path.read_text())


def class_names(key: str) -> dict[int, str]:
    names = library_config(key)["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {int(i): name for i, name in names.items()}


def images(key: str, split: str) -> list[Path]:
    return sorted((DATA / DATASETS[key].folder / "images" / split).glob("*"))


def ground_truth(key: str, limit: int | None = None) -> dict:
    """COCO-style ground truth for the dataset's test split.

    limit keeps only the first images, for a quick check of the pipeline.
    """
    if key == "coco":
        root = DATA / "coco"
        gt = json.loads((root / "subset.json").read_text())
        for image in gt["images"]:
            image["file_name"] = str(root / "images" / image["file_name"])
    else:
        gt = yolo_ground_truth(images(key, DATASETS[key].test), class_names(key))

    if limit is not None:
        gt["images"] = sorted(gt["images"], key=lambda image: image["id"])[:limit]
        kept = {image["id"] for image in gt["images"]}
        gt["annotations"] = [ann for ann in gt["annotations"] if ann["image_id"] in kept]
    return gt
