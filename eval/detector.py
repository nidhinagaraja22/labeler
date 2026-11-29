"""Score a detector on COCO val2017 or on the wildlife test split.

    python eval/detector.py coco
    python eval/detector.py wildlife
    python eval/detector.py wildlife --weights backend/weights/wildlife.pt --tag finetuned
    python eval/detector.py wildlife --weights backend/weights/yoloe-26s-seg.pt --tag yoloe

Writes eval/results/detector_<dataset>_<tag>.json and a folder of failure images.
"""

import argparse
import json
from pathlib import Path

from common import DATA, RESULTS, WEIGHTS, save_json
from scoring import describe, evaluate, yolo_ground_truth

from app.vision import load_detector  # noqa: E402  (common puts backend/ on the import path)

WILDLIFE_NAMES = {0: "buffalo", 1: "elephant", 2: "rhino", 3: "zebra"}


def coco_ground_truth() -> dict:
    root = DATA / "coco"
    gt = json.loads((root / "subset.json").read_text())
    for image in gt["images"]:
        image["file_name"] = str(root / "images" / image["file_name"])
    return gt


def wildlife_ground_truth(split: str = "test") -> dict:
    images = sorted((DATA / "african-wildlife" / "images" / split).glob("*"))
    return yolo_ground_truth(images, WILDLIFE_NAMES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["coco", "wildlife"])
    parser.add_argument("--weights", type=Path, default=WEIGHTS / "yolo11n.pt")
    parser.add_argument("--tag", default="stock", help="name used in the output files")
    args = parser.parse_args()

    gt = coco_ground_truth() if args.dataset == "coco" else wildlife_ground_truth()
    name = f"detector_{args.dataset}_{args.tag}"
    # An open-vocabulary detector is given the dataset's class names, nothing else;
    # a fixed-class one ignores them. Loaded through the app's own code.
    model = load_detector(str(args.weights), [c["name"] for c in gt["categories"]])
    result = evaluate(model, gt, failures_dir=RESULTS / "failures" / name)
    result["weights"] = args.weights.name
    print(describe(result))
    save_json(f"{name}.json", result)
