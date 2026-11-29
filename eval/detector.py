"""Score a detector on one of the evaluation datasets (see datasets.py).

    python eval/detector.py coco
    python eval/detector.py brain-tumor --weights backend/weights/yoloe-26s-seg.pt --tag yoloe
    python eval/detector.py wildlife --weights backend/weights/wildlife.pt --tag finetuned

Writes eval/results/detector_<dataset>_<tag>.json and a folder of failure images.
"""

import argparse
from pathlib import Path

from common import RESULTS, WEIGHTS, save_json
from datasets import DATASETS, ground_truth
from scoring import describe, evaluate

from app.vision import load_detector  # noqa: E402  (common puts backend/ on the import path)


def run(key: str, weights: Path, tag: str, limit: int | None = None) -> dict:
    gt = ground_truth(key, limit)
    name = f"detector_{key}_{tag}"
    # An open-vocabulary detector is given the dataset's class names, nothing
    # else, the way a user types label names into a project. A fixed-class one
    # ignores them. Loaded through the app's own code.
    model = load_detector(str(weights), [c["name"] for c in gt["categories"]])
    result = evaluate(model, gt, failures_dir=RESULTS / "failures" / name)
    result.update(dataset=key, weights=weights.name)
    print(f"{key} / {tag}: {describe(result)}")
    save_json(f"{name}.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=list(DATASETS))
    parser.add_argument("--weights", type=Path, default=WEIGHTS / "yolo11n.pt")
    parser.add_argument("--tag", default="stock", help="name used in the output files")
    parser.add_argument("--images", type=int, help="score only the first N images (quick check)")
    args = parser.parse_args()
    run(args.dataset, args.weights, args.tag, args.images)
