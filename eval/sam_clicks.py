"""Measure click-to-segment quality by simulating a user's clicks.

    python eval/sam_clicks.py coco --instances 300 --clicks 3
    python eval/sam_clicks.py crack-seg

Works on any dataset with polygon labels (see datasets.py). The segmenter
knows nothing about classes, so this is also the test of how it copes with
image types it has not seen.

For each sampled object the script clicks the way a careful person
would, following the usual protocol for interactive segmentation:

  click 1    the point deepest inside the object
  click 2+   the point deepest inside the largest region that is still wrong:
             a positive click if the mask missed that part of the object,
             a negative click if the mask spilled outside it

After every click it records IoU against the ground-truth mask twice: for the
raw mask, and for the simplified polygon the app actually stores. The gap
between the two is what polygon simplification costs.

It also scores the other way of prompting the app offers, a box dragged
around the object, using the ground-truth box. A hand-drawn box is looser
than that, so read the box number as an upper bound.

The model is called through backend/app/vision.py, the code the app runs.

Writes eval/results/sam_clicks_<dataset>.json and a folder of the worst cases.
"""

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from common import RESULTS, save_json
from datasets import DATASETS, ground_truth

from app import vision  # noqa: E402  (common puts backend/ on the import path)

MIN_AREA = 32 * 32  # COCO's boundary between "small" and "medium" objects


def deepest_point(region: np.ndarray) -> tuple[float, float]:
    """The pixel of a boolean region that is furthest from its edge, as (x, y)."""
    # one pixel of padding, so that the image border also counts as an edge
    padded = np.pad(region.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    return float(x), float(y)


def largest_blob(region: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=8)
    if n <= 2:  # background plus at most one blob
        return region
    biggest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    return labels == biggest


def next_click(truth: np.ndarray, mask: np.ndarray | None):
    """Where a user would click next, as ((x, y), label), or None if nothing is wrong."""
    if mask is None:
        return deepest_point(truth), 1
    missed = truth & ~mask
    spilled = mask & ~truth
    if not missed.any() and not spilled.any():
        return None
    if missed.sum() >= spilled.sum():
        return deepest_point(largest_blob(missed)), 1
    return deepest_point(largest_blob(spilled)), 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def polygon_mask(polygon, shape) -> np.ndarray:
    canvas = np.zeros(shape, np.uint8)
    cv2.fillPoly(canvas, [np.round(polygon).astype(np.int32)], 1)
    return canvas.astype(bool)


def run_instance(image_path: Path, truth: np.ndarray, clicks: int) -> dict:
    points, labels = [], []
    mask = None
    record = {"mask_iou": [], "polygon_iou": [], "vertices": [], "ms": []}
    for _ in range(clicks):
        click = next_click(truth, mask)
        if click is not None:
            points.append(list(click[0]))
            labels.append(click[1])
            started = time.perf_counter()
            out = vision.segment(image_path, points, labels)
            record["ms"].append((time.perf_counter() - started) * 1000)
            mask = out[0].astype(bool) if out else np.zeros_like(truth)
        # with nothing left to fix, the previous result simply carries over
        polygon = vision.mask_to_polygon(mask.astype(np.uint8))
        record["mask_iou"].append(iou(truth, mask))
        record["polygon_iou"].append(iou(truth, polygon_mask(polygon, truth.shape)) if polygon else 0.0)
        record["vertices"].append(len(polygon) if polygon else 0)
    record["points"], record["labels"] = points, labels
    record["mask"] = mask

    ys, xs = np.nonzero(truth)
    out = vision.segment(image_path, [], [], box=[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    boxed = out[0].astype(bool) if out else np.zeros_like(truth)
    polygon = vision.mask_to_polygon(boxed.astype(np.uint8))
    record["box_polygon_iou"] = iou(truth, polygon_mask(polygon, truth.shape)) if polygon else 0.0
    return record


def save_case(path: Path, image_path: Path, truth: np.ndarray, record: dict):
    """Green outline: ground truth. Red outline: prediction. Dots: the simulated clicks."""
    img = cv2.imread(str(image_path))
    for region, color in ((truth, (94, 197, 34)), (record["mask"], (68, 68, 239))):
        contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, color, 2)
    for (x, y), label in zip(record["points"], record["labels"]):
        cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), -1)
        cv2.circle(img, (int(x), int(y)), 4, (94, 197, 34) if label else (68, 68, 239), -1)
    cv2.imwrite(str(path), img)


def summarise(records: list[dict], clicks: int) -> dict:
    def column(key, k):
        return np.array([r[key][k] for r in records])

    by_click = []
    for k in range(clicks):
        mask, polygon = column("mask_iou", k), column("polygon_iou", k)
        by_click.append(
            {
                "clicks": k + 1,
                "mask_iou_mean": round(float(mask.mean()), 4),
                "polygon_iou_mean": round(float(polygon.mean()), 4),
                "polygon_iou_median": round(float(np.median(polygon)), 4),
                "share_polygon_iou_over_0.75": round(float((polygon >= 0.75).mean()), 4),
                "share_polygon_iou_over_0.90": round(float((polygon >= 0.90).mean()), 4),
                "vertices_mean": round(float(column("vertices", k).mean()), 1),
            }
        )
    boxed = np.array([r["box_polygon_iou"] for r in records])
    box_prompt = {
        "polygon_iou_mean": round(float(boxed.mean()), 4),
        "share_polygon_iou_over_0.75": round(float((boxed >= 0.75).mean()), 4),
    }
    return {"instances": len(records), "by_click": by_click, "box_prompt": box_prompt}


def to_mask(ann: dict, height: int, width: int) -> np.ndarray:
    rles = mask_utils.frPyObjects(ann["segmentation"], height, width)
    return mask_utils.decode(mask_utils.merge(rles)).astype(bool)


def run(key: str, instances: int = 300, clicks: int = 3, seed: int = 0, worst: int = 12) -> dict:
    if not DATASETS[key].masks:
        raise SystemExit(f"{key} has box labels only, so there is no mask to score against")
    gt = ground_truth(key)
    images = {image["id"]: image for image in gt["images"]}
    names = {c["id"]: c["name"] for c in gt["categories"]}

    anns = [a for a in gt["annotations"] if not a["iscrowd"] and "segmentation" in a and a["area"] >= MIN_AREA]
    random.Random(seed).shuffle(anns)
    # grouped by image, so each image is encoded once and reused for all its objects
    anns = sorted(anns[:instances], key=lambda a: a["image_id"])

    records = []
    for i, ann in enumerate(anns, start=1):
        image = images[ann["image_id"]]
        image_path = Path(image["file_name"])
        truth = to_mask(ann, image["height"], image["width"])
        if not truth.any():
            continue
        record = run_instance(image_path, truth, clicks)
        record.update(
            image=image_path.name,
            category=names[ann["category_id"]],
            size="medium" if ann["area"] < 96 * 96 else "large",
            path=image_path,
            truth=truth,
        )
        records.append(record)
        if i % 25 == 0:
            print(f"{key}: {i}/{len(anns)}")

    result = summarise(records, clicks)
    for size in ("medium", "large"):
        subset = [r for r in records if r["size"] == size]
        if subset:
            result[size] = summarise(subset, clicks)
    # the first calls include model loading and the image encoder, so use the median
    result["median_ms_per_click"] = round(float(np.median([ms for r in records for ms in r["ms"]])), 1)
    result["device"] = vision.DEVICE
    result["dataset"] = key

    out_dir = RESULTS / "failures" / f"sam_clicks_{key}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    worst_cases = sorted(records, key=lambda r: r["polygon_iou"][-1])[:worst]
    for rank, r in enumerate(worst_cases, start=1):
        name = f"{rank:02d}_iou{r['polygon_iou'][-1]:.2f}_{r['category'].replace(' ', '-')}_{r['path'].stem}.jpg"
        save_case(out_dir / name, r["path"], r["truth"], r)
    result["worst"] = [
        {"image": r["image"], "category": r["category"], "polygon_iou": [round(v, 3) for v in r["polygon_iou"]]}
        for r in worst_cases
    ]

    for row in result["by_click"]:
        print(
            f"{key}: {row['clicks']} click(s): mask IoU {row['mask_iou_mean']:.3f}, "
            f"polygon IoU {row['polygon_iou_mean']:.3f}, {row['vertices_mean']} vertices"
        )
    print(f"{key}: box prompt: polygon IoU {result['box_prompt']['polygon_iou_mean']:.3f}")
    print(json.dumps({k: result[k] for k in ("instances", "median_ms_per_click", "device")}))
    save_json(f"sam_clicks_{key}.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=[key for key, d in DATASETS.items() if d.masks])
    parser.add_argument("--instances", type=int, default=300)
    parser.add_argument("--clicks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worst", type=int, default=12, help="how many failure images to save")
    args = parser.parse_args()
    run(args.dataset, args.instances, args.clicks, args.seed, args.worst)
