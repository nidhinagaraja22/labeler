"""Score the AI assistance on every image domain in one run.

    python eval/domains.py                       # all domains
    python eval/domains.py brain-tumor signature  # some of them
    python eval/domains.py --images 20 --instances 10   # quick check

For each domain (see datasets.py):
  - the fixed-class detector (YOLO11n, 80 COCO classes)
  - the open-vocabulary detector (YOLOE), given only the dataset's class
    names, the way a user types label names into a new project
  - where the labels are polygons, the segmenter from clicks and from a box

Nothing here is trained; this is what a new project gets on day one. The
per-run files are written as usual, plus eval/results/domains.json with one
row per domain.
"""

import argparse

import detector
import sam_clicks
from common import WEIGHTS, save_json
from datasets import DATASETS, ground_truth


def detection_row(result: dict) -> dict:
    best = min(result["prelabel_sweep"], key=lambda p: p["actions_per_object"])
    return {
        "mAP50": result["mAP50"],
        "mAP50-95": result["mAP50-95"],
        "actions_per_object": result["prelabel"]["actions_per_object"],
        "best_conf": best["conf"],
        "actions_per_object_best_conf": best["actions_per_object"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", choices=list(DATASETS), help="default: all")
    parser.add_argument("--images", type=int, help="score detectors on the first N images only")
    parser.add_argument("--instances", type=int, default=300, help="objects for the segmenter")
    args = parser.parse_args()

    rows = []
    for key in args.datasets or DATASETS:
        spec = DATASETS[key]
        gt = ground_truth(key, args.images)
        row = {
            "dataset": key,
            "domain": spec.domain,
            "short": spec.short,
            "classes": [c["name"] for c in gt["categories"]] if key != "coco" else "80 COCO classes",
            "images": len(gt["images"]),
            "objects": sum(not a["iscrowd"] for a in gt["annotations"]),
        }
        for tag, weights in (("stock", "yolo11n.pt"), ("yoloe", "yoloe-26s-seg.pt")):
            row[tag] = detection_row(detector.run(key, WEIGHTS / weights, tag, args.images))
        if spec.masks:
            sam = sam_clicks.run(key, args.instances)
            row["sam"] = {
                "objects": sam["instances"],
                "polygon_iou_by_click": [c["polygon_iou_mean"] for c in sam["by_click"]],
                "box_polygon_iou": sam["box_prompt"]["polygon_iou_mean"],
            }
        rows.append(row)
        save_json("domains.json", rows)  # after every domain, so a cut-short run still counts

    print()
    print(f"{'dataset':<13}{'domain':<37}{'YOLO11n':>9}{'YOLOE':>8}{'actions':>9}{'SAM 1/3 clicks, box':>24}")
    for row in rows:
        sam = row.get("sam")
        clicks = f"{sam['polygon_iou_by_click'][0]:.2f}/{sam['polygon_iou_by_click'][-1]:.2f}, {sam['box_polygon_iou']:.2f}" if sam else "-"
        print(
            f"{row['dataset']:<13}{row['domain']:<37}{row['stock']['mAP50']:>9.2f}{row['yoloe']['mAP50']:>8.2f}"
            f"{row['yoloe']['actions_per_object']:>9.2f}{clicks:>24}"
        )
    print("mAP50 per detector; actions = simulated corrections per object with YOLOE pre-labels at conf 0.25")
