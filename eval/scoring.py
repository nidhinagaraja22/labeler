"""Score a detector against ground truth.

Every detector, on every dataset, goes through the same code here, so their
numbers can be compared directly. mAP comes from pycocotools, the reference
implementation of the COCO metric.
"""

import contextlib
import io
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from common import box_iou, device


def _polygon_area(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    return abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))) / 2


def yolo_ground_truth(image_paths: list[Path], names: dict[int, str]) -> dict:
    """Build a COCO-style ground truth from a YOLO dataset (images/ next to labels/).

    A label line is either a box (class cx cy w h) or a polygon (class x1 y1
    x2 y2 ...), all relative to the image size. A polygon is kept as a COCO
    segmentation as well, so the segmenter can be scored against it.
    """
    images, annotations = [], []
    for image_id, path in enumerate(image_paths, start=1):
        with Image.open(path) as img:
            w, h = img.size
        images.append({"id": image_id, "file_name": str(path), "width": w, "height": h})

        label_file = Path(str(path).replace("/images/", "/labels/")).with_suffix(".txt")
        if not label_file.exists():
            continue
        for line in label_file.read_text().splitlines():
            values = line.split()
            if len(values) < 5:
                continue
            cls, coords = int(values[0]), [float(v) for v in values[1:]]
            ann = {"id": len(annotations) + 1, "image_id": image_id, "category_id": cls + 1, "iscrowd": 0}
            if len(coords) == 4:
                cx, cy, bw, bh = coords
                bw, bh = bw * w, bh * h
                ann["bbox"] = [cx * w - bw / 2, cy * h - bh / 2, bw, bh]
                ann["area"] = bw * bh
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                xs, ys = [x * w for x in coords[0::2]], [y * h for y in coords[1::2]]
                ann["bbox"] = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
                ann["area"] = _polygon_area(xs, ys)
                ann["segmentation"] = [[c for point in zip(xs, ys) for c in point]]
            else:
                continue  # malformed line
            annotations.append(ann)
    categories = [{"id": i + 1, "name": name} for i, name in names.items()]
    return {"images": images, "annotations": annotations, "categories": categories}


def predict(model, gt: dict, conf: float = 0.001, batch: int = 16) -> list[dict]:
    """Run the model on every ground-truth image and return COCO-style detections.

    Model classes are matched to ground-truth categories by name. A class the
    ground truth doesn't have is dropped: a COCO-trained model sees "person"
    in a wildlife photo, and that is neither right nor wrong for this dataset.

    conf is very low on purpose. mAP needs the whole precision-recall curve,
    not only the confident detections.
    """
    category = {c["name"]: c["id"] for c in gt["categories"]}
    images = gt["images"]
    detections = []
    for start in range(0, len(images), batch):
        chunk = images[start : start + batch]
        results = model.predict(
            [image["file_name"] for image in chunk], conf=conf, device=device(), verbose=False
        )
        for image, result in zip(chunk, results):
            for xyxy, score, cls in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
            ):
                category_id = category.get(result.names[int(cls)])
                if category_id is None:
                    continue
                x1, y1, x2, y2 = xyxy
                detections.append(
                    {
                        "image_id": image["id"],
                        "category_id": category_id,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": score,
                    }
                )
    return detections


def mean_ap(gt: dict, detections: list[dict]) -> dict:
    names = {c["id"]: c["name"] for c in gt["categories"]}
    present = sorted({ann["category_id"] for ann in gt["annotations"]})
    empty = {"mAP50-95": 0.0, "mAP50": 0.0, "per_class_AP50": {names[c]: 0.0 for c in present}}
    if not detections:
        return empty

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints a lot
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        evaluation = COCOeval(coco, coco.loadRes(detections), "bbox")
        evaluation.params.catIds = present
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()

    # precision has shape [IoU thresholds, recall steps, classes, areas, max detections]
    # IoU index 0 is 0.50, area index 0 is "all", max-detections index 2 is 100
    precision = evaluation.eval["precision"][0, :, :, 0, 2]
    per_class = {}
    for k, category_id in enumerate(present):
        values = precision[:, k]
        values = values[values > -1]
        per_class[names[category_id]] = round(float(values.mean()), 4) if values.size else 0.0

    return {
        "mAP50-95": round(float(evaluation.stats[0]), 4),
        "mAP50": round(float(evaluation.stats[1]), 4),
        "per_class_AP50": per_class,
    }


def _xyxy(bbox):
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def match_image(gt_anns: list[dict], dets: list[dict], conf: float):
    """Pair confident detections with ground-truth boxes of the same class.

    Greedy, highest score first, IoU of at least 0.5 to count as the same
    object. Returns (pairs, unmatched ground truth, unmatched detections),
    where pairs are (ground truth, detection, IoU).
    """
    dets = sorted((d for d in dets if d["score"] >= conf), key=lambda d: -d["score"])
    free = list(gt_anns)
    pairs, extra = [], []
    for det in dets:
        best, best_iou = None, 0.5
        for ann in free:
            if ann["category_id"] != det["category_id"]:
                continue
            iou = box_iou(_xyxy(ann["bbox"]), _xyxy(det["bbox"]))
            if iou >= best_iou:
                best, best_iou = ann, iou
        if best is None:
            extra.append(det)
        else:
            free.remove(best)
            pairs.append((best, det, best_iou))
    return pairs, free, extra


def _by_image(items: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for item in items:
        grouped.setdefault(item["image_id"], []).append(item)
    return grouped


def prelabel_outcomes(gt: dict, detections: list[dict], conf: float = 0.25, tight: float = 0.75) -> dict:
    """Estimate what a user would have to do with the model's pre-labels.

    This is a simulation from ground truth, not a measurement of people:
      accept  suggestion matches an object closely (IoU >= tight): nothing to do
      adjust  right object, loose box: one correction
      delete  suggestion matches nothing: one deletion
      draw    object the model missed: drawn by hand
    Labelling everything by hand costs one action per object, so
    actions_per_object below 1 means the pre-labels save work.
    """
    # COCO "crowd" regions cover groups of objects; nobody would draw one box for them
    objects = [ann for ann in gt["annotations"] if not ann.get("iscrowd")]
    gt_by_image, det_by_image = _by_image(objects), _by_image(detections)
    counts = Counter()
    for image in gt["images"]:
        pairs, missed, extra = match_image(
            gt_by_image.get(image["id"], []), det_by_image.get(image["id"], []), conf
        )
        counts["accept"] += sum(iou >= tight for _, _, iou in pairs)
        counts["adjust"] += sum(iou < tight for _, _, iou in pairs)
        counts["draw"] += len(missed)
        counts["delete"] += len(extra)

    actions = counts["adjust"] + counts["delete"] + counts["draw"]
    return {
        "conf": conf,
        "objects": len(objects),
        **{key: counts[key] for key in ("accept", "adjust", "delete", "draw")},
        "actions_per_object": round(actions / len(objects), 3) if objects else None,
    }


def save_failures(gt: dict, detections: list[dict], out_dir: Path, conf: float = 0.25, count: int = 12):
    """Save the images with the most misses and false alarms, drawn for inspection.

    Green: ground truth the model found. Yellow: ground truth it missed.
    Red: detection that matches no object.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    names = {c["id"]: c["name"] for c in gt["categories"]}
    gt_by_image, det_by_image = _by_image(gt["annotations"]), _by_image(detections)
    cases = []
    for image in gt["images"]:
        pairs, missed, extra = match_image(
            gt_by_image.get(image["id"], []), det_by_image.get(image["id"], []), conf
        )
        if missed or extra:
            cases.append((len(missed) + len(extra), image, pairs, missed, extra))
    cases.sort(key=lambda case: -case[0])

    for rank, (errors, image, pairs, missed, extra) in enumerate(cases[:count], start=1):
        img = Image.open(image["file_name"]).convert("RGB")
        draw = ImageDraw.Draw(img)
        width = max(2, round(max(img.size) / 300))
        font = ImageFont.load_default(size=max(12, round(max(img.size) / 45)))

        def box(item, color, text):
            x1, y1, x2, y2 = _xyxy(item["bbox"])
            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            draw.text((x1 + width + 2, y1 + width), text, fill=color, font=font, stroke_width=2, stroke_fill="black")

        for ann, _, _ in pairs:
            box(ann, "#22c55e", names[ann["category_id"]])
        for ann in missed:
            box(ann, "#facc15", "missed " + names[ann["category_id"]])
        for det in extra:
            box(det, "#ef4444", f"{names[det['category_id']]} {det['score']:.2f}")
        img.save(out_dir / f"{rank:02d}_{errors}_errors_{Path(image['file_name']).stem}.jpg", quality=88)

    print(f"saved {min(count, len(cases))} failure images to {out_dir}")


SWEEP = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def evaluate(model, gt: dict, failures_dir: Path | None = None, prelabel_conf: float = 0.25) -> dict:
    """prelabel_conf is the app's default threshold.

    The app lets the user move the threshold, so the pre-label outcome is also
    recorded across a range. Picking the best one afterwards uses the test
    labels, so it is an optimistic number and is reported as such.
    """
    detections = predict(model, gt)
    result = mean_ap(gt, detections)
    result["prelabel"] = prelabel_outcomes(gt, detections, conf=prelabel_conf)
    result["prelabel_sweep"] = [prelabel_outcomes(gt, detections, conf=conf) for conf in SWEEP]
    result["images"] = len(gt["images"])
    if failures_dir is not None:
        save_failures(gt, detections, failures_dir, conf=prelabel_conf)
    return result


def describe(result: dict) -> str:
    pre = result["prelabel"]
    return (
        f"mAP50 {result['mAP50']:.3f}  mAP50-95 {result['mAP50-95']:.3f}  "
        f"pre-labels: {pre['accept']} accept, {pre['adjust']} adjust, {pre['delete']} delete, "
        f"{pre['draw']} draw  ({pre['actions_per_object']} actions/object)"
    )
