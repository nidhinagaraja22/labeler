"""Fine-tune the detector on growing amounts of one domain's data and score each model.

    python eval/finetune.py wildlife --sizes 25 50 100 200 400 --epochs 50
    python eval/finetune.py brain-tumor --sizes 25 100 400 800 --epochs 50

Answers: how many labelled images does it take before pre-labelling becomes
useful on a domain the stock model doesn't know?

Each size is a prefix of one shuffled list, so the 50-image set contains the
25-image set. Every model, including the untouched stock one (size 0), is
scored on the same held-out split, which is never trained on. A dataset with
no separate test split is scored on its official val split; a slice of its
training images then takes over choosing the best epoch, so the scored
images are not seen during training in any way.

Writes eval/results/finetune_<dataset>.json and copies the largest model to
backend/weights/<dataset>.pt, where the app lists it as a detector.
"""

import argparse
import random
import shutil

from ultralytics import YOLO

from common import DATA, RESULTS, RUNS, WEIGHTS, device, save_json
from datasets import DATASETS, class_names, ground_truth, images
from scoring import describe, evaluate

VAL_SHARE = 0.1  # of the training images, when the val split is the one scored


def write_config(key: str, n: int, order: list, val: str) -> str:
    """Dataset config that trains on the first n images of the shuffled list."""
    root = DATA / DATASETS[key].folder
    listing = root / f"train_{n}.txt"
    listing.write_text("\n".join(str(path) for path in order[:n]) + "\n")
    names = "\n".join(f"  {i}: {name}" for i, name in class_names(key).items())
    config = root / f"train_{n}.yaml"
    config.write_text(f"path: {root}\ntrain: {listing.name}\nval: {val}\nnames:\n{names}\n")
    return str(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=[key for key in DATASETS if key != "coco"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    key = args.dataset

    order = images(key, "train")
    random.Random(args.seed).shuffle(order)
    if DATASETS[key].test == "val":
        n_val = max(1, round(len(order) * VAL_SHARE))
        holdout, order = order[:n_val], order[n_val:]
        listing = DATA / DATASETS[key].folder / "val_holdout.txt"
        listing.write_text("\n".join(str(path) for path in holdout) + "\n")
        val = listing.name
    else:
        val = "images/val"
    sizes = sorted({min(n, len(order)) for n in args.sizes})

    gt = ground_truth(key)
    stock = evaluate(YOLO(WEIGHTS / "yolo11n.pt"), gt, RESULTS / "failures" / f"{key}_stock")
    print(f"stock: {describe(stock)}")
    runs = [{"train_images": 0, **stock}]
    meta = {"dataset": key, "epochs": args.epochs, "seed": args.seed, "validation": val}

    best = None
    for n in sizes:
        model = YOLO(WEIGHTS / "yolo11n.pt")
        model.train(
            data=write_config(key, n, order, val),
            epochs=args.epochs,
            imgsz=640,
            seed=args.seed,
            device=device(),
            project=str(RUNS),
            name=f"{key}_{n}",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        best = RUNS / f"{key}_{n}" / "weights" / "best.pt"
        result = evaluate(YOLO(best), gt, RESULTS / "failures" / f"{key}_{n}")
        print(f"{n} images: {describe(result)}")
        runs.append({"train_images": n, **result})
        # saved after every size, so a run cut short still leaves usable results
        save_json(f"finetune_{key}.json", {**meta, "runs": runs})

    if best is not None:
        shutil.copy(best, WEIGHTS / f"{key}.pt")
        print(f"copied the {runs[-1]['train_images']}-image model to backend/weights/{key}.pt")
