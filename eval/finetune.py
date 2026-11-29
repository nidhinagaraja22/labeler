"""Fine-tune the detector on growing amounts of wildlife data and score each model.

    python eval/finetune.py --sizes 25 50 100 200 --epochs 50

Answers: how many labelled images does it take before pre-labelling becomes
useful on a domain the stock model doesn't know?

Each size is a prefix of one shuffled list, so the 50-image set contains the
25-image set. Every model, including the untouched stock one (size 0), is
scored on the same held-out test split, which is never trained on.

Writes eval/results/finetune.json and copies the largest model to
backend/weights/wildlife.pt so the app can use it.
"""

import argparse
import random
import shutil

from ultralytics import YOLO

from common import DATA, RESULTS, RUNS, WEIGHTS, device, save_json
from detector import WILDLIFE_NAMES, wildlife_ground_truth
from scoring import describe, evaluate

ROOT = DATA / "african-wildlife"


def write_subset(n: int, order: list) -> str:
    """Dataset config that trains on the first n images of the shuffled list."""
    listing = ROOT / f"train_{n}.txt"
    listing.write_text("\n".join(str(path) for path in order[:n]) + "\n")
    names = "\n".join(f"  {i}: {name}" for i, name in WILDLIFE_NAMES.items())
    config = ROOT / f"train_{n}.yaml"
    config.write_text(f"path: {ROOT}\ntrain: {listing.name}\nval: images/val\nnames:\n{names}\n")
    return str(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    order = sorted((ROOT / "images" / "train").glob("*"))
    random.Random(args.seed).shuffle(order)
    gt = wildlife_ground_truth("test")

    stock = evaluate(YOLO(WEIGHTS / "yolo11n.pt"), gt, RESULTS / "failures" / "wildlife_stock")
    print(f"stock: {describe(stock)}")
    runs = [{"train_images": 0, **stock}]

    best = None
    for n in sorted(args.sizes):
        n = min(n, len(order))
        model = YOLO(WEIGHTS / "yolo11n.pt")
        model.train(
            data=write_subset(n, order),
            epochs=args.epochs,
            imgsz=640,
            seed=args.seed,
            device=device(),
            project=str(RUNS),
            name=f"wildlife_{n}",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        best = RUNS / f"wildlife_{n}" / "weights" / "best.pt"
        result = evaluate(YOLO(best), gt, RESULTS / "failures" / f"wildlife_{n}")
        print(f"{n} images: {describe(result)}")
        runs.append({"train_images": n, **result})
        # saved after every size, so a run cut short still leaves usable results
        save_json("finetune.json", {"epochs": args.epochs, "seed": args.seed, "runs": runs})

    if best is not None:
        shutil.copy(best, WEIGHTS / "wildlife.pt")
        print(f"copied the {runs[-1]['train_images']}-image model to backend/weights/wildlife.pt")
