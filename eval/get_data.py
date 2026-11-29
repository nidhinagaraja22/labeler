"""Download the evaluation data into eval/data/.

    python eval/get_data.py coco --images 300
    python eval/get_data.py wildlife

coco      a random sample of COCO val2017 images with their annotations.
          The detector and segmenter were not trained on val2017.
wildlife  the African Wildlife detection set (buffalo, elephant, rhino, zebra),
          used for fine-tuning. Its images carry no licence, so they are used
          for experiments only and are not redistributed with this project.
"""

import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

from common import DATA

COCO_ANNOTATIONS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMAGE = "http://images.cocodataset.org/val2017/{:012d}.jpg"
WILDLIFE = "https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip"


def download(url: str, dest):
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    tmp.rename(dest)  # a half-finished download never looks like a complete file


def coco(n_images: int, seed: int):
    out = DATA / "coco"
    (out / "images").mkdir(parents=True, exist_ok=True)

    full_path = out / "instances_val2017.json"
    if not full_path.exists():
        # The archive is 241 MB and mostly train annotations. Keep the one file needed.
        archive = out / "annotations.zip"
        download(COCO_ANNOTATIONS, archive)
        with zipfile.ZipFile(archive) as zf, open(full_path, "wb") as dst:
            shutil.copyfileobj(zf.open("annotations/instances_val2017.json"), dst)
        archive.unlink()

    full = json.loads(full_path.read_text())
    ids = sorted(image["id"] for image in full["images"])
    random.Random(seed).shuffle(ids)
    keep = set(ids[:n_images])

    def fetch(image_id: int):
        dest = out / "images" / f"{image_id:012d}.jpg"
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(COCO_IMAGE.format(image_id), tmp)
            tmp.rename(dest)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, keep))

    subset = {
        "images": [image for image in full["images"] if image["id"] in keep],
        "annotations": [ann for ann in full["annotations"] if ann["image_id"] in keep],
        "categories": full["categories"],
    }
    (out / "subset.json").write_text(json.dumps(subset))
    print(f"{len(subset['images'])} images, {len(subset['annotations'])} annotations in {out}")


def wildlife():
    out = DATA / "african-wildlife"
    if out.exists():
        print(f"{out} already exists")
        return
    DATA.mkdir(exist_ok=True)
    archive = DATA / "african-wildlife.zip"
    download(WILDLIFE, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out)
    archive.unlink()
    for split in ("train", "val", "test"):
        n = len(list((out / "images" / split).glob("*")))
        print(f"{split}: {n} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="dataset", required=True)
    p = sub.add_parser("coco")
    p.add_argument("--images", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    sub.add_parser("wildlife")
    args = parser.parse_args()

    if args.dataset == "coco":
        coco(args.images, args.seed)
    else:
        wildlife()
