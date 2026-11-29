"""Download the evaluation data into eval/data/.

    python eval/get_data.py coco --images 500
    python eval/get_data.py wildlife brain-tumor signature package-seg crack-seg
    python eval/get_data.py all

coco         a random sample of COCO val2017 images with their annotations.
             The detector and segmenter were not trained on val2017.
the others   small YOLO-format sets, one per image domain (see datasets.py),
             downloaded from the link in the library's dataset file.

Licences differ. brain-tumor and signature are AGPL-3.0 (Ultralytics). The
wildlife, package and crack sets state no licence, so they are used for
experiments only and none of these images are redistributed with this project.
"""

import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

from common import DATA
from datasets import DATASETS, library_config

COCO_ANNOTATIONS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMAGE = "http://images.cocodataset.org/val2017/{:012d}.jpg"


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


def yolo_set(key: str):
    out = DATA / DATASETS[key].folder
    if out.exists():
        print(f"{out} already exists")
        return
    url = library_config(key)["download"]
    DATA.mkdir(exist_ok=True)
    archive = DATA / f"{out.name}.zip"
    staging = DATA / f"{out.name}.unpacking"
    shutil.rmtree(staging, ignore_errors=True)
    download(url, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(staging)
    archive.unlink()

    # Some archives hold images/ and labels/ at the top, others inside one folder.
    entries = [p for p in staging.iterdir() if p.name != "__MACOSX"]
    if not (staging / "images").exists() and len(entries) == 1 and entries[0].is_dir():
        entries[0].rename(out)
        shutil.rmtree(staging)
    else:
        staging.rename(out)

    for split in ("train", "val", "test"):
        folder = out / "images" / split
        if folder.exists():
            print(f"{key} {split}: {len(list(folder.glob('*')))} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", choices=[*DATASETS, "all"])
    parser.add_argument("--images", type=int, default=300, help="COCO images to sample")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    keys = list(DATASETS) if "all" in args.datasets else args.datasets
    for key in keys:
        if key == "coco":
            coco(args.images, args.seed)
        else:
            yolo_set(key)
