"""Download the pretrained weights the app needs, unless they are already there.

Used by run.sh, the Docker build and the Colab notebook.
"""

import os
import urllib.request
from pathlib import Path

RELEASES = "https://github.com/ultralytics/assets/releases/download/"
FILES = {
    "yolo11n.pt": "v8.3.0",  # detector, 80 COCO classes
    "mobile_sam.pt": "v8.3.0",  # segmenter
    "yoloe-26s-seg.pt": "v8.4.0",  # open-vocabulary detector
    "mobileclip2_b.ts": "v8.4.0",  # text encoder for YOLOE's class names (242 MB)
}

dest = Path(os.environ.get("LABELER_WEIGHTS", Path(__file__).resolve().parent / "weights"))
dest.mkdir(parents=True, exist_ok=True)

for name, release in FILES.items():
    target = dest / name
    if target.exists():
        continue
    print(f"downloading {name}")
    partial = target.with_suffix(".part")
    urllib.request.urlretrieve(RELEASES + release + "/" + name, partial)
    partial.rename(target)
