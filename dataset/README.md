# Mixed domains — an annotated dataset made with this app

27 images from six unrelated domains, annotated in this application and
exported from it. Every box and polygon here was drawn or corrected by hand in
the editor; none of the source datasets' own labels were imported.

| | |
|---|---|
| Images | 27 |
| Annotations | 107 |
| Classes | 15 |
| Format | COCO JSON, `annotations.json`, with the images in `images/` |
| Shapes | boxes and polygons; every annotation carries a `segmentation` |

Domains: microscopy (blood smear), pharmacy, retail products, traffic camera,
thermal camera and documents.

## Reading it

`file_name` in `annotations.json` is a bare file name, the COCO convention, so
point your image root at `images/`:

```python
from pycocotools.coco import COCO
coco = COCO("dataset/annotations.json")   # images are in dataset/images/
```

The same annotations export from the app as YOLO boxes or YOLO polygons;
choose the format on the project page.

## Licence and credit

The images come from the Roboflow 100 benchmark and are published under
CC BY 4.0. `dataset_sources.md` lists every image with its source dataset, its
identifier there and the required citation. Redistribution here is permitted
by that licence; keep `dataset_sources.md` with the images if you pass them on.

The annotations in this folder are released under the same licence as the rest
of this repository (AGPL-3.0).
