# Labeler

A general-purpose web app for labelling any kind of image with boxes and
polygons. Each project defines its own labels; nothing about the classes or
the image domain is built in. Two kinds of model do part of the work:

- **Pre-labelling.** An open-vocabulary detector (YOLOE) looks for the
  project's own label names in the image and proposes boxes, including for
  classes it was never trained on. You keep, correct or delete them. A
  fixed-class detector (YOLO11n, 80 COCO classes) can be chosen instead.
- **Click-to-segment.** Click an object, or drag a box around it, and a
  segmenter (MobileSAM) returns its outline as an editable polygon. It knows
  nothing about classes, so it works on any object in any kind of image.

Annotations export as COCO or YOLO together with the images. The app also logs
how long labelling takes, so manual and assisted work can be compared.

[dataset/](dataset/) holds a dataset made with the app and exported from it:
27 images from six domains, 107 annotations, 15 classes, in COCO format.

## Run it

With Docker:

```bash
docker compose up
```

Without Docker (needs Python 3.10+ and Node 20+):

```bash
./run.sh
```

Either way the app is then at http://localhost:8000.

The first start takes a few minutes: it installs PyTorch and downloads the
model files (about 320 MB, most of it the text encoder YOLOE uses to read
label names). In Docker the models run on the CPU.
`run.sh` uses the GPU on Apple Silicon or CUDA machines, which makes
pre-labelling and segmentation noticeably faster.

## Using it

1. Create a project and give it labels (classes).
2. Upload images with the button or by dropping them on the page.
3. Open an image.
   - Tools: Select `V`, Box `B`, Polygon `P`, AI segment `S`.
   - Number keys pick the label. `N` marks the image done and moves on.
   - Scroll zooms, Space+drag pans.
4. **Detect objects** pre-labels the image. With the default open-vocabulary
   detector it looks for exactly the project's labels, so name them plainly
   (`car`, `scratch`, `cell`). Unusual names score low: if nothing appears,
   lower the confidence slider. With the COCO detector, detections of classes
   the project has no label for are listed, with a button to add those labels.
5. With **AI segment**, click an object or drag a rough box around it. Click
   again to add to the mask, right-click to cut away, Backspace takes back a
   click, Enter keeps it, Esc cancels. A box works better than a single click
   on large objects.
6. Correct anything: drag shapes, drag their handles, double-click a polygon
   point to remove it, Delete removes a shape. Ctrl+Z (Cmd+Z on a Mac) undoes
   the last change to a shape.
7. Export from the project page as COCO JSON, YOLO boxes or YOLO polygons.
   By default only images marked done are exported, so unchecked AI
   suggestions on unfinished images don't end up in the dataset.

"Pre-label all with AI" on the project page runs the detector over every
image that isn't done yet.

## Measuring effort

For each visit to an image the editor logs active time (pauses over 15 s are
left out), mouse clicks and key presses. The **Effort stats** page compares
manual and assisted labelling over the images marked done.

To run a comparison:

1. Create one project with "AI assistance" unticked and one with it ticked.
2. Upload the same images to both and label them, marking each image done.
3. Open "Effort stats". The same numbers are served as JSON at `/api/stats`.

A manual-only project hides the AI tools, and the server refuses AI requests
for it. For AI suggestions the page reports how many were kept as suggested,
corrected (moved, reshaped or given another class), or deleted.

### Result

One annotator labelled the same six images twice, once in each mode,
alternating which mode went first and visiting each image only once
(`eval/results/effort.json`, figure `effort.png`). The images were drawn from
six domains: documents and traffic with boxes, pills, thermal and bottles with
polygons.

| | Manual | Assisted | Saved |
|---|---|---|---|
| Seconds per image | 62.7 | 48.9 | 22.0% |
| Seconds per object | 17.1 | 14.0 | 18.3% |
| Clicks and keys per object | 10.6 | 5.9 | 44.5% |

The average hides the interesting part. Assistance won where objects were many
or their outlines complex (six bottle polygons: 202 s and 149 actions by hand
against 100 s and 40 assisted) and lost where the pre-labels were wrong (a
document page: 27 s by hand against 40 s, because the suggested boxes had to
be deleted first).

The suggestion counters say the same thing from the other side: of the
detector's boxes, 33 were kept, 12 corrected and **92 deleted**, while of the
segmenter's polygons 43 were corrected and 4 deleted. Click-to-segment
earns its place; detector pre-labels are worth it only where the model knows
the classes.

Caveats: one annotator, six image pairs, and the object counts differ slightly
between the two runs (22 against 21), so the per-object figures are indicative
rather than statistically significant.

## Evaluation

The scripts in `eval/` reproduce the model-quality numbers in the report. They
use the backend's Python environment plus two more packages:

```bash
backend/.venv/bin/pip install -r eval/requirements.txt
```

The app is meant for any kind of image, so the models are scored on six
unrelated domains rather than one dataset (`eval/datasets.py`):

| Domain | Dataset | Classes | Labels |
|---|---|---|---|
| Street scenes, everyday objects | COCO val2017, 500 random images | 80 | polygons |
| Animals | African Wildlife | buffalo, elephant, rhino, zebra | boxes |
| Medical scans | Brain tumour MRI | tumor | boxes |
| Documents | Signature | signature | boxes |
| Products, packaging | Package segmentation | package | polygons |
| Infrastructure inspection | Crack segmentation | crack | polygons |

| Step | Command | Output in `eval/results/` |
|---|---|---|
| Data | `python eval/get_data.py coco --images 500`, then `python eval/get_data.py wildlife brain-tumor signature package-seg crack-seg` | (downloads into `eval/data/`) |
| Every domain, no training | `python eval/domains.py` | `domains.json`, plus `detector_<dataset>_<stock/yoloe>.json` and `sam_clicks_<dataset>.json` |
| Figures | `python eval/plot.py` | `*.png` |

`detector.py` and `sam_clicks.py` also run on their own for a single
dataset. Add `--images 20` (and `--instances 10`) to `domains.py` for a quick
check of the whole pipeline.

Each scoring run saves its worst cases as pictures in `eval/results/failures/`.
They show dataset images, so they stay out of the repository.

Nothing is trained: every model is scored exactly as downloaded, which is
what a new project in the app gets. The whole evaluation runs on a laptop;
`eval/colab.ipynb` runs it on a Google Colab GPU instead and downloads the
results.

What is measured:

- **Detector.** COCO mAP computed with pycocotools, and a simulation of what a
  user would have to do with the pre-labels: accept, adjust, delete or draw.
  The simulation is repeated over confidence thresholds from 0.05 to 0.5,
  because the user can move the threshold. The best of those is chosen with
  the test labels, so it is reported as an optimistic number next to the
  default 0.25.
- **New classes and new image types, with no training.** Per domain, the
  fixed-class detector (which can only help where the classes happen to be
  COCO's) against the open-vocabulary detector given nothing but the class
  names, as a user would type them into a project.
- **Segmenter.** IoU against the ground-truth outline after 1, 2 and 3
  simulated clicks, and for a box drawn around the object, measured on the
  simplified polygon the app stores. On every domain with polygon labels; the
  segmenter ignores class names entirely.

### Results

Measured on an M1 MacBook (`eval/results/domains.json`, figures
`domains_*.png`). Detection is mAP at IoU 0.5 over the whole scored split.
"Corrections" are simulated actions per object with YOLOE's pre-labels at
the default threshold 0.25, where labelling by hand costs 1.00. The segmenter
columns are the mean IoU of the stored polygon.

| Domain | Images / objects | YOLO11n | YOLOE, names only | Corrections | Segmenter: 1 click | 3 clicks | box |
|---|---|---|---|---|---|---|---|
| Street, everyday (COCO) | 500 / 3787 | 0.57 | 0.56 | 0.97 | 0.56 | 0.75 | 0.78 |
| Animals | 227 / 375 | 0.44 | 0.52 | 0.70 | – | – | – |
| Medical MRI | 121 / 123 | 0.00 | 0.28 | 1.01 | – | – | – |
| Documents | 35 / 35 | 0.00 | 0.38 | 0.89 | – | – | – |
| Packages | 89 / 325 | 0.00 | 0.17 | 1.00 | 0.82 | 0.92 | 0.92 |
| Cracks | 112 / 148 | 0.00 | 0.05 | 1.00 | 0.15 | 0.34 | 0.33 |

The segmenter was scored on 500 sampled objects for COCO, and on every
object of at least 32×32 pixels for packages (319) and cracks (104).

What this shows:

- **The fixed-class detector only helps inside COCO's 80 classes.** It scores
  zero on every other domain except animals, where two of the four classes
  (elephant, zebra) happen to be COCO classes.
- **The open-vocabulary detector finds new classes from their names alone,
  but it is not confident about them.** It ranks tumours, signatures and
  packages above chance (mAP50 0.17 to 0.38), yet almost all of its scores
  stay below 0.25. On those domains the default threshold leaves the image
  nearly empty, so pre-labelling saves little or nothing (0.89 to 1.01
  corrections per object). Only documents come out clearly below 1. On
  cracks it is close to useless (0.05).
- **On familiar classes a higher threshold is better.** On COCO and animals
  the corrections fall from 0.97 and 0.70 at 0.25 to 0.78 and 0.65 at 0.5,
  because fewer wrong boxes have to be deleted. The simulation counts a
  deletion as costly as drawing a box, which is pessimistic, so the real
  gap is probably smaller. The default stays 0.25 because on new classes
  anything higher shows nothing at all.
- **The segmenter carries over to new image types.** It needs no class
  names: packages reach 0.82 from a single click and 0.92 from a box, better
  than on COCO. Thin, branching cracks are its failure case (0.34 after three
  clicks). Its mask covers either too little of a crack or too much around
  it, and the app keeps only the largest piece of a mask.

So the assistance that reliably transfers to any domain is click-to-segment.
Detection pre-labels help on everyday classes, and on new classes they are a
starting point that needs a lower threshold and checking.

Any other YOLO weights file placed in `backend/weights/` also appears under
"Detector" on the project page; the project's labels must then be named like
that model's classes.

## Development

Run the backend and the frontend separately to get reloading on both:

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python get_weights.py
python -m uvicorn app.main:app --reload --port 8000
```

```bash
cd frontend
npm install
npm run dev
```

The dev server at http://localhost:5173 forwards `/api` to the backend.
Interactive API docs are at http://localhost:8000/docs.

Tests:

```bash
cd backend && pytest
```

The tests run the API against a temporary database. The two models are
replaced by fakes with fixed output, so the suite needs no weights and takes a
few seconds. `.github/workflows/test.yml` runs it, together with the frontend
type-check and build, on every push.

## How it is put together

```
backend/app/
  main.py           app setup, serves the built frontend
  db.py             SQLite connection and schema creation
  models.py         tables: projects, labels, images, annotations, work sessions
  schemas.py        request and response validation
  vision.py         the models, label names to detector, mask to polygon
  export.py         COCO and YOLO writers
  stats.py          effort numbers
  routes/           one file per group of endpoints
frontend/src/
  api.ts            typed client for the backend
  pages/            project list, project page, editor, effort stats
  components/Canvas.tsx   drawing and editing on a Konva canvas
  useWorkTimer.ts   effort logging
eval/               evaluation scripts
```

Settings are environment variables: `LABELER_DATA` (uploads and database,
default `backend/data`), `LABELER_WEIGHTS` (model weights, default
`backend/weights`), `LABELER_DEVICE` (`cuda`, `mps` or `cpu`, detected
automatically) and `LABELER_STATIC` (built frontend).

An annotation is a `box` (`[[x1, y1], [x2, y2]]`) or a `polygon` (list of
vertices) in pixel coordinates of the stored image. Each one records its
`source` (`manual`, `detector` or `sam`) and whether a model-made one was later
`edited`.

## Limitations

- One user, no accounts. Meant to run on the annotator's own machine; both
  ways of starting it listen on this machine only.
- Reads JPEG, PNG, WebP, BMP, TIFF and GIF (first frame). iPhone HEIC photos
  have to be converted first.
- Open-vocabulary pre-labelling only works for things with a recognisable
  everyday name. On a street photo it found `jacket` but not `pedestrian`,
  `tree` or `window`. Specialist classes (medical, industrial) will mostly
  come back empty or below the default threshold; there the segmenter is
  the help, since it needs no class names. Nothing in the app learns from
  the user's corrections.
- New classes score low, so the useful confidence threshold depends on the
  labels. It starts at 0.25 and has to be lowered by hand.
- A single click often selects only a part of an object. A second click or a
  box around the object fixes that.
- A mask becomes one polygon: holes and detached pieces are dropped.
- Undo covers changes to single shapes. Running detection clears the undo
  history, and there is no redo.
- Effort is timed in the browser. That is fine for a study and not
  tamper-proof.

## Credits

Models and data:

- YOLO11n. Jocher, G. and Qiu, J. (2024). *Ultralytics YOLO11*.
  https://github.com/ultralytics/ultralytics (AGPL-3.0). Pretrained on COCO.
- YOLOE. Wang, A. et al. (2025). *YOLOE: Real-Time Seeing Anything*.
  arXiv:2503.07465. Used as the YOLOE-26 checkpoint from Ultralytics.
- MobileCLIP2 text encoder (for YOLOE's label names). Apple ML Research,
  distributed by Ultralytics.
- MobileSAM. Zhang, C. et al. (2023). *Faster Segment Anything: Towards
  Lightweight SAM for Mobile Applications*. arXiv:2306.14289.
- Segment Anything. Kirillov, A. et al. (2023). *Segment Anything*. ICCV 2023.
- COCO. Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context*.
  ECCV 2014. Used for evaluation only.
- African Wildlife dataset. Ferreira, B. (Kaggle), adapted by Ultralytics.
  https://docs.ultralytics.com/datasets/detect/african-wildlife/ No licence
  stated.
- Brain Tumor Detection dataset (2023) and Signature Detection dataset (2024).
  Ultralytics, AGPL-3.0.
  https://docs.ultralytics.com/datasets/detect/brain-tumor/ and
  https://docs.ultralytics.com/datasets/detect/signature/
- factory_package dataset (2024), Roboflow Universe,
  https://universe.roboflow.com/factorypackage/factory_package, and crack
  dataset (2022), Roboflow Universe,
  https://universe.roboflow.com/university-bswxt/crack-bphdr. Both as
  packaged by Ultralytics (package-seg, crack-seg). No licence stated.

The six evaluation datasets above are used for measurement only and none of
their images are included here. The mixed-domain images in
[dataset/](dataset/) are a separate set, taken from the Roboflow 100
benchmark under CC BY 4.0, which permits redistribution with credit; see
[docs/dataset_sources.md](docs/dataset_sources.md).

Libraries: FastAPI, SQLAlchemy, Pillow, OpenCV, PyTorch, Ultralytics,
pycocotools and Matplotlib on the Python side; React, Konva and react-konva,
Vite and TypeScript on the frontend.

All models are downloaded once and run locally; the app calls no hosted AI
service. Ultralytics' anonymous usage statistics are switched off in the app
and the evaluation scripts, so nothing is sent out while they run.

No existing annotation tool was forked or wrapped. Konva is a general canvas
drawing library; the annotation logic on top of it is this project's own.

## Licence

Released under the GNU Affero General Public License v3.0; the full text is in
[LICENSE](LICENSE). The project depends on Ultralytics and ships its
pretrained YOLO11n, YOLOE and MobileSAM checkpoints, all AGPL-3.0, so the same
licence applies here.

The evaluation datasets keep their own licences, listed with each dataset
above, and their images are not redistributed here. The images in
[dataset/](dataset/) are CC BY 4.0 and are redistributed under that licence
with the credits required by it in
[docs/dataset_sources.md](docs/dataset_sources.md); the annotations in that
folder are this project's own work, under the AGPL-3.0 like the rest.
