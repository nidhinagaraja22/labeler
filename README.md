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

## Evaluation

The scripts in `eval/` reproduce the model-quality numbers in the report. They
use the backend's Python environment plus two more packages:

```bash
backend/.venv/bin/pip install -r eval/requirements.txt
```

| Step | Command | Output in `eval/results/` |
|---|---|---|
| Data | `python eval/get_data.py coco --images 500`, then `python eval/get_data.py wildlife` | (downloads into `eval/data/`) |
| Detectors on COCO | `python eval/detector.py coco`, and the same with `--weights backend/weights/yoloe-26s-seg.pt --tag yoloe` | `detector_coco_stock.json`, `detector_coco_yoloe.json` |
| Open vocabulary on new classes | `python eval/detector.py wildlife --weights backend/weights/yoloe-26s-seg.pt --tag yoloe` | `detector_wildlife_yoloe.json` |
| Click-to-segment | `python eval/sam_clicks.py --instances 500` | `sam_clicks.json` |
| Fine-tuning curve | `python eval/finetune.py --sizes 25 50 100 200 400 --epochs 50` | `finetune.json`, `backend/weights/wildlife.pt` |
| Figures | `python eval/plot.py` | `*.png` |

Each scoring run saves its worst cases as pictures in `eval/results/failures/`.

Fine-tuning needs a GPU to finish in reasonable time. `eval/colab.ipynb` runs
everything above on Google Colab and downloads the results.

What is measured:

- **Detector.** COCO mAP computed with pycocotools, and a simulation of what a
  user would have to do with the pre-labels: accept, adjust, delete or draw.
- **Segmenter.** IoU against COCO masks after 1, 2 and 3 simulated clicks, and
  for a box drawn around the object, measured on the simplified polygon the
  app stores.
- **Generalising to new classes, two ways.** On a wildlife set with two
  classes COCO doesn't have (buffalo, rhino): the open-vocabulary detector
  given only the class names, with no training; and the fixed-class detector
  fine-tuned on 25 to 400 labelled images. Always the same held-out test split.

Result already in `eval/results/` (wildlife test split, 227 images, AP at IoU 0.5):

| Detector | buffalo | elephant | rhino | zebra | mAP50 | corrections per object (simulated) |
|---|---|---|---|---|---|---|
| YOLO11n, COCO classes | 0.00 | 0.78 | 0.00 | 0.98 | 0.44 | 0.72 |
| YOLOE, class names only | 0.42 | 0.60 | 0.11 | 0.96 | 0.52 | 0.70 |

The open-vocabulary detector finds classes the fixed one cannot, without any
training, but is weaker than a trained model on the classes that model knows,
and rhino stays poor. Both at confidence 0.25, which gave the fewest
corrections for both detectors among 0.10 to 0.40.

To use the fine-tuned detector in the app, keep `wildlife.pt` in
`backend/weights/` and choose it under "Detector" on the project page. The
project's labels must be named like the model's classes (buffalo, elephant,
rhino, zebra).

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
eval/               evaluation and fine-tuning scripts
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
  come back empty; there the segmenter and fine-tuning are the help.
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
  https://docs.ultralytics.com/datasets/detect/african-wildlife/ Used for
  fine-tuning experiments only. Its images are not included in this repository.

Libraries: FastAPI, SQLAlchemy, Pillow, OpenCV, PyTorch, Ultralytics,
pycocotools and Matplotlib on the Python side; React, Konva and react-konva,
Vite and TypeScript on the frontend.

All models are downloaded once and run locally; the app calls no hosted AI
service. Ultralytics' anonymous usage statistics are switched off in the app
and the evaluation scripts, so nothing is sent out while they run.

No existing annotation tool was forked or wrapped. Konva is a general canvas
drawing library; the annotation logic on top of it is this project's own.
