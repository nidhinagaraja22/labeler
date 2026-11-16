# Labeler

AI-assisted image annotation tool. FastAPI backend, React frontend, SQLite storage.

Status: backend API for projects, labels, images and annotations is written.
Model assistance, export, the frontend and the evaluation are not built yet.

## Run the backend

```bash
cd backend
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```

Interactive API docs are then at http://localhost:8000/docs.

Uploaded images and the database live in `backend/data/`. Set `LABELER_DATA`
to keep them somewhere else.

## Data model

- **Project** has labels (classes) and images.
- **Annotation** belongs to an image and a label. It is a `box`
  (`[[x1, y1], [x2, y2]]`) or a `polygon` (list of vertices), in pixel
  coordinates of the stored image.
- Each annotation records its `source` (`manual`, `detector`, `sam`) and whether
  a model-made one was later `edited`. The evaluation uses these two fields.
