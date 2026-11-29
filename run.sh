#!/usr/bin/env bash
# Start Labeler without Docker: http://localhost:8000
#
# Sets up whatever is missing (Python environment, model weights, frontend
# build) and then runs the app as one process. On a Mac this uses the GPU,
# which a Docker container cannot.
set -euo pipefail
cd "$(dirname "$0")"

if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo "Python 3.10 or newer is needed, found: $(python3 --version 2>&1)" >&2
  exit 1
fi

if [ ! -d backend/.venv ]; then
  python3 -m venv backend/.venv
  backend/.venv/bin/pip install -r backend/requirements.txt
fi

backend/.venv/bin/python backend/get_weights.py

if [ ! -d frontend/node_modules ]; then
  (cd frontend && npm ci)
fi
(cd frontend && npm run build)

cd backend
exec .venv/bin/python -m uvicorn app.main:app --port "${PORT:-8000}"
