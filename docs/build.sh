#!/bin/bash
# Build the docs into docs/build/html the way CI does (.github/workflows/docs.yaml): a venv with
# only the docs extra, so it works without the submodules. The venv lives in docs/build/.venv-docs
# (gitignored) and is reused on the next run; override it with DOCS_VENV.
set -euo pipefail
cd "$(dirname "$0")"
VENV="${DOCS_VENV:-build/.venv-docs}"
if [ ! -x "$VENV/bin/python" ]; then
    uv venv -q --python 3.12 "$VENV"
fi
uv pip install -q --python "$VENV/bin/python" -e "..[docs]"
"$VENV/bin/sphinx-build" ./source ./build/html
