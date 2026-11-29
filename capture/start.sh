#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python || ! -f web/dist/index.html || ! -x ../Release/Headless ]]; then
  echo "Prepara el entorno, el frontend y Headless según capture/README.md." >&2
  exit 1
fi
exec .venv/bin/python server.py
