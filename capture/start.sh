#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python || ! -x ../Release/Headless ]]; then
  echo "Prepara el entorno Python y Headless según capture/README.md." >&2
  exit 1
fi
exec .venv/bin/python server.py
