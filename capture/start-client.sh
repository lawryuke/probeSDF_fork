#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/web"
if [[ ! -x node_modules/.bin/vite || ! -f dist/index.html ]]; then
  echo "Ejecuta npm ci y npm run build en capture/web." >&2
  exit 1
fi
exec node_modules/.bin/vite preview
