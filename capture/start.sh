#!/usr/bin/env bash
# Inicia el procesador (API). Por defecto escucha en la IP de Tailscale de este equipo.
set -eu

usage() {
  cat <<'EOF'
Uso: ./capture/start.sh [--host IP|tailscale|local] [--port PUERTO]

  --host   Dirección donde escucha la API.
           tailscale  IP de Tailscale de este equipo (por defecto)
           local      127.0.0.1, solo este equipo
           IP         una dirección concreta, por ejemplo 100.67.209.23
  --port   Puerto de la API (por defecto 8080).
EOF
}

resolve_host() {
  case "$1" in
    tailscale)
      if ! ip=$(tailscale ip -4 2>/dev/null | head -n1) || [[ -z "$ip" ]]; then
        echo "No se encontró la IP de Tailscale. Conecta Tailscale o usa --host local." >&2
        exit 1
      fi
      echo "$ip" ;;
    local) echo 127.0.0.1 ;;
    *) echo "$1" ;;
  esac
}

host="${CAPTURE_HOST:-tailscale}"
port="${CAPTURE_PORT:-8080}"
while (($#)); do
  case "$1" in
    --host) host="${2:?Falta el valor de --host}"; shift 2 ;;
    --port) port="${2:?Falta el valor de --port}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Opción desconocida: $1" >&2; usage >&2; exit 1 ;;
  esac
done

cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python || ! -x ../Release/Headless ]]; then
  echo "Prepara el entorno Python y Headless según capture/INICIO.md." >&2
  exit 1
fi

CAPTURE_HOST=$(resolve_host "$host")
export CAPTURE_HOST CAPTURE_PORT="$port"
echo "API en http://$CAPTURE_HOST:$CAPTURE_PORT" >&2
exec .venv/bin/python server.py
