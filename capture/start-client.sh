#!/usr/bin/env bash
# Inicia el cliente React y reenvía las peticiones a la API indicada.
set -eu

usage() {
  cat <<'EOF'
Uso: ./capture/start-client.sh [--api IP[:PUERTO]|URL] [--host IP|tailscale|local|all] [--port PUERTO]

  --api    Dirección de la API. Acepta una IP (usa el puerto 8080), IP:PUERTO
           o una URL completa. Por defecto, la IP de Tailscale de este equipo.
  --host   Dirección donde escucha el cliente.
           local      127.0.0.1, solo este equipo (por defecto)
           tailscale  IP de Tailscale de este equipo, para otros dispositivos de la tailnet
           all        0.0.0.0, todas las interfaces (red local incluida)
           IP         una dirección concreta
  --port   Puerto del cliente (por defecto 5173).

Ejemplo: ./capture/start-client.sh --api 100.67.209.23
EOF
}

tailscale_ip() {
  if ! ip=$(tailscale ip -4 2>/dev/null | head -n1) || [[ -z "$ip" ]]; then
    echo "No se encontró la IP de Tailscale. Conecta Tailscale o indica --api y --host." >&2
    exit 1
  fi
  echo "$ip"
}

resolve_host() {
  case "$1" in
    tailscale) tailscale_ip ;;
    local) echo 127.0.0.1 ;;
    all) echo 0.0.0.0 ;;
    *) echo "$1" ;;
  esac
}

resolve_api() {
  case "$1" in
    http://*|https://*) echo "$1" ;;
    tailscale) echo "http://$(tailscale_ip):8080" ;;
    local) echo "http://127.0.0.1:8080" ;;
    *:*) echo "http://$1" ;;
    *) echo "http://$1:8080" ;;
  esac
}

api="${CAPTURE_API_URL:-tailscale}"
host="${CAPTURE_CLIENT_HOST:-local}"
port="${CAPTURE_CLIENT_PORT:-5173}"
while (($#)); do
  case "$1" in
    --api) api="${2:?Falta el valor de --api}"; shift 2 ;;
    --host) host="${2:?Falta el valor de --host}"; shift 2 ;;
    --port) port="${2:?Falta el valor de --port}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Opción desconocida: $1" >&2; usage >&2; exit 1 ;;
  esac
done

cd "$(dirname "$0")/web"
if [[ ! -x node_modules/.bin/vite || ! -f dist/index.html ]]; then
  echo "Ejecuta npm ci y npm run build en capture/web." >&2
  exit 1
fi

CAPTURE_API_URL=$(resolve_api "$api")
CAPTURE_CLIENT_HOST=$(resolve_host "$host")
export CAPTURE_API_URL CAPTURE_CLIENT_HOST CAPTURE_CLIENT_PORT="$port"
echo "Cliente en http://$CAPTURE_CLIENT_HOST:$CAPTURE_CLIENT_PORT → API $CAPTURE_API_URL" >&2
exec node_modules/.bin/vite preview
