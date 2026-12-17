# API de procesamiento de ProbeSDF

El sistema final se conecta por HTTP al host y puerto del procesador. Un solo puerto TCP, por defecto 8080, acepta el video, comunica avances mediante Server-Sent Events (SSE) y entrega los resultados. El procesador responde a conexiones iniciadas por el cliente. El cliente puede cerrar la conexión y consultar el mismo trabajo más tarde.

En las operaciones que modifican datos envía `X-Capture: 1`. Al crear un trabajo, conserva la cookie `capture_owner` de la respuesta y reenvíala en las siguientes peticiones. En una integración servidor a servidor, mantén **una sesión de cookies por usuario** del sistema final. En un navegador que use React, el proxy del cliente gestiona el mismo origen.

| Método y ruta | Datos y resultado |
|---|---|
| GET /health | Estado del servicio en JSON. |
| POST /jobs | JSON con `size` en bytes y `digest` SHA-256 hexadecimal del archivo completo. Devuelve HTTP 201, `id`, `offset` y cookie. |
| PATCH /jobs/{id}/video | Cuerpo binario de hasta 4 MiB y cabecera `Upload-Offset` con el desplazamiento inicial en bytes. Devuelve el siguiente `offset`. Ante 409 o pérdida de conexión, consulta el trabajo y reanuda desde el valor confirmado. |
| POST /jobs/{id}/submit | Al completar el archivo, encola la preparación. Puede repetirse. |
| GET /jobs, GET /jobs/{id} | Historial del propietario o estado actual, etapa, avance disponible, intento y vista previa. |
| GET /jobs/{id}/events | Flujo SSE con estados JSON y revisiones. Admite `Last-Event-ID`. Al reconectar se obtiene el estado actual; también se puede consultar por HTTP. |
| GET /jobs/{id}/views | En la etapa `review`, lista de nombres de vistas. |
| GET /jobs/{id}/views/{nombre}/image o /mask | Foto rectificada o máscara PNG de la vista. |
| PUT /jobs/{id}/views/{nombre}/mask | PNG corregido, de las mismas dimensiones. |
| GET o PUT /jobs/{id}/box | Leer o ajustar la caja con JSON `{"center":[x,y,z],"radius":r}` o `{"auto":true}`. |
| POST /jobs/{id}/continue | Confirmar las máscaras y la caja durante `review` para iniciar la reconstrucción. |
| GET /jobs/{id}/artifacts/{nombre}?attempt={intento} | Descargar el artefacto publicado. Usar `preview` para el visor. Al llegar a `done` están disponibles `model.glb` y `mesh.ply`. |
| POST /jobs/{id}/retry | Recuperar un trabajo técnico fallido. `?lean=1` solicita menor resolución cuando hay vistas preparadas. |
| DELETE /jobs/{id} | Eliminar el trabajo del propietario. Devuelve 409 mientras el proceso está activo. |

## Enviar un video desde Bash

El ejemplo usa curl, jq y herramientas GNU. Ejecuta el bloque con la ruta del video y la dirección del procesador; sustituye `<IP-TAILSCALE>` por la IP de Tailscale del equipo con GPU. Conserva el directorio de sesión para otras consultas sobre el trabajo.

```bash
set -e
api=http://<IP-TAILSCALE>:8080
video=/ruta/objeto.mp4
session=$(mktemp -d)
size=$(stat -c %s "$video")
digest=$(sha256sum "$video" | cut -d' ' -f1)
job=$(curl -fsS -c "$session/cookies" -H 'X-Capture: 1' -H 'Content-Type: application/json' \
  --data "$(jq -nc --argjson size "$size" --arg digest "$digest" '{size:$size,digest:$digest}')" \
  "$api/jobs" | jq -er .id)

offset=0
while (( offset < size )); do
  dd if="$video" of="$session/chunk" bs=4M count=1 iflag=skip_bytes skip="$offset" status=none
  offset=$(curl -fsS -b "$session/cookies" -X PATCH -H 'X-Capture: 1' \
    -H "Upload-Offset: $offset" -H 'Content-Type: application/octet-stream' \
    --data-binary @"$session/chunk" "$api/jobs/$job/video" | jq -er .offset)
done
curl -fsS -b "$session/cookies" -H 'X-Capture: 1' -X POST "$api/jobs/$job/submit"
curl -NsS -b "$session/cookies" "$api/jobs/$job/events"
```

Cuando el estado indique `review`, presenta las vistas para su revisión. Tras la confirmación del usuario:

```bash
curl -fsS -b "$session/cookies" -H 'X-Capture: 1' -X POST "$api/jobs/$job/continue"
curl -NsS -b "$session/cookies" "$api/jobs/$job/events"
# En estado done
curl -f -b "$session/cookies" "$api/jobs/$job/artifacts/model.glb" -o modelo.glb
```
