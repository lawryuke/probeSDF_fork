# Estudio de captura de ProbeSDF

Aplicación web React para Android y PC con un proceso Linux que reconstruye un objeto estático. Los datos de cada captura se guardan en el servidor. El teléfono se ocupa de la cámara, la subida y el visor. El PLY conserva la resolución final del motor. El GLB del visor parte de la malla final LOD0, se simplifica hasta un objetivo de 150 000 triángulos y conserva el color por vértice. La escala es relativa.

Guía rápida para levantarlo en un PC, con el celular, en remoto por Tailscale o usando solo el cliente: [INICIO.md](INICIO.md).

## Iniciar

El procesador expone una API HTTP en el puerto **8080**. El cliente React tiene un servidor independiente en el **5173**. Cada uno puede ejecutarse en un equipo distinto. Los equipos se conectan por [Tailscale](https://tailscale.com/). Desde la raíz del repositorio, inicia los dos procesos en terminales separadas:

```bash
# Terminal del procesador con GPU: escucha en la IP de Tailscale de este equipo
./capture/start.sh
```

```bash
# Terminal del cliente: reenvía a la API de este mismo equipo por Tailscale
./capture/start-client.sh
```

Abre [el estudio](http://localhost:5173). Para conectar otro sistema al procesador, usa los [endpoints y el ejemplo de envío](API.md).

Si el cliente corre en otro equipo, pásale la IP de Tailscale del procesador:

```bash
./capture/start-client.sh --api 100.x.y.z
```

| Script | Flag | Valores | Por defecto |
|---|---|---|---|
| `start.sh` | `--host` | `tailscale`, `local` (127.0.0.1) o una IP | `tailscale` |
| `start.sh` | `--port` | puerto de la API | `8080` |
| `start-client.sh` | `--api` | IP, IP:PUERTO, URL, `tailscale` o `local` | `tailscale` (este equipo, puerto 8080) |
| `start-client.sh` | `--host` | `local`, `tailscale`, `all` (0.0.0.0) o una IP | `local` |
| `start-client.sh` | `--port` | puerto del cliente | `5173` |

`--help` muestra la ayuda de cada script. Las variables de entorno de la tabla de [Operación y diagnóstico](#operación-y-diagnóstico) siguen funcionando; los flags tienen prioridad.

El navegador visita el puerto 5173 del equipo que sirve React. Ese proceso reenvía las peticiones de trabajos, descargas y eventos a la URL del procesador. El cliente conserva la cookie de propietario al enviar fragmentos y recibir eventos. Cambiar de servidor de datos requiere cookies y trabajos válidos en ese servidor.

Para usar la cámara de Android por USB, inicia el cliente en el PC, ejecuta `adb reverse tcp:5173 tcp:5173` y abre `http://localhost:5173` en Chrome del teléfono. Por Wi-Fi con HTTP, **Grabar con la cámara** solicita la cámara nativa trasera mediante el selector de video de Android. Al aceptar la toma, pulsa **Procesar video**. La previsualización en directo dentro de la página requiere HTTPS o localhost. En producción, sirve `web/dist` desde el servidor web del sistema final y reenvía `/jobs`, `/demo` y `/health` al procesador, con fragmentos de 4 MiB y SSE sin buffering. [Cámara del navegador](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)

## Flujo del usuario

1. Graba aproximadamente 60 s alrededor de un objeto fijo, en una sola vuelta horizontal continua. Para cubrir la parte superior, puedes elevar la cámara durante esa misma grabación. El perfil inicial prefiere 1080p a 30 fps. Android y PC pueden importar MP4, MOV o WebM.
2. Reproduce la toma y pulsa **Procesar video**. La app guarda una copia local durante la subida cuando el navegador dispone de espacio. Si se corta la red, abre esa captura y reanuda. También se puede volver a seleccionar el mismo archivo.
3. El servidor selecciona vistas, registra cámaras con COLMAP y estima las máscaras. Los tiempos dependen de la captura y el equipo. El historial del navegador permite recuperar el trabajo.
4. En **Revisar el objeto**, el verde representa el primer plano. Añade o quita regiones con el pincel. Cambia de vista para examinar los lados. La caja amarilla debe contener el objeto. Puedes recalcularla después de corregir máscaras o ajustar centro y radio. Pulsa **Confirmar y reconstruir**.
5. Durante el cálculo aparecen mallas intermedias. Gira el modelo o activa **Mostrar triángulos**. Al terminar puedes descargar el GLB o el PLY. El botón **Eliminar captura** borra del almacenamiento gestionado el video y los resultados de ese trabajo.

## Instalar en otro equipo

El servidor requiere Linux, FFmpeg y ffprobe en el PATH, una GPU NVIDIA que ejecute ProbeSDF con EGL/CUDA y el binario Headless compilado. Para compilar ProbeSDF y sus dependencias sigue el [README del motor](../README.md). Recompila Headless con este código para que anuncie cada PLY después de cerrar el archivo. El servicio usa un entorno Python 3.11 propio con pycolmap. El entorno Conda para los scripts DTU se puede seguir usando aparte.

```bash
cmake --build Release --target Headless --parallel 1
uv venv --python 3.11 capture/.venv
uv pip install --python capture/.venv/bin/python -r capture/requirements.lock
npm --prefix capture/web ci
npm --prefix capture/web run build
./capture/start.sh
```

El frontend requiere una versión de Node compatible con Vite 7 (por ejemplo Node 22.12 o posterior). Para modificar la interfaz, arranca la API y ejecuta `npm --prefix capture/web run dev`; el servidor de desarrollo redirige la API al puerto 8080. Para preparar el ejemplo local con tu salida DTU, ejecuta:

```bash
capture/.venv/bin/python capture/demo.py ../DTU/dtu_scan63/ours
```

## Operación y diagnóstico

| Variable | Valor inicial | Función |
|---|---|---|
| `CAPTURE_DATA` | `capture/data` | Directorio privado de trabajos, eventos de estado y escenas. Debe tener espacio para cuadros, calibración, máscaras y mallas. |
| `CAPTURE_HOST`, `CAPTURE_PORT` | IP de Tailscale, `8080` | Escucha del servicio. Equivale a `--host` y `--port` de `start.sh`; acepta también `tailscale` o `local`. |
| `CAPTURE_API_URL` | IP de Tailscale del equipo, puerto `8080` | Dirección del procesador vista desde el servidor del cliente React. Equivale a `--api`. |
| `CAPTURE_CLIENT_HOST`, `CAPTURE_CLIENT_PORT` | `127.0.0.1`, `5173` | Interfaz y puerto del cliente React. Equivale a `--host` y `--port` de `start-client.sh`. |
| `CAPTURE_TIMEOUT_SECONDS` | `5400` | Tiempo máximo por ejecución de preparación o reconstrucción antes de liberar la cola. |
| `CAPTURE_SECURE_COOKIE` | `0` | Configurar `1` detrás de HTTPS para marcar la cookie como segura. |
| `CAPTURE_RETENTION_DAYS` | `0` | Cero conserva los trabajos hasta que el usuario los borre. Un valor positivo elimina por antigüedad trabajos inactivos, incluidas subidas y revisiones abandonadas. |

La cookie privada identifica al propietario en ese navegador. Borrar las cookies pierde el acceso a las capturas anteriores. La cola persiste en disco, ejecuta un proceso de reconstrucción a la vez y recupera trabajos al reiniciar el servidor. Las revisiones de máscaras esperan la confirmación del usuario. El perfil acepta un máximo de 512 MiB, 150 segundos y 4K por video. La primera versión está destinada a un piloto en un servidor de confianza. Para ofrecerlo públicamente deben definirse la identidad de los clientes, las cuotas de almacenamiento del despliegue y la licencia de uso comercial del motor. [Licencia](../LICENSE.md)

En cada trabajo, `manifest.json` contiene SHA-256, nombres y tiempos de vistas; `calibration.json` registra las vistas seleccionadas, las registradas y el error medio de reproyección; `masks/` contiene máscaras corregibles; `scene.json` incluye caja, cobertura angular, transformación y correspondencias de cámaras. Los tiempos de etapa quedan en `state.json`. Los procesos técnicos escriben en `worker.log` y `runs/<intento>/engine.log`. Los originales quedan en `runs/<intento>/output/LOD0/mesh_0.ply`. Una señal reconocible de agotamiento de memoria del motor activa un intento con vóxeles más grandes. El usuario también puede solicitar ese perfil al reintentar.

## Verificar

```bash
(cd capture && .venv/bin/python -m unittest -v test_service)
npm --prefix capture/web run build
```

Para repetir la prueba con DTU sin una cámara física, genera un video con las imágenes de la escena y súbelo mediante la interfaz:

```bash
ffmpeg -framerate 2 -i ../DTU/dtu_scan63/image/%06d.png -vf scale=800:600 \
  -pix_fmt yuv420p -c:v libx264 -threads 2 -r 24 /tmp/probesdf-frutas.mp4
```

Este video permite verificar el recorrido de software con datos conocidos. Queda por evaluar el comportamiento con exposición automática, desenfoque, movimiento real y prestaciones de teléfonos físicos. Las máscaras se estiman con GrabCut y propagación por flujo óptico en vistas contiguas cuando el primer plano es pequeño. Conviene inspeccionarlas antes de confirmar la reconstrucción. [Plan y criterios del piloto](../docs/plan-video-a-malla.md)

En la validación local con la RTX 4060, el video de prueba registró las 49 vistas, mostró LOD4 y LOD2 durante la optimización y produjo una malla de 2 894 796 triángulos. La prueba en Chromium recorrió subida, revisión y corrección de máscara, reconstrucción, descarga GLB y recuperación al recargar la página. Se comprobó también una subida interrumpida entre dos fragmentos y una grabación WebM con cámara simulada. Estas cifras describen esa ejecución concreta.
