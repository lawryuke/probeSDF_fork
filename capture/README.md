# Estudio de captura de ProbeSDF

Aplicación web React para Android y PC con un proceso Linux que reconstruye un objeto estático. Los datos de cada captura se guardan en el servidor. El teléfono se ocupa de la cámara, la subida y el visor. El PLY conserva la resolución final del motor. El GLB del visor parte de la malla final LOD0, se simplifica hasta un objetivo de 150 000 triángulos y conserva el color por vértice. La escala es relativa.

## Iniciar en este equipo

Desde la raíz de ProbeSDF, ejecuta:

```bash
./capture/start.sh
```

Abre [la aplicación local](http://localhost:8080). Si ya hay un servidor activo, basta con abrir la dirección. Usa **Ver escena de ejemplo** para comparar dos mallas existentes, o **Grabar con la cámara** / **Importar video** para crear tu propia captura.

En Android conectado por USB con depuración autorizada, ejecuta en el PC `adb reverse tcp:8080 tcp:8080` y abre `http://localhost:8080` en Chrome del teléfono. Para uso por red, coloca un proxy HTTPS delante del servicio y sirve la página, la API y los archivos desde el mismo origen. Configura el proxy para admitir fragmentos de 4 MiB y entregar los eventos SSE sin almacenamiento intermedio. La cámara del navegador requiere un contexto seguro. [Acceso a la cámara](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)

## Flujo del usuario

1. Graba aproximadamente 60 s alrededor de un objeto fijo, con una vuelta a media altura y otra desde arriba. El perfil inicial prefiere 1080p a 30 fps. Android y PC pueden importar MP4, MOV o WebM.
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
| `CAPTURE_HOST`, `CAPTURE_PORT` | `127.0.0.1`, `8080` | Escucha local del servicio. |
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
