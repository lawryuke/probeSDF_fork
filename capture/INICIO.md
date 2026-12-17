# Levantar el estudio de captura

Guía rápida. Los detalles están en el [README](README.md) y la [API](API.md).

El estudio tiene dos procesos:

| Proceso | Script | Puerto | Dónde corre |
|---|---|---|---|
| Procesador (API) | `./capture/start.sh` | 8080 | PC con GPU NVIDIA |
| Cliente web (React) | `./capture/start-client.sh` | 5173 | El mismo PC u otro equipo |

Ejecuta los comandos desde la raíz del repositorio.

## Preparar (una sola vez)

En el PC con GPU:

```bash
cmake --build Release --target Headless --parallel 1
uv venv --python 3.11 capture/.venv
uv pip install --python capture/.venv/bin/python -r capture/requirements.lock
```

En el equipo que sirve el cliente, que puede ser el mismo PC (requiere Node 22.12 o posterior):

```bash
npm --prefix capture/web ci
npm --prefix capture/web run build
```

Repite `npm --prefix capture/web run build` después de cada cambio en `capture/web`.

## Opción 1: todo en un PC

```bash
./capture/start.sh            # terminal 1
./capture/start-client.sh     # terminal 2
```

Abre http://localhost:5173.

## Opción 2: celular en la misma Wi-Fi

```bash
./capture/start.sh
CAPTURE_CLIENT_HOST=0.0.0.0 ./capture/start-client.sh
```

En Chrome del celular abre `http://<IP-del-PC>:5173`. Para ver la IP del PC, ejecuta `hostname -I`. Si no carga, abre el puerto en el firewall con `sudo ufw allow 5173/tcp`.

Con HTTP, **Grabar con la cámara** abre la cámara nativa de Android. No hay vista previa dentro de la página.

## Opción 3: celular por USB

```bash
./capture/start.sh
./capture/start-client.sh
adb reverse tcp:5173 tcp:5173
```

En Chrome del celular abre http://localhost:5173. Así funciona la vista previa de la cámara dentro de la página.

## Opción 4: PC con GPU y laptop por Tailscale

Instala Tailscale en ambos equipos con la misma cuenta. Para ver la IP de Tailscale del PC, ejecuta `tailscale ip -4`; empieza por `100.`.

```bash
# En el PC con GPU
CAPTURE_HOST=<IP-tailscale-del-PC> ./capture/start.sh
```

```bash
# En la laptop
CAPTURE_API_URL=http://<IP-tailscale-del-PC>:8080 ./capture/start-client.sh
```

Abre http://localhost:5173 en la laptop. La laptop solo necesita el paso de `npm`, no la GPU ni Python.

No publiques la API con ngrok ni en Internet: no tiene autenticación.

## Opción 5: usar solo el cliente con la API de otra persona

Para quien no tiene GPU y se conecta al procesador de otra persona. Necesitas git, Node 22.12 o posterior y acceso por Tailscale al equipo que corre la API. El dueño de la API comparte su máquina desde el panel de Tailscale (menú `...` → **Share**) y la arranca con `CAPTURE_HOST=<su-IP-tailscale> ./capture/start.sh`.

```bash
git clone https://github.com/lawryuke/probeSDF_fork.git ProbeSDF
cd ProbeSDF
npm --prefix capture/web ci
npm --prefix capture/web run build

curl http://<IP-tailscale-de-la-API>:8080/health
CAPTURE_API_URL=http://<IP-tailscale-de-la-API>:8080 ./capture/start-client.sh
```

Abre http://localhost:5173. Los videos se procesan y se guardan en el equipo de la API. Cada navegador solo ve sus propios trabajos, y la cola procesa un trabajo a la vez.

Sin instalar nada: si el dueño de la API también corre el cliente con `CAPTURE_CLIENT_HOST=<su-IP-tailscale> ./capture/start-client.sh`, basta con abrir `http://<su-IP-tailscale>:5173` en el navegador.

## Comprobar

- La API responde en `http://<host-de-la-API>:8080/health`.
- Pruebas: `(cd capture && .venv/bin/python -m unittest -v test_service)`.
- Si un script dice que falta algo, repite el paso de **Preparar** que corresponde.
