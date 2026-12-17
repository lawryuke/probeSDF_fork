# Levantar el estudio de captura

Guía rápida. Los detalles están en el [README](README.md) y la [API](API.md).

El estudio tiene dos procesos:

| Proceso | Script | Puerto | Dónde corre |
|---|---|---|---|
| Procesador (API) | `./capture/start.sh` | 8080 | PC con GPU NVIDIA |
| Cliente web (React) | `./capture/start-client.sh` | 5173 | El mismo PC u otro equipo |

Los equipos se conectan por [Tailscale](https://tailscale.com/). Instálalo en cada equipo y en el celular, con la misma cuenta o compartiendo la máquina. Ejecuta los comandos desde la raíz del repositorio.

| Script | Flag | Valores | Por defecto |
|---|---|---|---|
| `start.sh` | `--host` | `tailscale`, `local` o una IP | `tailscale` |
| `start.sh` | `--port` | puerto | `8080` |
| `start-client.sh` | `--api` | IP, IP:PUERTO, URL, `tailscale` o `local` | `tailscale` (este equipo) |
| `start-client.sh` | `--host` | `local`, `tailscale`, `all` o una IP | `local` |
| `start-client.sh` | `--port` | puerto | `5173` |

Para ver la IP de Tailscale de un equipo, ejecuta `tailscale ip -4`; empieza por `100.`. `--help` muestra la ayuda de cada script.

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

## Opción 2: PC con GPU y laptop

```bash
# En el PC con GPU
./capture/start.sh
```

```bash
# En la laptop
./capture/start-client.sh --api <IP-tailscale-del-PC>
```

Abre http://localhost:5173 en la laptop. La laptop solo necesita el paso de `npm`, no la GPU ni Python.

## Opción 3: celular

Con Tailscale en el celular, arranca el cliente escuchando en la IP de Tailscale:

```bash
./capture/start.sh
./capture/start-client.sh --host tailscale
```

En Chrome del celular abre `http://<IP-tailscale-del-equipo-del-cliente>:5173`. Con HTTP, **Grabar con la cámara** abre la cámara nativa de Android. No hay vista previa dentro de la página.

Para tener la vista previa, conecta el celular por USB y usa el cliente local:

```bash
./capture/start-client.sh
adb reverse tcp:5173 tcp:5173
```

En Chrome del celular abre http://localhost:5173.

## Opción 4: usar solo el cliente con la API de otra persona

Para quien no tiene GPU y se conecta al procesador de otra persona. Necesitas git, Node 22.12 o posterior y acceso por Tailscale al equipo que corre la API. El dueño de la API comparte su máquina desde el panel de Tailscale (menú `...` → **Share**) y la arranca con `./capture/start.sh`.

```bash
git clone https://github.com/lawryuke/probeSDF_fork.git ProbeSDF
cd ProbeSDF
npm --prefix capture/web ci
npm --prefix capture/web run build

curl http://<IP-tailscale-de-la-API>:8080/health
./capture/start-client.sh --api <IP-tailscale-de-la-API>
```

Abre http://localhost:5173. Los videos se procesan y se guardan en el equipo de la API. Cada navegador solo ve sus propios trabajos, y la cola procesa un trabajo a la vez.

Sin instalar nada: si el dueño de la API también corre `./capture/start-client.sh --host tailscale`, basta con abrir `http://<su-IP-tailscale>:5173` en el navegador.

## Sin Tailscale

Usa `--host local` en `start.sh` y `--api local` en `start-client.sh` para trabajar solo en este equipo. Para la red local, usa `--host all` en el cliente. Ten en cuenta que entonces cualquier dispositivo de esa red puede abrirlo.

No publiques la API con ngrok ni en Internet: no tiene autenticación.

## Comprobar

- La API responde en `http://<IP-tailscale-de-la-API>:8080/health`. Cada script muestra al arrancar la dirección en la que escucha.
- Pruebas: `(cd capture && .venv/bin/python -m unittest -v test_service)`.
- Si un script dice que falta algo, repite el paso de **Preparar** que corresponde.
