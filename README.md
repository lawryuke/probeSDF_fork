# Escáner 3D de objetos a partir de video

Graba un video alrededor de un objeto con el teléfono o súbelo desde el PC, y el sistema devuelve una malla 3D con color que puedes girar en el navegador y descargar en GLB o PLY.

![Resultado: foto de entrada, geometría reconstruida y malla con color](docs/img/resultado-toro.jpg)

*Torito de cerámica grabado con un teléfono (24 s, 1080p). De izquierda a derecha: fotograma del video, geometría reconstruida y malla con color por vértice, vistas desde la misma cámara. Los fragmentos sueltos alrededor son partes de la mesa que las máscaras automáticas no separaron del objeto.*

> [!NOTE]
> Este repositorio es un fork no oficial de **ProbeSDF**, creado por Briac Toussaint, Diego Thomas y Jean-Sébastien Franco (Inria, equipo Morpheo). El método, el artículo y el motor de reconstrucción son obra suya: [repositorio original](https://gitlab.inria.fr/projects-morpheo/ProbeSDF) · [artículo](http://arxiv.org/abs/2412.10084) · [página del proyecto](https://projects-morpheo.gitlabpages.inria.fr/ProbeSDF/).
>
> Este fork añade la aplicación de captura (`capture/`), que convierte un video en una escena para el motor, y un cambio pequeño en `src/sequence/ReconstructionVolume.cpp` para que el motor avise cuando termina de escribir cada malla.

## Técnica de escaneo

El sistema combina **fotogrametría** para estimar las cámaras con **reconstrucción neuronal de superficies** basada en un SDF (función de distancia con signo).

```
Video → fotogramas nítidos → COLMAP (poses de cámara) → máscaras del objeto
      → revisión del usuario → ProbeSDF (SDF optimizado en GPU) → Marching Cubes → malla GLB/PLY
```

1. **Selección de vistas.** FFmpeg extrae 4 fotogramas por segundo y el sistema conserva los más nítidos (varianza del Laplaciano), descartando los repetidos.
2. **Calibración.** COLMAP empareja puntos entre fotogramas y estima la posición y orientación de cada cámara. Después elimina la distorsión de la lente.
3. **Segmentación.** GrabCut separa el objeto del fondo, con propagación por flujo óptico entre vistas vecinas. El usuario puede corregir las máscaras y la caja del objeto en el navegador.
4. **Reconstrucción.** ProbeSDF representa el objeto con un SDF en una rejilla dispersa de vóxeles. Renderiza el volumen, lo compara con las fotos y corrige la forma por descenso de gradiente. El color se modela con dos componentes:
   - *features* espaciales de alta resolución para la textura;
   - *light field probes* (armónicos esféricos) de baja resolución para la iluminación y los reflejos.

   Un MLP pequeño combina ambos componentes. La optimización va de grueso a fino en 5 niveles de detalle (LOD4 → LOD0).
5. **Malla.** Marching Cubes extrae la superficie en cada nivel. La aplicación muestra las mallas intermedias mientras el cálculo continúa y, al final, publica un GLB simplificado a 150 000 triángulos con color por vértice.

La escala del resultado es relativa: sin una medida de referencia en la escena no hay centímetros reales.

## Hardware requerido

| | Requisito | Probado en este fork |
|---|---|---|
| GPU | NVIDIA serie RTX 3000 o 4000, con al menos 6 GB de VRAM | RTX 4060, 8 GB (compute capability 8.9) |
| Sistema | Linux para el servidor de reconstrucción | Ubuntu 26.04 |
| Captura | Teléfono Android o PC con navegador; también se puede subir un archivo de video | Video de teléfono a 1080p |

El build apunta a la compute capability 8.6 (`CMAKE_CUDA_ARCHITECTURES` en `CMakeLists.txt`). Cámbiala si tu GPU es otra.

## Software y librerías

**Motor de reconstrucción (C++/CUDA)**
- CUDA Toolkit (probado con 13.5), gcc/g++ 13, CMake ≥ 3.20 (probado con 4.2)
- OpenGL 4.6 con EGL (modo sin pantalla) y shaders GLSL
- GLFW, Assimp, Eigen y zlib, que descarga `install_script.sh`
- Incluidas en `src/`: Dear ImGui, ImPlot, glm, glad, tinyply, miniply, TinyXML-2, nlohmann/json, minizip, tinyexr, stb, cnpy, libmorton

**Servicio de captura (Python 3.11)**
- FFmpeg y ffprobe
- pycolmap 3.13 (COLMAP), OpenCV, NumPy, SciPy, trimesh, fast-simplification
- Flask y waitress para la API HTTP con eventos en tiempo real (SSE)

**Cliente web**
- Node 22.12 o posterior, React 19, Three.js y Vite 7

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `src/` | Motor ProbeSDF: optimización (`sequence/DifferentialRendering.cpp`), rejilla dispersa, Marching Cubes y kernels CUDA (`sequence/cuda/`) |
| `resources/shaders/` | Compute shaders GLSL del motor |
| `capture/pipeline.py` | Pipeline de video a malla: fotogramas, COLMAP, máscaras, conversión de escena, ejecución del motor y GLB |
| `capture/server.py` | API HTTP: subida reanudable, cola de trabajos y eventos de progreso |
| `capture/web/` | Aplicación React: grabación, revisión de máscaras y visor 3D |
| `capture/profiles/object.json` | Parámetros de optimización por nivel de detalle |
| `scripts/` | Scripts del proyecto original para datasets de evaluación (DTU, BlendedMVS…) |

## Instalación en Linux

Ajusta las versiones y rutas a las instaladas en tu equipo.

1. Instala los paquetes del sistema:

   ```bash
   sudo apt-get install -y build-essential cmake git xorg-dev libegl-dev ffmpeg
   ```

2. Clona el repositorio:

   ```bash
   git clone https://github.com/lawryuke/probeSDF_fork.git ProbeSDF
   cd ProbeSDF
   ```

3. Configura el compilador y CUDA. Ejecuta esto en cada terminal nueva antes de compilar, o guárdalo en un archivo `.envrc` si usas [direnv](https://direnv.net/):

   ```bash
   export CC=/usr/bin/gcc-13
   export CXX=/usr/bin/g++-13
   export CUDACXX=/usr/local/cuda-13.5/bin/nvcc
   export PATH="/usr/local/cuda-13.5/bin:$PATH"
   export LD_LIBRARY_PATH="/usr/local/cuda-13.5/lib64:$LD_LIBRARY_PATH"
   ```

4. Descarga y compila las dependencias (zlib, GLFW, Assimp y Eigen) en `libs_install/`:

   ```bash
   ./install_script.sh
   ```

5. Compila el motor en `Release/`:

   ```bash
   cmake -S . -B Release -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_PREFIX_PATH="$PWD/libs_install" \
     -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_FLAGS="-ccbin $CXX"
   cmake --build Release --parallel
   ```

   Se generan `Release/ProbeSDF` (interfaz gráfica), `Release/Headless` (sin pantalla) y `Release/VolumetricRenderer`. Si la compilación se queda sin RAM, reduce los procesos, por ejemplo con `--parallel 2`.

6. Prepara el servicio de captura (Python con [uv](https://docs.astral.sh/uv/)):

   ```bash
   uv venv --python 3.11 capture/.venv
   uv pip install --python capture/.venv/bin/python -r capture/requirements.lock
   ```

7. Compila el cliente web:

   ```bash
   npm --prefix capture/web ci
   npm --prefix capture/web run build
   ```

   Repite este paso después de cada cambio en `capture/web`.

### Instalación en Windows (solo el motor, sin probar en este fork)

Pasos del proyecto original, para Visual Studio 2022 y CUDA 12.6, desde una *Developer PowerShell*:

```powershell
git clone -b main https://gitlab.inria.fr/projects-morpheo/ProbeSDF.git
cd ProbeSDF/
$install_dir = (Join-Path $pwd "/libs_install")
./install_script_win.ps1
mkdir build; cd build
cmake .. -DCMAKE_PREFIX_PATH="$install_dir" -DCMAKE_GENERATOR_TOOLSET="cuda=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
cmake --build . --target INSTALL --config Release -j
cd ../
cp ./libs_install/bin/assimp-vc143-mt.dll ./Release/
cp ./libs_install/bin/glfw3.dll ./Release/
```

En portátiles con dos GPU, elige la GPU dedicada en la configuración de gráficos de Windows. El servicio de captura requiere Linux.

## Ejecución

Ejecuta los comandos desde la raíz del repositorio, en dos terminales:

```bash
./capture/start.sh            # terminal 1: API y reconstrucción (puerto 8080)
./capture/start-client.sh     # terminal 2: aplicación web (puerto 5173)
```

Abre http://localhost:5173. Para comprobar que la API responde, abre http://localhost:8080/health.

**Desde el celular**
- **Misma Wi-Fi:** arranca el cliente con `CAPTURE_CLIENT_HOST=0.0.0.0 ./capture/start-client.sh` y abre `http://<IP-del-PC>:5173` en Chrome. Ves la IP con `hostname -I`. Por HTTP, el botón de grabar abre la cámara nativa de Android.
- **Por USB:** ejecuta `adb reverse tcp:5173 tcp:5173` y abre http://localhost:5173 en el teléfono. Así funciona la vista previa de la cámara dentro de la página.

**PC con GPU y otro equipo por Tailscale**

```bash
# En el PC con GPU
CAPTURE_HOST=<IP-TAILSCALE> ./capture/start.sh
# En el otro equipo (solo necesita Node y el paso 7)
CAPTURE_API_URL=http://<IP-TAILSCALE>:8080 ./capture/start-client.sh
```

No expongas la API a Internet: no tiene autenticación. Más opciones en [capture/INICIO.md](capture/INICIO.md); las variables de configuración están en [capture/README.md](capture/README.md) y los endpoints en [capture/API.md](capture/API.md).

**Solo el motor, sin la aplicación**

```bash
./Release/Headless <ruta>/sceneconfig.txt 0 0     # reconstrucción sin pantalla
./Release/ProbeSDF                                 # interfaz gráfica
```

El proceso necesita `params.txt` y `resources/shaders` en su directorio de trabajo. Las mallas se escriben en `<destino>/LOD<n>/mesh_0.ply`. Para generar escenas de DTU, usa `python ./scripts/run_dtu.py ./Release ruta/a/DTU/`, que requiere el entorno de `scripts/environment.yml`.

**Pruebas**

```bash
(cd capture && .venv/bin/python -m unittest -v test_service)
```

## Ejemplo de uso

1. Coloca un objeto quieto, con textura visible y buena luz, sobre una superficie fija.
2. En la aplicación pulsa **Grabar con la cámara** y recorre el objeto despacio durante 20–60 s, en una vuelta completa, subiendo la cámara en algún momento para ver la parte superior. También puedes importar un MP4, MOV o WebM de hasta 150 s y 4K.
3. Pulsa **Procesar video**. El servidor extrae los fotogramas, calibra las cámaras y calcula las máscaras.
4. En **Revisar el objeto**, el verde marca el objeto. Corrige con el pincel lo que sobre o falte, revisa que la caja amarilla contenga el objeto y pulsa **Confirmar y reconstruir**.
5. Mientras el motor optimiza aparecen mallas intermedias (LOD4 y luego LOD2). Al terminar puedes girar el modelo final, mostrar sus triángulos y descargarlo en GLB o PLY.

Así fue la ejecución de la imagen superior en la RTX 4060:

| Etapa | Resultado |
|---|---|
| Video | 24 s, 1920×1080 |
| Calibración | 47 de 47 vistas registradas, error de reproyección 0,56 px, 45 s |
| Segmentación | 16 s |
| Reconstrucción | 201 s, VRAM máxima medida 2,5 GB |
| Malla final | 2 381 724 triángulos (GLB simplificado a 150 000) |

La calidad depende sobre todo de las máscaras. En este ejemplo, partes de la mesa quedaron dentro de la máscara y aparecen como fragmentos alrededor del objeto. Corregirlas en el paso 4 las elimina.

## Imágenes

Reconstrucción de la escena DTU 63 con la interfaz gráfica del motor (imagen del proyecto original):

![Interfaz de reconstrucción de ProbeSDF](readme_images/reconstruction_gui.png)

Visión general del método, del artículo original:

![Pipeline de ProbeSDF](readme_images/Teaser.png)

## Licencia y cita

El motor ProbeSDF está sujeto a una [licencia no comercial](LICENSE.md). Si usas este trabajo, cita el artículo original:

```bibtex
@inproceedings{toussaint2025probesdf,
  title={ProbeSDF: Light Field Probes For Neural Surface Reconstruction},
  author={Toussaint, Briac and Thomas, Diego and Franco, Jean-S{\'e}bastien},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={11026--11035},
  year={2025}
}
```
