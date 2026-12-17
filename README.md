
![alt text](readme_images/Teaser.png "Teaser")

> [!NOTE]
> **This is an unofficial fork.** ProbeSDF was created by Briac Toussaint, Diego Thomas and Jean-Sébastien Franco (Inria, Morpheo team). All credit for the method, the paper and the reconstruction engine goes to them. The original repository is [gitlab.inria.fr/projects-morpheo/ProbeSDF](https://gitlab.inria.fr/projects-morpheo/ProbeSDF) (mirror: [github.com/btoussai/ProbeSDF](https://github.com/btoussai/ProbeSDF)).
>
> This fork only adds a [video capture app](#video-capture-app-added-in-this-fork) that turns a phone video into a mesh using the original engine, plus a small change in `src/sequence/ReconstructionVolume.cpp` so the engine reports each mesh once it is written. In the rest of this README, "our" and "we" refer to the original authors. Please report engine issues upstream, and cite the original paper below.

# Project

Welcome to the repository for our paper called "ProbeSDF", available [here](http://arxiv.org/abs/2412.10084).
Please cite our work if you find it useful:

> @inproceedings{toussaint2025probesdf,
> title={ProbeSDF: Light Field Probes For Neural Surface Reconstruction},
> author={Toussaint, Briac and Thomas, Diego and Franco, Jean-S{\'e}bastien},
> booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
> pages={11026--11035},
> year={2025}
> }

The project page is here: [https://projects-morpheo.gitlabpages.inria.fr/ProbeSDF/](https://projects-morpheo.gitlabpages.inria.fr/ProbeSDF/)


# License

This code is subject to a non-commerical [license](LICENSE.md).

# Issues

Issues, questions or suggestions can be posted on [this github repository](https://github.com/btoussai/ProbeSDF).

# Pre-trained data

Pre-trained scenes, meshes and images can be downloaded [here](https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/YTQ9V0).
You will find:
- Volumetric data, that can be visualized with the volumetric renderer or opened with the python Warp code (see below).
- Meshes reconstructed by our method, Voxurf, NeuS2, 2DGS and more, on all the tested datasets.
- Images rendered from all the input viewpoints by the tested baselines, on the tested datasets.

# Fully-fused MLP

Pytorch bindings for our fully-fused MLP implementation are available [here](https://gitlab.inria.fr/projects-morpheo/fusedmlp).

## Video capture app (added in this fork)

Not part of the original project. The local React app records or imports a video, reviews its masks and previews the reconstructed mesh. [Quick start](capture/INICIO.md) · [Setup and usage](capture/README.md) · [Implementation plan](docs/plan-video-a-malla.md)

# Installation Requirements

| | Tested in this fork | Tested by the original authors |
|---|---|---|
| GPU | RTX 4060, 8 GB (compute capability 8.9) | RTX 3060 laptop |
| OS | Ubuntu 26.04 | Linux, Windows |
| Compiler | gcc/g++ 13 | gcc 11.4, Visual Studio 2022 |
| CUDA toolkit | 13.5 | 11.7, 12.6 |
| CMake | 4.2 | > 3.20 |

- An NVIDIA RTX 3000 or 4000 series GPU. The build targets compute capability 8.6 (`CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt`); change that value for other GPUs.
- At least 6 GB of VRAM. DTU uses a bit more than 4 GB.
- Use a gcc version supported by your CUDA toolkit as the CUDA host compiler.

### Installation on Linux

The commands below match the setup tested in this fork (gcc 13, CUDA 13.5). Replace the versions and paths with the ones installed on your machine.

1. Install the system packages:

   ```bash
   sudo apt-get install -y build-essential cmake git xorg-dev libegl-dev
   ```

2. Clone the repository:

   ```bash
   git clone https://github.com/lawryuke/probeSDF_fork.git ProbeSDF
   cd ProbeSDF
   ```

   The original repository is `https://gitlab.inria.fr/projects-morpheo/ProbeSDF.git`.

3. Set the compiler and CUDA paths. Run these in every new shell before building, or save them in an `.envrc` file if you use [direnv](https://direnv.net/):

   ```bash
   export CC=/usr/bin/gcc-13
   export CXX=/usr/bin/g++-13
   export CUDACXX=/usr/local/cuda-13.5/bin/nvcc
   export PATH="/usr/local/cuda-13.5/bin:$PATH"
   export LD_LIBRARY_PATH="/usr/local/cuda-13.5/lib64:$LD_LIBRARY_PATH"
   ```

4. Download and build the dependencies (zlib, GLFW, Assimp and Eigen) into `libs_install/`:

   ```bash
   ./install_script.sh
   ```

5. Build the programs into `Release/`:

   ```bash
   cmake -S . -B Release -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_PREFIX_PATH="$PWD/libs_install" \
     -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_FLAGS="-ccbin $CXX"
   cmake --build Release --parallel
   ```

   This produces `Release/ProbeSDF` (GUI), `Release/Headless`, `Release/VolumetricRenderer` and the other tools. If the build runs out of RAM, lower the job count, for example `--parallel 2`.

6. For the video capture app, continue with [capture/INICIO.md](capture/INICIO.md).

### Installation on Windows

These steps come from the original project and have not been tested in this fork. Assuming an appropriate version of Visual Studio and cuda is installed (tested with visual studio 22 and cuda 12.6), open a developper powershell command prompt and type the following commands:

- Clone the repo:
> git clone -b main https://gitlab.inria.fr/projects-morpheo/ProbeSDF.git  
> cd ProbeSDF/

- Run the install script to download and install the required libraries:
> \$install_dir = (Join-Path \$pwd "/libs\_install")  
> ./install_script_win.ps1

- Compile the main program:
> mkdir build  
> cd build  
> cmake .. -DCMAKE_PREFIX_PATH="\$install_dir" -DCMAKE_GENERATOR_TOOLSET="cuda=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"  
> cmake --build . --target INSTALL --config Release -j  
> cd ../

- Copy the dlls in the Release folder:
> cp ./libs_install/bin/assimp-vc143-mt.dll ./Release/  
> cp ./libs_install/bin/glfw3.dll ./Release/

For laptops having both integrated and discrete gpus, make sure that the discrete gpu will be selected using the Windows graphics settings panel. 

### Installing the python environment

> conda env create -f ./scripts/environment.yml  
> conda activate millimetric_humans

# Running the reconstruction

## MVMannequins Dataset

Refer to the instructions given on the [Millimetric Humans](https://gitlab.inria.fr/projects-morpheo/millimetrichumans) webpage.

## DTU Dataset

Download the DTU preprocessed dataset from Voxurf's project page [here](https://github.com/wutong16/Voxurf?tab=readme-ov-file).
Generate the configuration files with:
> python ./scripts/run_dtu.py ./Release path/to/DTU/

Run the reconstruction in headless mode on all the examples with:
> python ./scripts/run_dtu.py ./Release path/to/DTU -run_ours

Or use the gui to run one reconstruction at a time. You can run the reconstruction then evaluate with:

> python ./scripts/run_dtu.py ./Release path/to/DTU -run_ours -eval_psnr -eval_chamfer -eval_ours -gen_tables

## BlendedMVS Dataset

Download the BMVS preprocessed dataset from neus' project page [here](https://github.com/Totoro97/NeuS?tab=readme-ov-file).
The ground truth meshes can be downloaded from the dataset's project page [here](https://github.com/YoYo000/BlendedMVS).
Alternatively, we repackaged the meshes in a more convenient form (see [here](https://drive.google.com/file/d/1k6TrFiLBp8dWg2E8ur6KbL6R04tNd4Ln/view?usp=sharing)) since the original meshes are separated in multiple parts.
Generate the configuration files with:
> python ./scripts/run_BlendedMVS.py ./Release path/to/BMVS/

Run the reconstruction in headless mode on all the examples with:
> python ./scripts/run_BlendedMVS.py ./Release path/to/BMVS -run_ours

Or use the gui to run one reconstruction at a time. You can run the reconstruction then evaluate with:

> python ./scripts/run_BlendedMVS.py ./Release path/to/BMVS/ -run_ours -eval_psnr -eval_chamfer -eval_ours -gen_tables

## ActorsHQ Dataset

The dataset can be downloaded using the script provided on the project page [here](https://github.com/synthesiaresearch/humanrf), after requesting access tokens.
Here we only use the 1000th frame of each actor. Run the following to prepare a subset of the dataset for our method:

> python ./scripts/run_actorshq.py ./Release path/to/ActorsHQ path/to/ActorsHQ_Subset -prepare_files

Run the reconstruction in headless mode and evaluate on all the examples with:
> python ./scripts/run_actorshq.py ./Release path/to/ActorsHQ path/to/ActorsHQ_Subset -run_ours -eval_psnr -eval_ours -gen_tables

## 4D Human Outfit Dataset

You can request access to the dataset [here](https://kinovis.inria.fr/4dhumanoutfit/).
The following command will extract 3 sequences from the dataset to "/local_path/to/4DHO" and then compute the reconstruction on each frame.

> python ./scripts/run_4dhumanoutfit.py ./Release /path/to/4DHO /local_path/to/4DHO --names-list kim-jea-dance bob-jea-boxe mia-opt-cartwheel

# Headless reconstruction

The python scripts above will compute the reconstructions using the headless program (i.e. no user interface). 
On linux, the headless program uses EGL to create an opengl context so that it works even on server GPUs that are not plugged to a screen (or when running the code through ssh).
 Furthermore, the gpu can be selected using the --gpu flag. On Windows, the context will just be created with a hidden window since EGL is not available. Selecting the GPU is not feasible programmatically so you have to do so in the graphics settings panel. 

# Using the GUI

A graphical user interface is provided for convenience. It is particularly useful to visualize the cameras and to make sure that the reference frame is correctly defined. 
The optimization can be seen in real time which is also useful to quickly finetune hyperparameters.

Using DTU as an example, start by generating the configuration files with:
> python ./scripts/run_dtu.py ./Release path/to/DTU/

Launch the gui program with:
> ./Release/ProbeSDF

Go to the scene folder of your choice (here we use dtu_scan63) and drag and drop the file named "scene_config.txt"
on the "Scene config file" button, then click "Load scene".

![alt text](readme_images/drag_drop.png "drag_drop")

Click "Prepare volume" once, and then "Optimize" to run the reconstruction code.
![alt text](readme_images/reconstruction_gui.png "reconstruction")

Key bindings:

- "C" to show / hide the mesh colors.
- "P" to show / hide a planar cut of the volume.
- "V" to enable / disable volumetric rendering.

Note:
The state of almost all the user interface (sliders, checkboxes, windows) is saved into the "params.txt" file when the program is closed.
These parameters are shared with the headless program so be careful to restore this file after experimenting with the sliders.
The config file and the schedule file of the current scene will also be overwritten when closing the program. 

# Volumetric Renderer

The raw volumetric data will be exported by default, in addition to the colored meshes for each level of detail.

You can visualize the reconstruction afterwards using the volumetric renderer:
> ./Release/VolumetricRenderer

Drag and drop one of the exported files called "vol_0.zip" on the button "Choose Volumetric File". Do the same with the schedule.json file on the button "Choose Schedule File" and click "Load".

![alt text](readme_images/volume_render.png "VolumeRender")

# Mesh simplification and texture extraction

A python script is given (scripts/decimateMesh.py) to simplify and unwrap one or several meshes.
Once the mesh is unwrapped, a texture can be extracted from the volume data instead of per-vertex colors using the TextureExtractor executable.

# Data format

Information about the data format used for the inputs and outputs of ProbeSDF can be found in [Schedule.py](scripts/Schedule.py).

# Python interface

A python interface is provided in [VolumeDataLoader.py](scripts/warp_interface/VolumeDataLoader.py). This interface allows to load the binary data exported by the reconstruction algorithm and interact with via pytorch tensors. Supported operations include:

- Direct access to the underlying data structures, SDF values, features, etc...
- Mesh extraction with marching cubes, mesh exporting.
- Computation of the normal vectors.
- Computation of the spatial features.
- Interpolation of the spherical harmonic probes.
- Spherical harmonic basis evaluation.
- Color prediction with the neural network.
- Volume rendering.
- Slicing of the volume along a user defined axis-aligned plane for convenient visualization.

To use this code, [warp](https://github.com/NVIDIA/warp) must be additionally installed.
Example code is available in [ExampleMain.py](scripts/warp_interface/ExampleMain.py).

Note: A fairly recent version of pytorch (>2.5.1) is needed here with uint64 support.

# Internal dependencies

These libraries are packaged in src/

- glad (OpenGL function loader generator, the generated file is included, not the lib, https://github.com/Dav1dde/glad)
- dirent (c++ file & directory queries, MIT license, https://github.com/tronkko/dirent/tree/master)
- glm (math library, MIT license, https://github.com/g-truc/glm)
- FileWatcher (file change notifications, MIT License, https://github.com/jameswynn/simplefilewatcher)
- GLText (Draw text with OpenGL, Zlib license, https://github.com/vallentin/glText)
- Dear ImGui (c++ gui library, MIT license, https://github.com/ocornut/imgui)
- ImguiFileDialog (file dialogs for imgui, MIT license, https://github.com/aiekick/ImGuiFileDialog)
- Implot (plots for imgui, MIT license, https://github.com/epezent/implot)
- miniply (fast ply reader, MIT license, https://github.com/vilya/miniply)
- cnpy (read & write npy and npz files, MIT license, https://github.com/rogersce/cnpy)
- stb (c image io, MIT license or Public Domain, https://github.com/nothings/stb)
- TinyXML-2 (c++ xml parser, zlib license, https://github.com/leethomason/tinyxml2)
- libMorton (encode/decode morton codes, MIT license, https://github.com/Forceflow/libmorton)
- IconFontCppHeaders (text icons, zlib licence, https://github.com/juliettef/IconFontCppHeaders)
- json (read and write json files, MIT licence, https://github.com/nlohmann/json)
- minizip (read and write zip file, zlib licence, https://github.com/madler/zlib/blob/master/contrib/minizip)
- tinyexr (read and write exr images, 3-clause BSD licence, https://github.com/syoyo/tinyexr)
- tinyply (read and write ply files, 2-clause simplified BSD, https://github.com/ddiakopoulos/tinyply)

# External dependencies

These libraries are downloaded by the installation script:

- GLFW (Cross-platform window management library)
- Assimp (Import / Export to various mesh formats)
- Eigen (Linear algebra)

# Project structure

Most of the GUI is orchestrated from [Sequence.cpp](src/sequence/Sequence.cpp) while the optimization loop is in [DifferentialRendering.cpp](src/sequence/DifferentialRendering.cpp) (in the fonction named step()).
Part of the GPU code in written in cuda (src/sequence/cuda) while the rest is in GLSL shaders (resources/shaders).
The shaders use syntax hacks so that they can be edited with a c++ editor, they are preprocessed into regular glsl at run time.


# Changelog

- 12/11/2025 Added link to fused MLP pytorch bindings
- 16/12/2024 Initial release.
