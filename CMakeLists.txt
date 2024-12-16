cmake_minimum_required(VERSION 3.20.0)

project(MyProject LANGUAGES C CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CUDA_ARCHITECTURES "86")
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD 20)

include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

SET(CMAKE_FIND_LIBRARY_SUFFIXES ".a")
set(ZLIB_USE_STATIC_LIBS "ON")

find_package(glfw3 REQUIRED)
find_package(assimp REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(ZLIB REQUIRED)
#find_package(OpenEXR REQUIRED) # weird bug with msvc, nvcc and openexr, only using rgba8 images so not needed anyway.

get_property(importTargetsAfter DIRECTORY "${CMAKE_SOURCE_DIR}" PROPERTY IMPORTED_TARGETS)
message("${importTargetsAfter}")

message("Current Generator is  \"${CMAKE_GENERATOR}\"")

set(Utils_files
	# glad, to load opengl functions
	src/opengl_loader/glad.c

	# stb, to read and write png, jpeg, hdr files
	src/stb/stb_image.c

	# cnpy, to read and write python .pnz files (numpy serialization)
	src/cnpy/cnpy.cpp

	# Imgui
	src/imgui/imgui_draw.cpp 
	src/imgui/imgui_widgets.cpp 
	src/imgui/imgui_tables.cpp	
	src/imgui/imgui.cpp 
	src/imgui/imgui_impl_glfw.cpp 
	src/imgui/imgui_impl_opengl3.cpp

	# Adds a progress bar widget to imgui
	src/imgui/progress_bar.cpp

	# An extension to Imgui for plots 
	src/implot/implot.cpp
	src/implot/implot_items.cpp

	# An extension to Imgui for file dialogs
	src/ImGuiFileDialog/ImGuiFileDialog.cpp

	src/tinyxml2/tinyxml2.cpp # read and write xml files

	src/GLText/gltext.c # A lib to write simple text with opengl

	# To get notified when a file is modified
    src/FileWatcher/FileWatcher.cpp
	src/FileWatcher/FileWatcherLinux.cpp
	src/FileWatcher/FileWatcherWin32.cpp
	src/FileWatcher/FileWatcherOSX.cpp
    
	src/miniply/miniply.cpp # Fast import of ply files
	src/tinyply/tinyply.cpp # Fast export of ply files
	src/tinyexr/tinyexr.cpp # Load exr files

	# minizip, to read and write zip files
	src/minizip/zip.c
	src/minizip/unzip.c
	src/minizip/ioapi.c
	src/minizip/mztools.c
)

# Basic utilities for opengl objects, input management, image and 3d file loading
set(RenderingBase_files
	src/rendering_base/Camera.cpp
	src/rendering_base/openglObjects.cpp
	src/rendering_base/GUIs.cpp
	src/rendering_base/ModelLoader.cpp
	src/rendering_base/Parameters.cpp
	src/rendering_base/Texture2D.cpp
	src/rendering_base/BindlessTexture2DArray.cpp
	src/rendering_base/BindlessTexture3DArray.cpp
	src/rendering_base/Texture2DArray.cpp
	src/rendering_base/SharedContext.cpp
	src/rendering_base/Introspection.cpp
	src/rendering_base/ShaderLoader.cpp
	src/rendering_base/CudaGLInterop.cpp
)

set(ProbeSDF_files
	src/sequence/Sequence.cpp
	src/sequence/DataManager.cpp
	src/sequence/CPUCommonTypes.cpp
	src/sequence/Backgrounds.cpp
	src/sequence/VisualHull.cpp
	src/sequence/VisualHullDepthmap.cpp
	src/sequence/ReconstructionVolume.cpp
	src/sequence/SparseGrid.cpp
	src/sequence/MarchingCubes.cpp
	src/sequence/DifferentialRendering.cpp
	src/sequence/DownScale.cpp
	src/sequence/SceneReferenceFrame.cpp
	src/sequence/AsyncTextureLoader.cpp
	src/sequence/SequenceLoader.cpp
	src/sequence/Inspection.cpp
	src/sequence/Epoch.cpp
	src/sequence/FileButton.cpp
	src/sequence/VolumetricDataLoader.cpp
	src/sequence/HyperParameterScheduling.cpp

	src/sequence/cuda/MLP_Cuda.cu
	src/sequence/cuda/PrepareCudaData.cpp
	src/sequence/cuda/Convolution.cu
	src/sequence/cuda/Color_Correction.cu
	src/sequence/cuda/VolumeRenderingCuda.cu
	src/sequence/cuda/EnvmapCuda.cu
)

# Main program
add_executable(ProbeSDF
		src/ProbeSDFMain.cpp
	src/sequence/Window.cpp
	${Utils_files} ${RenderingBase_files} ${ProbeSDF_files}
)
target_link_libraries(ProbeSDF glfw ZLIB::ZLIB assimp::assimp)
target_compile_options(ProbeSDF PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
		--use_fast_math
		--ptxas-options=-v
#		-G
#		-g
		>)

#add_definitions(-D_ITERATOR_DEBUG_LEVEL=0)
#set_source_files_properties(src/sequence/cuda/EnvmapCuda.cu PROPERTIES COMPILE_FLAGS "-G -g")
#set_source_files_properties(src/sequence/cuda/MLP_Cuda.cu PROPERTIES COMPILE_FLAGS "-G -g")

# Headless program
add_executable(Headless
		src/HeadlessMain.cpp
		src/sequence/Window.cpp
		${Utils_files} ${RenderingBase_files} ${ProbeSDF_files})
if (UNIX) # EGL is only for linux
	target_link_libraries(Headless -lEGL glfw ZLIB::ZLIB assimp::assimp)
else(UNIX)
	target_link_libraries(Headless glfw ZLIB::ZLIB assimp::assimp)
endif (UNIX)

target_compile_options(Headless PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
		--use_fast_math
		--ptxas-options=-v
		#		-G
		#		-g
		>)

# Volumetric renderer
add_executable(VolumetricRenderer ${Utils_files} ${RenderingBase_files} ${ProbeSDF_files}
		src/VolumetricRendererMain.cpp
		src/volumetric_renderer/VolumetricRenderer.cpp
		src/volumetric_renderer/VolumetricRendererWindow.cpp)
target_link_libraries(VolumetricRenderer glfw ZLIB::ZLIB assimp::assimp)
target_compile_options(VolumetricRenderer PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
		--use_fast_math
		--ptxas-options=-v
		#		-G
		#		-g
		>)

# Texture extractor
add_executable(TextureExtractor ${Utils_files} ${RenderingBase_files} ${ProbeSDF_files}
		src/TextureExtractor.cpp)
target_compile_options(TextureExtractor PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
		--use_fast_math
		--ptxas-options=-v
#				-G
#				-g
		>)
if (UNIX) # EGL is only for linux
	target_link_libraries(TextureExtractor -lEGL glfw ZLIB::ZLIB assimp::assimp)
else (UNIX)
	target_link_libraries(TextureExtractor glfw ZLIB::ZLIB assimp::assimp)
endif (UNIX)

# IMGUI test program
add_executable(IMGUI_test src/imgui/main.cpp src/imgui/imgui_demo.cpp ${Utils_files})
target_link_libraries(IMGUI_test glfw ZLIB::ZLIB ${CMAKE_DL_LIBS})

INSTALL(TARGETS ProbeSDF Headless VolumetricRenderer TextureExtractor IMGUI_test DESTINATION ${MyProject_SOURCE_DIR}/Release)
