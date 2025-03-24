//
// Copyright (C) 2024, Inria
// MORPHEO research group, https://team.inria.fr/morpheo
// All rights reserved.
//
// This software is free for non-commercial, research and evaluation use
// under the terms of the LICENSE.md file.
//
// For inquiries contact briac.toussaint@inria.fr, jean-sebastien.franco@inria.fr
//

#include "Window.h"

#define GLT_IMPORTS
#include "../GLText/gltext.h"

#include "../rendering_base/Camera.h"
#include "../rendering_base/Introspection.h"

#include <math.h>
#include <iostream>
#include <memory>
#include <string>

#include "../imgui/imgui.h"
#include "../imgui/imgui_impl_glfw.h"
#include "../imgui/imgui_impl_opengl3.h"
#include "../ImGuiFileDialog/ImGuiFileDialog.h"

#include "../IconFontCppHeaders/IconsFontAwesome5.h"

#include "../sequence/SceneReferenceFrame.h"
#include "../sequence/CPUCommonTypes.h"
#include "../sequence/SequenceLoader.h"
#include "../sequence/ParamsConfigSubset.h"

#include "../sequence/FileButton.h"
#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#include "cuda/helper_cuda.h"

inline void showAllIconsFontAwesome5() {
	if (ImGui::TreeNode("All icons of IconsFontAwesome5")) {
		static ImGuiTableFlags flags = ImGuiTableFlags_SizingFixedFit
				| ImGuiTableFlags_BordersOuter | ImGuiTableFlags_BordersV
				| ImGuiTableFlags_ContextMenuInBody;

		const int columns = 20;
		const int rows = (int) (icon_values.size() + columns - 1) / columns;
		if (ImGui::BeginTable("tableIconsFontAwesome5", columns, flags)) {
			for (int row = 0; row < rows; row++) {
				ImGui::TableNextRow(0, 30);
				for (int column = 0; column < columns; column++) {
					int n = row * columns + column;
					ImGui::TableSetColumnIndex(column);

					if (n < (int) icon_values.size()) {
						ImGui::Text("%s", icon_values[n]);
						if (ImGui::IsItemHovered()) {
							ImGui::BeginTooltip();
							ImGui::PushTextWrapPos(
									ImGui::GetFontSize() * 35.0f);
							ImGui::Text("%s", icon_names[n]);
							ImGui::PopTextWrapPos();
							ImGui::EndTooltip();
						}
					} else {
						ImGui::Text(" ");
					}

				}
			}
			ImGui::EndTable();
		}

		ImGui::TreePop();
	}
}

using namespace ImGui;

static void error_callback(int error, const char *description) {
	fprintf(stderr, "Error: %s\n", description);
	fflush(stderr);
}

static void myGlDebugCallback(GLenum source,
            GLenum type,
            GLuint id,
            GLenum severity,
            GLsizei length,
            const GLchar *message,
            const void *userParam){

	if(severity == GL_DEBUG_SEVERITY_HIGH || severity == GL_DEBUG_SEVERITY_MEDIUM){
		std::cout <<message <<std::endl;
	}

}

static void glad_callback_custom(const char *name, void *funcptr, int len_args,
		...) {
	GLenum error_code;

	(void) funcptr;
	(void) len_args;

	error_code = glad_glGetError();

	if (error_code != GL_NO_ERROR) {
		std::string type("UNKNOWN");
		if (error_code == GL_INVALID_ENUM) {
			type = "GL_INVALID_ENUM";
		} else if (error_code == GL_INVALID_OPERATION) {
			type = "GL_INVALID_OPERATION";
		} else if (error_code == GL_INVALID_VALUE) {
			type = "GL_INVALID_VALUE";
		} else if (error_code == GL_INVALID_INDEX) {
			type = "GL_INVALID_INDEX";
		} else if (error_code == GL_INVALID_FRAMEBUFFER_OPERATION) {
			type = "GL_INVALID_FRAMEBUFFER_OPERATION";
		} else if (error_code == GL_OUT_OF_MEMORY) {
			type = "GL_OUT_OF_MEMORY";
		} else if(error_code == GL_CONTEXT_LOST){
			type = "GL_CONTEXT_LOST";
		}

		std::cout << "ERROR " << error_code << " in " << name << " (" << type
				<< ")" << std::endl;

		if (error_code == GL_OUT_OF_MEMORY) {
			throw std::string("OpenGL Fatal Error: Out of memory");
		}
	}
}

static void framebuffer_size_callback(GLFWwindow *window, int width,
		int height) {
	glViewport(0, 0, width, height);
}

static double scroll;
static void scroll_callback(GLFWwindow *window, double xoffset,
		double yoffset) {
	scroll = yoffset;
}
static const ImWchar icons_ranges[] = { ICON_MIN_FA, ICON_MAX_FA, 0 };
static const std::vector<const char*> font_names = { "Default",
		"resources/Roboto-Medium.ttf", "resources/DroidSans.ttf",
		"resources/Cousine-Regular.ttf", "resources/Karla-Regular.ttf",
		"resources/ProggyClean.ttf" };





namespace RenderingBase {

Window::Window(std::string title, int MULTISAMPLE_COUNT) :
		w(NULL), MULTISAMPLE_COUNT(MULTISAMPLE_COUNT) {

	/* Initialize the library */
	if (!glfwInit())
		throw "Error while initializing GLFW";

	glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
	glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
	glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_FALSE);
	glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
	glfwWindowHint(GLFW_OPENGL_API, GLFW_TRUE);
	glfwWindowHint(GLFW_SAMPLES, MULTISAMPLE_COUNT);
	glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
	glfwWindowHint(GLFW_FOCUS_ON_SHOW, GLFW_TRUE);

//    glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, GLFW_TRUE);
//    glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, GLFW_FALSE);
//    glfwWindowHint(GLFW_CONTEXT_NO_ERROR, GLFW_TRUE);


	//Generate errors when the context is lost due to a TDR (Timeout Detection and Recovery)
	//instead of crashing the app miserably
	//This typically happens when a draw call takes too long to complete
	glfwWindowHint(GLFW_CONTEXT_ROBUSTNESS, GLFW_LOSE_CONTEXT_ON_RESET);

	/* Create a windowed mode window and its OpenGL context */
	int& width = params.getInt("width", 800);
	int& height = params.getInt("height", 600);
	width = width==0? 800 : width;
	height = height==0? 600 : height;

	w = glfwCreateWindow(width, height, title.c_str(), NULL, NULL);
	if (!w) {
		glfwTerminate();
		throw std::string("Error while creating the window");
	}

	/* Make the window's context current */
	glfwMakeContextCurrent(w);

	/* Load the opengl functions pointers */
	gladLoadGLLoader((GLADloadproc) glfwGetProcAddress);

	std::cout << "Version: " << glGetString(GL_VERSION) << std::endl;
	std::cout << "Vendor: " << glGetString(GL_VENDOR) << std::endl;
	std::cout << "Renderer: " << glGetString(GL_RENDERER) << std::endl;
	std::cout << "GLSL Version: " << glGetString(GL_SHADING_LANGUAGE_VERSION)
			<< std::endl;

	isNVIDIA = std::string((const char*)glGetString(GL_VENDOR)).starts_with("NVIDIA");

	glfwSetErrorCallback(error_callback);
	glfwSetFramebufferSizeCallback(w, framebuffer_size_callback);
	glfwSetScrollCallback(w, scroll_callback);

	glEnable(GL_MULTISAMPLE);
	glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);

	glad_set_post_callback(glad_callback_custom);
	glDebugMessageCallback(myGlDebugCallback, nullptr);

	guis = std::make_unique<GUIs>();
	guis->init_IMGUI(w);
	reloadFonts();

	setTitle();
	if (params.getBool("Fullscreen")) {
		toogleFullscreen(params.getBool("Fullscreen"));
	}

	toogleVsync(params.getBool("Vsync"));

	ImGuiFileDialog::Instance()->SetExtentionInfos(".xml", ImVec4(0, 1, 0, 0.9),
	ICON_FA_FILE);
	ImGuiFileDialog::Instance()->SetExtentionInfos(".png,.jpg",
			ImVec4(0, 1, 1, 0.9), ICON_FA_FILE_IMAGE);

	// Initialize glText
	gltInit();


}

Window::~Window() {
	//delete before glfw is terminated
	sequence = nullptr;
	shaderLoader = nullptr;
//	reconstruction = nullptr;

	guis = nullptr;

	gltTerminate();
	glfwTerminate();
}

void Window::reloadFonts() {
	params.getBool("ReloadFonts") = false;

	ImGuiIO &io = ImGui::GetIO();
	io.Fonts->Clear();

	int fontIndex = params.getInt("FontIndex");
	float fontSize = params.getInt("FontSize");
	if (fontIndex == 0) {
		fontSize = 13.0f;
		io.Fonts->AddFontDefault();
	} else {
		io.Fonts->AddFontFromFileTTF(font_names[fontIndex], fontSize);
	}

	// merge in icons from Font Awesome
	ImFontConfig font_config;
	font_config.PixelSnapH = true;
	font_config.MergeMode = true;
	io.Fonts->AddFontFromFileTTF("resources/" FONT_ICON_FILE_NAME_FAS, fontSize,
			&font_config, icons_ranges);
	io.Fonts->Build();
	ImGui_ImplOpenGL3_DestroyDeviceObjects();

}

void Window::setTitle() {
	std::string title = "ProbeSDF";
	glfwSetWindowTitle(w, title.c_str());

}

void Window::toogleFullscreen(bool fullScreen) {
	GLFWmonitor *monitor = glfwGetPrimaryMonitor();
	const GLFWvidmode *mode = glfwGetVideoMode(monitor);

	if (fullScreen) {
		glfwSetWindowMonitor(w, monitor, 0, 0, mode->width, mode->height,
				mode->refreshRate);
	} else {
		glfwSetWindowMonitor(w, nullptr, 0, 0, params.getInt("width"),
				params.getInt("height"), mode->refreshRate);
	}

	toogleVsync(params.getBool("Vsync"));
}

void Window::toogleVsync(bool vsync){
	glfwSwapInterval(vsync);
}


/**
 * returns the menu bar dimensions
 */
ImVec2 Window::ShowMainMenuBar(bool &quit) {

	ImVec2 menuBarSize = ImVec2(0, 0);

//	ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(2, 8));
	ImGui::PushStyleVar(ImGuiStyleVar_ItemInnerSpacing, ImVec2(8, 8));

	if (ImGui::BeginMainMenuBar()) {
		menuBarSize = ImGui::GetWindowSize();

		if (ImGui::BeginMenu(ICON_FA_FILE " File")) {
//			ImVec2 buttonSize =  ImVec2(ImGui::GetContentRegionAvailWidth(), ImGui::GetTextLineHeight()*1.5f);

			quit = ImGui::MenuItem("Quit", "");
			ImGui::EndMenu();
		}
		if (ImGui::BeginMenu("Options")) {
			ImVec2 buttonSize =  ImVec2(ImGui::GetContentRegionAvailWidth(), ImGui::GetTextLineHeight()*1.5f);
			if (ImGui::Checkbox("Fullscreen", &params.getBool("Fullscreen"))) {
				toogleFullscreen(params.getBool("Fullscreen"));
			}
			ImGui::SameLine();
			if (ImGui::Checkbox("Vsync", &params.getBool("Vsync"))) {
				toogleVsync(params.getBool("Vsync"));
			}
            ImGui::SameLine();
            ImGui::ColorEdit3("glClear Color", &params.getVec4("glClearColor").x, ImGuiColorEditFlags_NoInputs);


			ImGui::Checkbox("Auto Load Backgrounds", &params.getBool("AutoLoadBackgrounds"));
			HelpMarker("The backgrounds will be loaded on startup");
			ImGui::Checkbox("Spare VRAM", &params.getBool("SpareVRAM"));
			HelpMarker(
					"All unused resources will be deleted in an attempt to spare VRAM as much as possible.\n"
				    "This includes:\n"
					"-Background and training images\n"
					"-Previous levels of details");

			params.getBool("ReloadFonts") |= ImGui::Combo("Font",
					&params.getInt("FontIndex"), font_names.data(),
					font_names.size(), font_names.size());
			if (params.getInt("FontIndex") != 0) {
				int& size = params.getInt("FontSize");
				ImGui::SliderInt("Font size", &size, 13,
						25);
				size = std::min(std::max(size, 13), 25);
				params.getBool("ReloadFonts") |= ImGui::IsItemDeactivated();
			}
			ImGui::Checkbox("Auto Save", &params.getBool("AutoSave"));
			HelpMarker("Any changes to the parameters will be saved on close, overwriting the scene config file");

			if(ImGui::Button("Save Params", buttonSize)){
				params.save();
			}
			if(ImGui::Button("Reset Params", buttonSize)){
				params.discard();
			}

			ImGui::EndMenu();
		}
		if (ImGui::BeginMenu("Memory usage")) {

			if(sequence){
				sequence->memUsage(true);
			}

			ImGui::EndMenu();
		}else if(sequence){
			sequence->memUsage(false);
		}

		SceneReferenceFrame::updateMainMenu();

		RenderingBase::Introspection::inspectObjects();

		ImGui::EndMainMenuBar();
	}

	ImGui::PopStyleVar();

	return menuBarSize;
}

void Window::mainloop(int argc, char* argv[]) {
	SharedContext sharedContext(w, EGL_Data{});
	shaderLoader = std::make_unique<RenderingBase::ShaderLoader>("resources/shaders", "ProbeSDF");
	glfwSetDropCallback(w, FileButton::drop_callback);

    uint gl_device_count;
    int gl_device_id;
    checkCudaErrors(cudaGLGetDevices(&gl_device_count,&gl_device_id,1,cudaGLDeviceListAll));
    int cuda_device_id = gl_device_id;
    checkCudaErrors(cudaSetDevice(cuda_device_id));

    cudaDeviceProp props;
    checkCudaErrors(cudaGetDeviceProperties(&props,gl_device_id));
    printf("GL   : %-24s (%2d)\n",props.name,props.multiProcessorCount);
    checkCudaErrors(cudaGetDeviceProperties(&props,cuda_device_id));
    printf("CUDA : %-24s (%2d)\n",props.name,props.multiProcessorCount);


    params.overwriteSubset(argc, argv);
	params.getBool("ShouldQuit") = false;

	if(params.getBool("AutoLoad")){
		params.loadSubset(params.getString("SceneConfigPath"), params_config_subset);

		SequenceInfo info = SequenceLoader::load(
				params.getString("SceneConfigFile"),
				params.getString("SequenceFile"),
                params.getString("CalibrationFile"),
                params.getString("ScheduleFile"), params);
		sequence = std::make_unique<Sequence>(info, sharedContext);
		sharedContext.waitForAll();
	}

	{
		int64_t v;
		glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &v);
		std::cout <<"GL_MAX_SHADER_STORAGE_BLOCK_SIZE: " <<v <<std::endl;
		glGetInteger64v(GL_MAX_UNIFORM_BLOCK_SIZE, &v);
		std::cout <<"GL_MAX_UNIFORM_BLOCK_SIZE: " <<v <<std::endl;
		glGetInteger64v(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, &v);
		std::cout <<"GL_MAX_COMPUTE_SHARED_MEMORY_SIZE: " <<v <<std::endl;
		glGetInteger64v(GL_MAX_3D_TEXTURE_SIZE, &v);
		std::cout <<"GL_MAX_3D_TEXTURE_SIZE: " <<v <<std::endl;
		glGetInteger64v(GL_MAX_ARRAY_TEXTURE_LAYERS, &v);
		std::cout <<"GL_MAX_ARRAY_TEXTURE_LAYERS: " <<v <<std::endl;
		glGetInteger64v(GL_MAX_CUBE_MAP_TEXTURE_SIZE, &v);
		std::cout <<"GL_MAX_CUBE_MAP_TEXTURE_SIZE: " <<v <<std::endl;
		glGetInteger64v(GL_MAX_TEXTURE_SIZE, &v);
		std::cout <<"GL_MAX_TEXTURE_SIZE: " <<v <<std::endl;
		glGetInteger64v(GL_MAX_SPARSE_3D_TEXTURE_SIZE_ARB, &v);
		std::cout <<"GL_MAX_SPARSE_3D_TEXTURE_SIZE_ARB: " <<v <<std::endl;
		glGetInteger64v(GL_MAX_SPARSE_ARRAY_TEXTURE_LAYERS_ARB, &v);
		std::cout <<"GL_MAX_SPARSE_ARRAY_TEXTURE_LAYERS_ARB: " <<v <<std::endl;
		glGetIntegerui64vNV(GL_MAX_SHADER_BUFFER_ADDRESS_NV, (uint64_t*)&v);
		std::cout <<"GL_MAX_SHADER_BUFFER_ADDRESS_NV: " <<v <<std::endl;
		glGetInteger64v(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, &v);
		std::cout <<"GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS: " <<v <<std::endl;


		glGetInteger64v(GL_WARP_SIZE_NV, &v);
		std::cout <<"GL_WARP_SIZE_NV: " <<v <<std::endl;
		glGetInteger64v(GL_WARPS_PER_SM_NV, &v);
		std::cout <<"GL_WARPS_PER_SM_NV: " <<v <<std::endl;
		glGetInteger64v(GL_SM_COUNT_NV, &v);
		std::cout <<"GL_SM_COUNT_NV: " <<v <<std::endl;

		std::cout <<"Uniform structs: " <<std::endl;
		std::cout <<"SparseGridUniforms: " <<sizeof(SparseGridGPU) <<std::endl;
		std::cout <<"SceneUniforms: " <<sizeof(SceneUniforms) <<std::endl;
		std::cout <<"CameraData: " <<sizeof(CameraData) <<std::endl;
		std::cout <<"LevelOfDetail[" <<MAX_LODS <<"]: " <<sizeof(LevelOfDetail)*MAX_LODS <<std::endl;
		std::cout <<"VisualHullData: " <<sizeof(VisualHullData) <<std::endl;
	}

	Camera camera;
	camera.getCameraPos() = glm::vec3(0, 0, 2);

	bool guisHovered = false;
	bool& quit = params.getBool("ShouldQuit");


	while (!glfwWindowShouldClose(this->w) && !quit) {
		shaderLoader->update();

		if (params.getBool("ReloadFonts")) {
			reloadFonts();
		}


		// Start the Dear ImGui frame
		ImGui_ImplOpenGL3_NewFrame();
		ImGui_ImplGlfw_NewFrame();
		ImGui::NewFrame();

		int width, height;
		glfwGetWindowSize(w, &width, &height);
		if (!params.getBool("Fullscreen")) {
			params.getInt("width") = width;
			params.getInt("height") = height;
		}

		glfwGetFramebufferSize(w, &width, &height);

		ImVec2 menuBarSize = ShowMainMenuBar(quit);
		guis->StartWindow(isNVIDIA, menuBarSize, ImVec2(width, height));
//		glViewport(freeViewportArea.x, freeViewportArea.y, freeViewportArea.z, freeViewportArea.w);

		//float time = glfwGetTime();

		camera.updateView(w, guisHovered, scroll);
		camera.setMenubarSize(menuBarSize);

//		showAllIconsFontAwesome5();

		FileButton::OpenDialog();
//		if (!sequence && !reconstruction) {
		if (!sequence) {
			// Find the calibration file
			HelpMarker("Drop scene_config.txt here", false);
			ImGui::SameLine();
			if(FileButton::fileButton(params, " Scene config file", "ChooseSceneConfigFile", ".txt", "SceneConfigFile")){
				this->params.loadSubset(params.getString("SceneConfigFile"), params_config_subset);
			}
			ImGui::Separator();
			FileButton::fileButton(params, " Calibration file", "ChooseCalibrationFile", ".xml", "CalibrationFile");
			FileButton::fileButton(params, " Sequence file", "ChooseSequenceFile", ".xml", "SequenceFile");
            FileButton::fileButton(params, " Schedule file", "ChooseScheduleFile", ".json", "ScheduleFile");
			if(params.getBool("UseBackgrounds")){
				FileButton::fileButton(params, " Backgrounds folder", "ChooseBackgroundFolders", nullptr, "BackgroundsDir");
			}

			FileButton::fileButton(params, " Export folder", "ChooseExportFolder", nullptr, "ExportDir");

			static bool clearShaderCache = false;

            HelpMarker("Click this to load the images once the scene config file has been loaded\n"
                       "and all the options have been configured.", false);
            ImGui::SameLine();
			if (params.getString("CalibrationFile") != ""
					&& params.getString("SequenceFile") != ""
					&& ImGui::Button("Load Scene")) {

				SequenceInfo info = SequenceLoader::load(
						params.getString("SceneConfigFile"),
						params.getString("SequenceFile"),
                        params.getString("CalibrationFile"),
                        params.getString("ScheduleFile"), params);

				if(clearShaderCache){
					shaderLoader->deleteCache();
				}

				sequence = std::make_unique<Sequence>(info, sharedContext);
				sharedContext.waitForAll();
			}

			ImGui::SameLine();
			ImGui::Checkbox("Clear Shader Cache", &clearShaderCache);
            HelpMarker("The OpenGL shaders (compute and graphic) are cached by default for faster initialization since compile times can take a few seconds."
                       "Check this to clear the cache on initialization, or delete the folder named shaderCache manually."
                       "It's a good idea to clear the cache after a git pull"
                       "to avoid spurious crashes due to changes in the shaders not always being detected."
                       "Yes, its a bug.");
			ImGui::Separator();

			ImGui::SliderInt("Image pyramid levels", &params.getInt("imagePyramidLevels"), 1, MAX_LODS);
            HelpMarker("The images are successively downscaled to form a pyramid of images."
                       "The scene is reconstructed by starting with low resolution images"
                       "and progressively supervised with higher resolution images until the base level is reached.");
            if(!params.getBool("Window#SkipVisualHull")){
    			ImGui::SliderInt("Pyramid level for segmentation", &params.getInt("segmentationPyramidLevel"), 0, params.getInt("imagePyramidLevels")-1);
                if(params.getInt("segmentationPyramidLevel") > params.getInt("imagePyramidLevels")-1){
                    params.getInt("segmentationPyramidLevel") = params.getInt("imagePyramidLevels")-1;
                }
                HelpMarker("If background images are provided,"
                           "the input images are segmented into foreground/background components based on pixelwise differences with the background images."
                           "This segmentation is carried out at a given level in the image pyramid to reduce the influence of sensor noise.");
            }

            auto& MLP_SURFACE_FEATURES = params.getInt("Window#MLP_SURFACE_FEATURES");
            ImGui::SliderInt("MLP Surface Features", &MLP_SURFACE_FEATURES, 1, 12);
            MLP_SURFACE_FEATURES = clamp(MLP_SURFACE_FEATURES, 1, 12);
            HelpMarker("Number of surface features."
                       "These are factorized into three orthogonal 16x16 planes in each coarse tile.");

            auto& MLP_ANGULAR_FEATURES = params.getInt("Window#MLP_ANGULAR_FEATURES");
            ImGui::SliderInt("MLP Angular Features", &MLP_ANGULAR_FEATURES, 1, 12);
            MLP_ANGULAR_FEATURES = clamp(MLP_ANGULAR_FEATURES, 1, 12);
            HelpMarker("Number of angular features."
                       "These are stored in the corners of the coarse tiles.");

            auto& ANGULAR_FEATURES_SH_ORDER = params.getInt("Window#ANGULAR_FEATURES_SH_ORDER");
            ImGui::SliderInt("Angular Features SH Order", &ANGULAR_FEATURES_SH_ORDER, 1, 4);
            ANGULAR_FEATURES_SH_ORDER = clamp(ANGULAR_FEATURES_SH_ORDER, 1, 4);
            HelpMarker("Each angular feature is obtained by evaluating a spherical harmonic (SH) basis "
                       "in the direction of the reflected vector. "
                       "An SH basis has N^2 coefficients with N being the order. "
                       "For instance, a fourth-order SH basis has 16 coefficients.");

            ImGui::Checkbox("Envmap", &params.getBool("Envmap#OptimizeEnvmap"));
            HelpMarker("Optimize a set of 6 frustums encoding the environment around the main scene."
                       "This can be used as a workaround in case backgrounds and masks are not available, or are not of sufficient quality."
                       "The visual hull initialization must also be skipped."
                       "The scene bounding box need not be cubic."
                       "Each frustum will have a size ratio derived from the scene's bounding box.");
            if(params.getBool("Envmap#OptimizeEnvmap")){
                ImGui::Separator();
                ImGui::SliderInt("Envmap depth voxels", &params.getInt("Envmap#DepthVoxels"), 1, 128);
                HelpMarker("Number of voxels along the depth direction at the lowest level of detail.");
                ImGui::SliderInt("Envmap SH Order", &params.getInt("Envmap#SHOrder"), 1, 4);
                HelpMarker("A spherical harmonic (SH) basis is trained for each 16^3 voxel tile corner to account for the presence of reflections in the environment."
                           "An SH basis has N^2 coefficients with N being the order."
                           "Note that this value is separate from the one used for the angular features of the main scene.");
                ImGui::SliderFloat("Envmap far plane", &params.getFloat("Envmap#FarPlane"), 1.0f, 100.0f);
                HelpMarker("Far plane, corresponds to the max length of the envmap frustums."
                           "The near planes correspond to the scene's bounding box.");
                ImGui::SliderFloat("Envmap resolution factor", &params.getFloat("Envmap#ResolutionFactor"), 0.1f, 1.0f);
                HelpMarker("The initial resolution of the envmap will be derived from the XYZ resolution of the volume,"
                           " multiplied by this value.");
                ImGui::Separator();
            }


            ImGui::Checkbox("Ablate Fresnel term", &params.getBool("DifferentialRendering#IgnoreFresnelTerm"));
            HelpMarker("Disable the Fresnel term "
                       "(the embedding of the angle of incidence given to the neural network)");

            ImGui::Checkbox("Color Correction", &params.getBool("DifferentialRendering#OptimizeColorCorrection"));
            HelpMarker("Train per camera and per channel color correction curves. "
                       "This is necessary since the pictures tend to be taken with different exposure levels, "
                       "or may even be taken with different cameras.");

            ImGui::Checkbox("Per camera latent code", &params.getBool("DifferentialRendering#OptimizePerCamLatentCode"));
            HelpMarker("Train a small per-camera latent code. "
                       "Useful when the scene contains non-physical changes in appearance.");

            ImGui::Checkbox("Optimize within Light Spots", &params.getBool("DifferentialRendering#OptimizeWithinLightSpots"));
            HelpMarker("A list of circular regions can be specified in the calibration file to hide part of an image."
                       "For instance, to hide blooming effects due to intense light sources being in the field of view."
                       "The light spots in the calibration file won't be taken into account if this is true.");

            ImGui::Checkbox("Remove voxels outside field of view", &params.getBool("DifferentialRendering#RemoveOutsideFOV"));
            HelpMarker("Voxels outside of the field of view of the cameras won't be created."
                       "Use this if you know the object is fully encompassed in the field of view of all the cameras.");

            ImGui::Checkbox("Use Backgrounds", &params.getBool("UseBackgrounds"));
            HelpMarker("Supplying background images is the preferred way to separate the main object / person to be reconstructed from the surrounding scene."
                       "Background images can be obtained very easily when using a multi-camera setup by taking a picture"
                       "from the exact same viewpoints when the object to reconstruct is not present."
                       "Make sure that the lighting, the camera poses and the rest of the scene stay consistent."
                       "If all these conditions are met, the main object will be automatically segmented from the background during the reconstruction,"
                       "with a greater accuracy than what can typically be achieved with binary masks."
                       "Background images can similarly be obtained with a turntable and a single, fixed camera.");

            ImGui::Checkbox("Train Background Shadow Maps", &params.getBool("TrainBackgroundShadowMaps"));
            HelpMarker("Background and foreground images may slightly differ due to shadows. "
                       "This option enables to train where the shadows are as low resolution 2D maps. ");

            ImGui::Checkbox("Use Masks", &params.getBool("UseMasks"));
            HelpMarker("Use masks to explicitly remove unwanted parts of the images when background images are not available."
                       "Masks can be created manually (although it's particularly tedious) or by using an automatic segmentation tool to isolate the object of interest (not very accurate)."
                       "Inaccurate masks will greatly impact the quality the reconstruction, especially during the later stages of the reconstruction when the voxels become smaller."
                       "As much as possible, the masks should ideally be pixel accurate and consistent accross the viewpoints."
                       "Any deviation from this will impact the quality of the reconstruction."
                       "In case neither backgrounds nor masks are available, an environment map (the Envmap checkbox) can be optimized as a workaround.");

            ImGui::Checkbox("Skip Visual Hull", &params.getBool("Window#SkipVisualHull"));
            HelpMarker("If masks or backgrounds are given, a coarse segmentation can be computed which is then used to build a visual hull.\n"
                       "The visual hull is a convenient initialization of the volume that takes into account the general shape and position of the object.\n"
                       "Use this to skip the computation of the visual hull entirely and initialize the volume with an ellipsoid instead.");

            ImGui::Checkbox("Unreliable visual hull mode", &params.getBool("DifferentialRendering#UnreliableVisualHullMode"));
            HelpMarker("Use this if the visual hull initialization should be used but can't be trusted due to too few cameras."
                       "All voxels will be instantiated and a regularization is applied so that the surface of the object doesn't stick to the sides of the bounding box."
                       "Otherwise, only the voxels close to the visual hull will be allocated.");

            ImGui::Checkbox("Remove Ground", &params.getBool("ReconstructionVolume#RemoveGround"));
            HelpMarker("Cuts the extracted mesh based on a user-defined height."
                       "This can be helpful to remove shadows reconstructed near the ground.");
            if(params.getBool("ReconstructionVolume#RemoveGround")){
                ImGui::SliderFloat("Ground Height", &params.getFloat("ReconstructionVolume#GroundHeight"), -2.0f, 2.0f, "%.3f");
            }

            ImGui::Separator();

            ImGui::Checkbox("Export meshes", &params.getBool("Window#ExportMeshes"));
            HelpMarker("Meshes extracted with marching cubes will be saved with the ply format in binary mode.");
            ImGui::SameLine();
            ImGui::Checkbox("Export Volumetric Data", &params.getBool("Window#ExportVolumetricData"));
            HelpMarker("The trained volumetric representation will be written as it is so that it can be rendered again afterward using the VolumetricRender.");
            ImGui::SameLine();
            ImGui::Checkbox("Export Renders", &params.getBool("Window#ExportRenders"));
            HelpMarker("Export renderings of the volume from the test cameras' viewpoints. Useful for evaluation.");

            /* Render here */
            const vec4 clearCol = params.getVec4("glClearColor");
			glClearColor(clearCol.x, clearCol.y, clearCol.z, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		} else if(sequence) {
			ImVec2 buttonSize =  ImVec2(ImGui::GetContentRegionAvailWidth(), ImGui::GetTextLineHeight()*1.5f);
			if (ImGui::Button("Close sequence", buttonSize)) {
				sequence = nullptr;
				if(params.getBool("AutoSave")){
					params.saveSubset(params.getString("SceneConfigFile"), params_config_subset);
				}
			}else{
				/* Render here */
                const vec4 clearCol = params.getVec4("glClearColor");
                glClearColor(clearCol.x, clearCol.y, clearCol.z, 0.0f);
				glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

				sequence->updateUI(camera);

				sequence->render(camera);

			}
		}
		FileButton::resetDroppedFiles();

		ImGui::Separator();

		scroll = 0;

		GLenum status = glGetGraphicsResetStatus();
		if (status != GL_NO_ERROR) {
			std::cerr << "The context has been reset: ";
			if (status == GL_GUILTY_CONTEXT_RESET) {
				std::cerr << "The app has been found guilty." << std::endl;
			} else if (status == GL_INNOCENT_CONTEXT_RESET) {
				std::cerr << "The app has been found innocent." << std::endl;
			} else if (status == GL_UNKNOWN_CONTEXT_RESET) {
				std::cerr << "The cause of the reset is unknown." << std::endl;
			}
			fflush(stderr);
			throw std::string(
					"OpenGL Fatal Error: A context reset has been detected, recovery is impossible.")
					+ std::string(
							"\nThis situation typically arises when a computation takes too long (more than a few seconds).");
		}

		const bool windowHovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_AnyWindow);

		glViewport(0, 0, width, height); // reset the viewport

		// Rendering GUIs
		guisHovered = guis->EndWindow();
		ImGui::Render();
		ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());


		/* Swap front and back buffers */
		glfwSwapBuffers(this->w);

		/* Poll for and process events */
		glfwPollEvents();

		if(windowHovered){
			scroll = 0;
		}

	}

	if(params.getBool("AutoSave")){
		params.getBool("AutoLoad") = false;
		params.getBool("Sequence#AutoEval") = false;
		params.getBool("AutoQuit") = false;
		params.getBool("ShouldQuit") = false;
		if(sequence){
			sequence = nullptr;
			params.saveSubset(params.getString("SceneConfigFile"), params_config_subset);
		}
		params.save();
	}

}

}
