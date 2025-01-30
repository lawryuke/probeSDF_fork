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

#include "VolumetricRendererWindow.h"

#define GLT_IMPORTS
#include "../GLText/gltext.h"

#include "../rendering_base/Camera.h"

#include "VolumetricRenderer.h"
#include "../sequence/SequenceLoader.h"
#include "../sequence/SceneReferenceFrame.h"

#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <filesystem>

#include "../imgui/imgui.h"
#include "../imgui/imgui_impl_glfw.h"
#include "../imgui/imgui_impl_opengl3.h"
#include "../ImGuiFileDialog/ImGuiFileDialog.h"

#include "../IconFontCppHeaders/IconsFontAwesome5.h"

#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#include "../sequence/cuda/helper_cuda.h"

using namespace ImGui;

static void error_callback(int error, const char *description) {
	fprintf(stderr, "Error: %s\n", description);
	fflush(stderr);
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

VolumetricRendererWindow::VolumetricRendererWindow(std::string title, int MULTISAMPLE_COUNT) :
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

	//Generate errors when the context is lost due to a TDR (Timeout Detection and Recovery)
	//instead of crashing the app miserably
	//This typically happens when a draw call takes too long to complete
	std::cout <<"Window hint: GLFW_LOSE_CONTEXT_ON_RESET" <<std::endl;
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

	glfwSwapInterval(1);

	glEnable(GL_MULTISAMPLE);

	glad_set_post_callback(glad_callback_custom);

    guis = std::make_unique<RenderingBase::GUIs>();
	guis->init_IMGUI(w);
	reloadFonts();

	setTitle();
	if (params.getBool("Fullscreen")) {
		toogleFullscreen(params.getBool("Fullscreen"), 0);
	}

	ImGuiFileDialog::Instance()->SetExtentionInfos(".xml", ImVec4(0, 1, 0, 0.9f),
	ICON_FA_FILE);
	ImGuiFileDialog::Instance()->SetExtentionInfos(".png,.jpg",
			ImVec4(0, 1, 1, 0.9f), ICON_FA_FILE_IMAGE);

	// Initialize glText
	gltInit();

}

VolumetricRendererWindow::~VolumetricRendererWindow() {

    guis = nullptr;

	gltTerminate();
	glfwTerminate();
}

void VolumetricRendererWindow::reloadFonts() {
	params.getBool("ReloadFonts") = false;

	ImGuiIO &io = ImGui::GetIO();
	io.Fonts->Clear();

	int fontIndex = params.getInt("FontIndex");
	float fontSize = (float)params.getInt("FontSize");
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

void VolumetricRendererWindow::setTitle() {
	std::string title = "Volumetric Renderer";
	glfwSetWindowTitle(w, title.c_str());

}

void VolumetricRendererWindow::toogleFullscreen(bool fullScreen, int selectedMonitor) {
    int monitorsCount;
    GLFWmonitor **monitors = glfwGetMonitors(&monitorsCount);

	GLFWmonitor *monitor = monitors[selectedMonitor];
	const GLFWvidmode *mode = glfwGetVideoMode(monitor);

	if (fullScreen) {
		glfwSetWindowMonitor(w, monitor, 0, 0, mode->width, mode->height,
				mode->refreshRate);
	} else {
		glfwSetWindowMonitor(w, nullptr, 0, 0, params.getInt("width"),
				params.getInt("height"), mode->refreshRate);
	}
	glfwSwapInterval(params.getBool("Vsync"));

}

void VolumetricRendererWindow::OpenDialog() {

	std::function<void(std::string, std::string)> default_action = [this](std::string paramsKey, std::string path){
		params.getString(paramsKey) = path;
	};

	auto dialog = [this](std::string dlgKey, std::string paramsKey, std::function<void(std::string, std::string)> action){
		if (ImGuiFileDialog::Instance()->Display(dlgKey)) {
			if (ImGuiFileDialog::Instance()->IsOk()) {
				std::string filePathName =
						ImGuiFileDialog::Instance()->GetFilePathName();
				std::string filePath =
						ImGuiFileDialog::Instance()->GetCurrentPath();
				action(paramsKey, filePathName);
				params.getString("FileSearchDir") = filePath;
			}

			ImGuiFileDialog::Instance()->Close();
		}
	};

	dialog("ChooseVolumetricDirDlgKey", "VolumetricDir", default_action);

}

ImVec2 VolumetricRendererWindow::ShowMainMenuBar(bool &quit) {
	ImVec2 menuBarSize = ImVec2(0, 0);

	ImGui::PushStyleVar(ImGuiStyleVar_ItemInnerSpacing, ImVec2(8, 8));

	if (ImGui::BeginMainMenuBar()) {
		menuBarSize = ImGui::GetWindowSize();

		if (ImGui::BeginMenu(ICON_FA_FILE " File")) {
			quit = ImGui::MenuItem("Quit", "");
			ImGui::EndMenu();
		}
		if (ImGui::BeginMenu("Options")) {
			ImVec2 buttonSize =  ImVec2(ImGui::GetContentRegionAvailWidth(), ImGui::GetTextLineHeight()*1.5f);

            static int selectedMonitor = 0;
            int monitorsCount;
            GLFWmonitor **monitors = glfwGetMonitors(&monitorsCount);
            for(int i=0; i<monitorsCount; i++){
                ImGui::PushID(123+i);
                const GLFWvidmode* mode = glfwGetVideoMode(monitors[i]);
                std::string label = string_format("Monitor %d x %d ", mode->width, mode->height);
                ImGui::RadioButton(label.c_str(), &selectedMonitor, i);
                ImGui::PopID();
            }

            if (ImGui::Checkbox("Fullscreen", &params.getBool("Fullscreen"))) {
				toogleFullscreen(params.getBool("Fullscreen"), selectedMonitor);
			}
			ImGui::SameLine();
			if (ImGui::Checkbox("Vsync", &params.getBool("Vsync"))) {
				glfwSwapInterval(params.getBool("Vsync"));
			}
            ImGui::SameLine();
            ImGui::ColorEdit3("glClear Color", &params.getVec4("glClearColor").x, ImGuiColorEditFlags_NoInputs);

            params.getBool("ReloadFonts") |= ImGui::Combo("Font",
					&params.getInt("FontIndex"), font_names.data(),
                              (int)font_names.size(),
                  (int)font_names.size());
			if (params.getInt("FontIndex") != 0) {
				int& size = params.getInt("FontSize");
				ImGui::SliderInt("Font size", &size, 13,
						25);
				size = std::min(std::max(size, 13), 25);
				params.getBool("ReloadFonts") |= ImGui::IsItemDeactivated();
			}

			if(ImGui::Button("Save Params", buttonSize)){
				params.save();
			}
			if(ImGui::Button("Reset Params", buttonSize)){
				params.discard();
			}
			ImGui::EndMenu();
		}

        RenderingBase::Introspection::inspectObjects();
//        SceneReferenceFrame::updateMainMenu();

        ImGui::EndMainMenuBar();
	}

	ImGui::PopStyleVar();
	return menuBarSize;
}

static bool filesDropped = false;
static std::vector<std::string> droppedFiles;
void drop_callback(GLFWwindow* window, int count, const char** paths) {
	droppedFiles.clear();
	for (int i = 0;  i < count;  i++){
		std::string p = std::filesystem::path(paths[i]).generic_string();
		std::cout <<"Dropped file: " <<p <<std::endl;
		droppedFiles.push_back(p);
	}
	if(count > 0){
		filesDropped = true;
	}
}

void VolumetricRendererWindow::mainloop(int argc, char* argv[]) {
	SharedContext sharedContext(w, EGL_Data{});
	RenderingBase::ShaderLoader shaderLoader("resources/shaders", "VolumetricRenderer");
	glfwSetDropCallback(w, drop_callback);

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

	VolumetricRenderer volRenderer = VolumetricRenderer(sharedContext);

	params.overwriteSubset(argc, argv);
	params.getBool("ShouldQuit") = false;

	RenderingBase::Camera camera;
	camera.getCameraPos() = glm::vec3(0, 0, 2);


	bool guisHovered = false;
	bool& quit = params.getBool("ShouldQuit");
	while (!glfwWindowShouldClose(this->w) && !quit) {
		shaderLoader.update();

		if (params.getBool("ReloadFonts")) {
			reloadFonts();
		}

		// Start the Dear ImGui frame
		ImGui_ImplOpenGL3_NewFrame();
		ImGui_ImplGlfw_NewFrame();
		ImGui::NewFrame();

		int width, height;
		glfwGetWindowSize(w, &width, &height);

		ImVec2 menuBarSize = ShowMainMenuBar(quit);
		guis->StartWindow(isNVIDIA, menuBarSize, ImVec2((float)width, (float)height));

		if (!params.getBool("Fullscreen")) {
			params.getInt("width") = width;
			params.getInt("height") = height;
		}
		glfwGetFramebufferSize(w, &width, &height);

		const auto& fileButton = [this](
				const std::string& buttonName,
				const std::string& keyName,
				const std::string& types,
				const std::string& paramName){
			if (ImGui::Button((ICON_FA_FOLDER_OPEN " " + buttonName).c_str())) {
				ImGuiFileDialog::Instance()->OpenDialog(
						(keyName+"DlgKey").c_str(),
						(ICON_FA_FOLDER_OPEN " " + buttonName).c_str(), types.c_str(),
						params.getString("FileSearchDir", ".").c_str(), "");
			}
			if(ImGui::IsItemHovered() && filesDropped){
				params.getString(paramName) = droppedFiles.at(0);
			}
			ImGui::SameLine();
			ImGui::TextColored(ImVec4(0,1,0,1), "%s", params.getString(paramName).c_str());
		};

        fileButton("Choose Volumetric File", "ChooseVolumetricFile", "", "VolumetricFile");
        fileButton("Choose Schedule File", "ChooseScheduleFile", "", "ScheduleFile");


		filesDropped = false;

		if(ImGui::Button("Load")){
            const std::string filename = std::filesystem::path(params.getString("VolumetricFile")).filename().string();
            const int timestamp = 0;
            std::regex regex("vol_([0-9]+)\\.zip");
            std::smatch m;
            std::regex_match(filename, m, regex);
            if(m.begin() == m.end()){
                std::cout <<"Error, the file " <<filename <<" does not respect the naming convention " <<"vol_([0-9]+)\\.zip" <<std::endl;
            }else{
                int time_stamp = std::atoi(m[1].str().c_str());
                volRenderer.load(params.getString("VolumetricFile"), params.getString("ScheduleFile"), time_stamp);
                volRenderer.setSelectedTimeStamp(time_stamp);
            }
		}

		camera.updateView(w, guisHovered, (float)scroll);

		volRenderer.updateGUI(camera);

		OpenDialog();

		/* Render here */
        const vec4 c = params.getVec4("glClearColor");
		glClearColor(c.x, c.y, c.z, 0.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		volRenderer.render(camera);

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

		// Rendering GUIs
		guisHovered = guis->EndWindow();
		ImGui::Render();
		ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

		/* Swap front and back buffers */
		glfwSwapBuffers(this->w);

		/* Poll for and process events */
		glfwPollEvents();

	}

	params.save();
}


