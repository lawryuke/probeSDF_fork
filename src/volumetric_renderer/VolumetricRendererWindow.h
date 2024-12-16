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

#ifndef VOLUMETRIC_RENDERER_VOLUMETRICRENDERERWINDOW_H_
#define VOLUMETRIC_RENDERER_VOLUMETRICRENDERERWINDOW_H_

#include "../opengl_loader/glad/glad.h"
#include <GLFW/glfw3.h>

#include "../rendering_base/GUIs.h"
#include <string>

#include "../rendering_base/Parameters.h"
#include "../rendering_base/openglObjects.h"

class VolumetricRendererWindow {
public:
	VolumetricRendererWindow(std::string title, int MULTISAMPLE_COUNT);
	virtual ~VolumetricRendererWindow();

	void mainloop(int argc, char* argv[]);
	void reloadFonts();
	void setTitle();
	void toogleFullscreen(bool fullScreen, int selectedMonitor);
	ImVec2 ShowMainMenuBar(bool& quit);
	void OpenDialog();
private:
	GLFWwindow* w;
	int MULTISAMPLE_COUNT;
    std::unique_ptr<RenderingBase::GUIs> guis;
	RenderingBase::Parameters params = RenderingBase::Parameters("Window");

	bool isNVIDIA = false;

};

#endif /* VOLUMETRIC_RENDERER_VOLUMETRICRENDERERWINDOW_H_ */
