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

#ifndef SRC_RENDERING_GLFW_WINDOW_H_
#define SRC_RENDERING_GLFW_WINDOW_H_

#include "../opengl_loader/glad/glad.h"
#include <GLFW/glfw3.h>

#include "../rendering_base/GUIs.h"
#include <string>

#include "../rendering_base/Parameters.h"

#include <memory.h>
#include "../sequence/Sequence.h"

namespace RenderingBase{

class Window {
public:
	Window(std::string title, int MULTISAMPLE_COUNT);
	virtual ~Window();

	void mainloop(int argc, char* argv[]);
	void reloadFonts();
	void setTitle();
	void toogleFullscreen(bool fullScreen);
	void toogleVsync(bool vsync);
	ImVec2 ShowMainMenuBar(bool& quit);


private:
	GLFWwindow* w;
	int MULTISAMPLE_COUNT;
	std::unique_ptr<GUIs> guis;
	Parameters params = Parameters("Window");

	bool isNVIDIA = false;

	std::unique_ptr<Sequence> sequence;

	std::unique_ptr<RenderingBase::ShaderLoader> shaderLoader;
};

} /* namespace Surfaces */

#endif /* SRC_RENDERING_GLFW_WINDOW_H_ */
