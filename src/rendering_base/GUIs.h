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

#ifndef SRC_GUIS_H_
#define SRC_GUIS_H_

#include "../opengl_loader/glad/glad.h"
#include <GLFW/glfw3.h>

#include "Parameters.h"
#include "../imgui/imgui.h"

namespace RenderingBase {

class GUIs {
public:
	GUIs();
	virtual ~GUIs();

	void init_IMGUI(GLFWwindow* window);
	ImVec4 StartWindow(bool isNVIDIA, ImVec2 menuBarSize, ImVec2 frameBufferSize);
	bool EndWindow();

private:
	bool initialized = false;
	Parameters params = Parameters("GUIs");
};

}

#endif /* SRC_GUIS_H_ */
