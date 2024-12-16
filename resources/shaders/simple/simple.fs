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

//-- #version 460 core
//-- #extension GL_ARB_shading_language_include :   require
//-- #extension GL_NV_gpu_shader5 : enable

#include "../common/GLSLDefines.h"

___out vec4 out_Color;

___in vec2 texCoords;
/*-- layout(binding = 0) --*/ uniform sampler2D Image;

void main(void){

	vec4 c = texture(Image, texCoords);
	out_Color = vec4(abs(vec3(c)), 1);
}
