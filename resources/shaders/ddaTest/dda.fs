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

___in vec4 c;
___in ___flat int shouldDiscard;

void main(void){

	if(shouldDiscard > 0){
		___discard;
	}

	out_Color = c;

	float r = length((gl_PointCoord-vec2(0.5f)) * 2.0f);
	float s = 1.0f-smoothstep(0.8f, 1.0f, r);
	out_Color.w = s;


}
