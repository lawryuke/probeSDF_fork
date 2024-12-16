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

//-- layout(binding = 0, std430) restrict readonly buffer Block{
	vec4 data[];
//-- };

uniform mat4 transform;

___out vec4 c;
___out ___flat int shouldDiscard;

void main(void) {
	vec4 m1 = data[3*gl_VertexID+0];
	vec4 m2 = data[3*gl_VertexID+1];
	vec4 m3 = data[3*gl_VertexID+2];

	c = unpackUnorm4x8(floatBitsToUint(m1.w));

	shouldDiscard = int(m1 == vec4(0.0f));

	gl_Position = transform * vec4(vec3(m1), 1);
}


