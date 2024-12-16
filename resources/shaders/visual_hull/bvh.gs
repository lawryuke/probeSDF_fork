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
//-- #extension GL_NV_shader_buffer_load : enable
//-- #extension GL_ARB_bindless_texture : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

//-- layout(points) in;
//-- layout(line_strip, max_vertices=5) out;

#include "../common/GPUCommonTypes.h"

struct BVHNode_{
	vec2 minCorner;
	vec2 maxCorner;
	int childL;
	int childR;
	int level;
	int handle;
};

___in BVHNode_ node[];


uniform int selectedLevel;

void main(void){
	
	vec2 minCorner = node[0].minCorner;
	vec2 maxCorner = node[0].maxCorner;
	
	if(selectedLevel >= 0 && selectedLevel != node[0].level){
		return;
	}
	
	gl_Position = vec4(minCorner.x, minCorner.y, 0, 1);
	EmitVertex();
	
	gl_Position = vec4(minCorner.x, maxCorner.y, 0, 1);
	EmitVertex();
	
	gl_Position = vec4(maxCorner.x, maxCorner.y, 0, 1);
	EmitVertex();
	
	gl_Position = vec4(maxCorner.x, minCorner.y, 0, 1);
	EmitVertex();
	
	gl_Position = vec4(minCorner.x, minCorner.y, 0, 1);
	EmitVertex();
	
	EndPrimitive();


}
