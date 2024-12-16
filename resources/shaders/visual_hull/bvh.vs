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

#include "../common/GPUCommonTypes.h"

/*-- layout(location = 0) in --*/ vec4 corners;
/*-- layout(location = 1) in --*/ ivec4 data1;

struct BVHNode_{
	vec2 minCorner;
	vec2 maxCorner;
	int childL;
	int childR;
	int level;
	int handle;
};

___out BVHNode_ node;

uniform mat4 canvas_transform;
uniform int RemoveDistortion;
uniform int selectedCamIndex;
uniform int viewpoint;
uniform int LOD;

#include "../common/projection.h"

void main(void){
	vec3 ws_pos1 = unproject(vec2(corners.x, corners.y), 1000.0f, viewpoint);
	vec3 ws_pos2 = unproject(vec2(corners.z, corners.w), 1000.0f, viewpoint);
	
	float dummy;
	vec2 uv = project_distort(ws_pos1, selectedCamIndex, LOD, dummy, RemoveDistortion==0);
	node.minCorner = vec2(canvas_transform * vec4(2.0*uv.x-1.0, 1.0-2.0*uv.y, 0, 1));
	
	uv = project_distort(ws_pos2, selectedCamIndex, LOD, dummy, RemoveDistortion==0);
	node.maxCorner = vec2(canvas_transform * vec4(2.0*uv.x-1.0, 1.0-2.0*uv.y, 0, 1));
	
	node.childL = data1.x;
	node.childR = data1.y;
	node.level = data1.z;
	node.handle = data1.w;

	gl_Position = vec4(0, 0, 0, 1);
	
}
