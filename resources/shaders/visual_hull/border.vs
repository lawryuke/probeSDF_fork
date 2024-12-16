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

/*-- layout(location = 0) in --*/ vec4 segment_vs;

___out segment segment_gs;

uniform mat4 canvas_transform;
uniform int RemoveDistortion;
uniform int selectedCamIndex;
uniform int viewpoint;
uniform int LOD;

#include "../common/projection.h"

void main(void){
	vec3 ws_pos1 = unproject(vec2(segment_vs.x, segment_vs.y), 1000.0f, viewpoint);
	vec3 ws_pos2 = unproject(vec2(segment_vs.z, segment_vs.w), 1000.0f, viewpoint);

	float dummy;
	vec2 uv1 = vec2(project_distort(ws_pos1, selectedCamIndex, LOD, dummy, RemoveDistortion==0));
	uv1 = vec2(2.0*uv1.x-1.0, 1.0-2.0*uv1.y);
	
	vec2 uv2 = vec2(project_distort(ws_pos2, selectedCamIndex, LOD, dummy, RemoveDistortion==0));
	uv2 = vec2(2.0*uv2.x-1.0, 1.0-2.0*uv2.y);
	
	segment_gs.a = uv1;
	segment_gs.b = uv2;
	
	gl_Position = vec4(0, 0, 0, 1);
	
}
