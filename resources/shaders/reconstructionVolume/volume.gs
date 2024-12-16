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
//-- layout(line_strip, max_vertices=24) out;

#include "../common/GPUCommonTypes.h"

___out vec4 color_fs;

uniform mat4 projectionView;
uniform mat4 transform;
uniform vec3 minCorner;
uniform vec3 maxCorner;
uniform vec4 color;

uniform int PROJECTION_TYPE;
uniform mat4 canvas_transform;
uniform int selectedCamIndex;
uniform int RemoveDistortion;


const int PROJECT_ON_2D_CANVAS = 0;
const int PROJECT_ON_3D_CANVAS = 1;

#include "../common/projection.h"

vec4 project2D3D(vec4 ws_pos){
	
	if(PROJECTION_TYPE == PROJECT_ON_2D_CANVAS) {
		float depth;
		vec2 uv = project_distort(vec3(ws_pos), selectedCamIndex, sceneUniforms.CURRENT_LOD, depth, RemoveDistortion==0);
		uv = vec2(2.0*uv.x-1.0, 1.0-2.0*uv.y);
		return canvas_transform * vec4(uv, 0, 1);
	} else {//PROJECTION_TYPE == PROJECT_ON_3D_CANVAS
		return projectionView * transform * ws_pos;
	}
}


void buildEdges(vec4 corners[8], int indices[24]){
	for(int i=0; i<12; i++){
		gl_Position = corners[indices[2*i+0]];
		EmitVertex();
		gl_Position = corners[indices[2*i+1]];
		EmitVertex();
		EndPrimitive();
	}
}

void main(void){
	const float PI_OVER_2 = 1.5707963267948966;
	
	color_fs = color;
	
	vec4 corners[8];
	corners[0] = project2D3D(vec4(minCorner.x, minCorner.y, minCorner.z, 1.0f));
	corners[1] = project2D3D(vec4(maxCorner.x, minCorner.y, minCorner.z, 1.0f));
	corners[2] = project2D3D(vec4(minCorner.x, maxCorner.y, minCorner.z, 1.0f));
	corners[3] = project2D3D(vec4(maxCorner.x, maxCorner.y, minCorner.z, 1.0f));
	corners[4] = project2D3D(vec4(minCorner.x, minCorner.y, maxCorner.z, 1.0f));
	corners[5] = project2D3D(vec4(maxCorner.x, minCorner.y, maxCorner.z, 1.0f));
	corners[6] = project2D3D(vec4(minCorner.x, maxCorner.y, maxCorner.z, 1.0f));
	corners[7] = project2D3D(vec4(maxCorner.x, maxCorner.y, maxCorner.z, 1.0f));

	
	int indices[24] = {
		0,1,	2,3,	4,5,	6,7,
		0,2,	1,3,	4,6,	5,7,
		0,4,	1,5,	3,7,	2,6
	};
	
	buildEdges(corners, indices);
}
