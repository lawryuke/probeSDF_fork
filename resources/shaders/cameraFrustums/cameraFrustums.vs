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
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"

/*-- layout(location = 0) in --*/ vec3 position;
/*-- layout(location = 1) in --*/ int cameraIndex;

___flat ___out int camID;
___out float visibility;

uniform mat4 projectionView;
uniform mat4 transform;
uniform int PROJECTION_TYPE;
uniform mat4 canvas_transform;
uniform int selectedCamera;
uniform int SelectedDepthMap;
uniform int RemoveDistortion;

const int PROJECT_ON_2D_CANVAS = 0;
const int PROJECT_ON_3D_CANVAS = 1;

#include "../common/projection.h"

void main(void) {
	vec4 p = vec4(position, 1.0);
	visibility = 1.0f;
	
	if(PROJECTION_TYPE == PROJECT_ON_2D_CANVAS) {
		float depth;
		p = transform * p;
		
		vec2 uv = project_distort(vec3(p), selectedCamera, sceneUniforms.CURRENT_LOD, depth, RemoveDistortion==0);
		uv = vec2(2.0*uv.x-1.0, 1.0-2.0*uv.y);
		
		if(depth < 0.0f){
			visibility = 0.0f;
		}
		gl_Position = canvas_transform * vec4(uv, 0, 1);
		
	}else{//PROJECTION_TYPE == PROJECT_ON_3D_CANVAS
		gl_Position = projectionView * transform * p;
	}
	
	camID = cameraIndex;
}


