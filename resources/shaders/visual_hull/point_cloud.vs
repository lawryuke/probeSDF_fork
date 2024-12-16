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

/*-- layout(location = 0) in --*/ float depth;

___out vec4 fs_color;

uniform mat4 projectionView;
uniform mat4 transform;
uniform int PROJECTION_TYPE;
uniform mat4 canvas_transform;
uniform int selectedCamIndex;
uniform int RemoveDistortion;
uniform int PixelOffset;
uniform float frustumsLength;
uniform int LOD;

const int PROJECT_ON_2D_CANVAS = 0;
const int PROJECT_ON_3D_CANVAS = 1;

#include "../common/Exposure.h"
#include "../common/projection.h"

void main(void){
	const int id = gl_VertexID;
	const int tile_id = (PixelOffset + id) / DEPTHMAP_TILE_SIZE;
	const int pixel_id = id % DEPTHMAP_TILE_SIZE;
	
	const TileDescriptor2D tileDescriptor = ArrayLoad(TileDescriptor2D, sceneUniforms.visualHullData.tileDescriptors2D, tile_id, default_TileDescriptor2D());
	const int camIndex = tileDescriptor.camIndex;
	
	ivec2 uv_int = tileDescriptor.tileCoords * DEPTHMAP_TILE_WIDTH + ivec2(pixel_id%DEPTHMAP_TILE_WIDTH, pixel_id/DEPTHMAP_TILE_WIDTH);
	vec2 uv = (vec2(uv_int) + vec2(0.5f)) * float(1 << LOD);
	vec2 undistorted_uv = toNDC(uv, camIndex, true);
	
	float d = depth==0.0f ? frustumsLength : depth;

	vec4 ws_pos = vec4(unproject(undistorted_uv, d, camIndex), 1.0);

	if(PROJECTION_TYPE == PROJECT_ON_2D_CANVAS) {
		float dummy;
		vec2 uv = vec2(project_distort(vec3(ws_pos), selectedCamIndex, LOD, dummy, RemoveDistortion==0));
		uv = vec2(2.0*uv.x-1.0, 1.0-2.0*uv.y);
		gl_Position = canvas_transform * vec4(uv, 0, 1);
	} else {//PROJECTION_TYPE == PROJECT_ON_3D_CANVAS
		gl_Position = projectionView * transform * ws_pos;
	}
	
	if(depth == 0.0f){
		fs_color = vec4(1, 0, 0, 1);
	}else{
		sampler2D tex = sampler2D(sceneUniforms.lods[LOD].imageData[camIndex].texture.tex);
		vec3 C = vec3(texelFetch(tex, uv_int, 0));
		fs_color = vec4(C, 1);
	}
	
}

