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

const int GROUP_WIDTH = 8;
//-- layout(local_size_x = GROUP_WIDTH, local_size_y = GROUP_WIDTH, local_size_z = 1) in;

/*-- layout(bindless_sampler) --*/ uniform sampler2D Background;
/*-- layout(bindless_sampler) --*/ uniform sampler2D Silhouette;

/*-- layout(bindless_sampler) --*/ uniform sampler2D Tex;
/*-- layout(bindless_image) --*/ uniform restrict writeonly image2D Img;

void main(void){
	
	ivec2 coords = ivec2(gl_GlobalInvocationID);
	
	vec4 backgroundColor = texelFetch(Background, coords, 0);
	vec4 imageColor = texelFetch(Tex, coords, 0);
	float silhouetteMask = texelFetch(Silhouette, coords, 0).x;
	
	bool isOnBackground = vec3(imageColor) == vec3(0) && silhouetteMask != 1.0f;
	
	if(isOnBackground){
		imageColor = backgroundColor;
	}
	
	imageStore(Img, coords, imageColor);
}

