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
//-- #extension GL_ARB_shading_language_include :    require
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"

const int GROUP_WIDTH = 8;
//-- layout(local_size_x = GROUP_WIDTH, local_size_y = GROUP_WIDTH, local_size_z = 1) in;


/*-- layout(binding=0) --*/ uniform sampler2D srcImage1;
/*-- layout(binding=1) --*/ uniform sampler2D srcImage2;
/*-- layout(binding=0, r16f) --*/ uniform restrict writeonly image2D dstImage;
uniform int camIndex;
uniform float scale;

void main(void){
	ivec2 coords = ivec2(gl_GlobalInvocationID);
	
	float decision1 = texelFetch(srcImage1, coords, 0).r;
	float decision2 = texelFetch(srcImage2, coords/2, 0).r;
	
	//const float u = 0.2f;
	//vec2 decision = decision1 * u + decision2 * (1.0f - u);
	
	float decision = decision1 + decision2;

	imageStore(dstImage, coords, vec4(decision, 0, 0, 0));
}

