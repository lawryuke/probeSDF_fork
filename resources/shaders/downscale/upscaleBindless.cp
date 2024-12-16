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

const int GROUP_WIDTH = 8;
const int FILTER_WIDTH = 1;
//-- layout(local_size_x = GROUP_WIDTH, local_size_y = GROUP_WIDTH, local_size_z = 1) in;

#include "../common/GPUCommonTypes.h"

/*-- layout(bindless_sampler) --*/ uniform sampler2D srcImage;
/*-- layout(bindless_image) --*/ uniform restrict writeonly image2D dstImage;

void main(void){
	
	vec4 color = texelFetch(srcImage, ivec2(gl_GlobalInvocationID)/2, 0);

	imageStore(dstImage, ivec2(gl_GlobalInvocationID), color);

}

