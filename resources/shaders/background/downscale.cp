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


/*-- layout(binding=0) uniform --*/ sampler2D srcImage;
/*-- layout(binding=0, r16f) uniform restrict --*/ writeonly image2D dstImage;

void main(void){
	ivec2 coords = ivec2(gl_GlobalInvocationID);
	
	float decision = 0.0f;
	for(int j=0; j<2; j++){
		for(int i=0; i<2; i++){
			decision += texelFetch(srcImage, coords*2+ivec2(i, j), 0).r;
		}
	}
	//decision /= 4.0;
	
	imageStore(dstImage, coords, vec4(decision, 0, 0, 0));
}

