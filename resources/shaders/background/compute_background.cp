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

#include "../common/GLSLDefines.h"

const int GROUP_WIDTH = 8;
//-- layout(local_size_x = GROUP_WIDTH, local_size_y = GROUP_WIDTH, local_size_z = 1) in;

const int IMAGE_COUNT = 15;
const int GROUP_SIZE = GROUP_WIDTH*GROUP_WIDTH;

/*-- layout(binding=0) --*/ uniform sampler2DArray imagesArray;
/*-- layout(binding=0) --*/ uniform restrict writeonly image2D bgImage;

void main(void){
	const ivec2 coords = ivec2(gl_GlobalInvocationID);
	
	ivec3 texSize = textureSize(imagesArray, 0);
	if(coords.x >= texSize.x || coords.y >= texSize.y){
		return;
	}
	
	
	vec3 average = vec3(0.0);
	for(int layer=0; layer<IMAGE_COUNT; layer++){
		average += vec3(texelFetch(imagesArray, ivec3(coords, layer), 0));
	}
	average /= IMAGE_COUNT;
	
	imageStore(bgImage, ivec2(coords.x, (texSize.y-1) - coords.y), vec4(average, 1));
}

