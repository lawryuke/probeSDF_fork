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

const int GROUP_WIDTH = 16;
//-- layout(local_size_x = GROUP_WIDTH, local_size_y = GROUP_WIDTH, local_size_z = 1) in;

#include "../common/GPUCommonTypes.h"

/*-- layout(bindless_image, rgba8) --*/ uniform restrict image2D Image;
uniform vec2 CursorNDCPos;
uniform float BrushRadius;
uniform float value;

void main(void){
	
	vec2 texSize = vec2(imageSize(Image));
	ivec2 tile_center = ivec2(vec2(CursorNDCPos.x*0.5+0.5, 0.5-CursorNDCPos.y*0.5)*texSize);

	ivec2 texelCoords = tile_center + ivec2(gl_GlobalInvocationID) - ivec2(vec2(gl_NumWorkGroups)*vec2(0.5*GROUP_WIDTH));

	
	vec2 texCoords = texelCoords / texSize;
	float d = distance(vec2(texCoords.x*2.0-1.0, 1.0-texCoords.y*2.0), CursorNDCPos);
		
	if(d < BrushRadius){
		vec4 c = imageLoad(Image, texelCoords);
		c.a = value;
		imageStore(Image, texelCoords, c);
	}
	
}

