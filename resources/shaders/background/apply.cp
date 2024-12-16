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

const int GROUP_WIDTH = 8;
//-- layout(local_size_x = GROUP_WIDTH, local_size_y = GROUP_WIDTH, local_size_z = 1) in;

#include "../common/GLSLDefines.h"

/*-- layout(bindless_sampler) --*/ uniform sampler2D srcImage;
/*-- layout(bindless_sampler) --*/ uniform sampler2D backgroundImage;
/*-- layout(binding=0, r16f) --*/ uniform restrict writeonly image2D dstImage;

uniform vec4 thresholds;
uniform int UseBackgroundColors;
uniform int ColorsPaletteCount;
uniform vec4 ColorPalette[10];


vec3 rgb2hsv(vec3 c)
{
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));

    float d = q.x - min(q.w, q.y);
    float e = 1.0e-10;
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

float computeDecision(ivec2 coords){
	
	vec3 c0 = vec3(texelFetch(srcImage, coords, 0));
	vec4 rgba_c1 = texelFetch(backgroundImage, coords, 0);
	vec3 rgb_c1 = vec3(rgba_c1);
	vec3 c1 = rgb_c1;
	
	bool shouldCare = rgba_c1.a != 0.0f;
	
	if(!shouldCare){
		return 0.0f;
	}
	
	bool isInside = true;
	if(UseBackgroundColors > 0){
		isInside = isInside && dot(vec4(abs(c0 - c1) / max(c0, c1), 1), thresholds) > 0.0;
	}else{
		for(int i=0; i<ColorsPaletteCount; i++){
			isInside = isInside && dot(vec4(abs(c0 - vec3(ColorPalette[i])), 1), thresholds) > 0.0;
		}
	}
	
	return float(isInside);
}

void main(void){
	
	const ivec2 coords = ivec2(gl_GlobalInvocationID);
	
	float decision = computeDecision(coords);
	imageStore(dstImage, coords, vec4(decision, 0, 0, 0));
}

