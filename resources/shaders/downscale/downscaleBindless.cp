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
//-- layout(local_size_x = GROUP_WIDTH, local_size_y = GROUP_WIDTH, local_size_z = 1) in;

#include "../common/GPUCommonTypes.h"

/*-- layout(bindless_sampler) --*/ uniform sampler2D srcImage;
/*-- layout(bindless_image) --*/ uniform restrict writeonly image2D dstImage;
uniform int raw2rgb;

float length2(vec2 v){
	return dot(v, v);
}

void main(void){
	
	if(raw2rgb > 0){
		const ivec2 coords = ivec2(gl_GlobalInvocationID);
		vec4 c00 = texelFetch(srcImage, coords * 2 + ivec2(0, 0), 0);
		vec4 c10 = texelFetch(srcImage, coords * 2 + ivec2(1, 0), 0);
		vec4 c01 = texelFetch(srcImage, coords * 2 + ivec2(0, 1), 0);
		vec4 c11 = texelFetch(srcImage, coords * 2 + ivec2(1, 1), 0);

		vec4 color = vec4(0);
		color.x = c01.x;
		color.y = 0.5f * (c00.y + c11.y);
		color.z = c10.z;
		color.w = 0.25f * (c00.w + c01.w + c10.w + c11.w);

		imageStore(dstImage, ivec2(gl_GlobalInvocationID), color);
	}else{
		const ivec2 srcBounds = textureSize(srcImage,0);
		const ivec2 destBounds = imageSize(dstImage);

		vec4 color = vec4(0.0f);
		color += texelFetch(srcImage, 2*ivec2(gl_GlobalInvocationID) + ivec2(0, 0), 0);
		color += texelFetch(srcImage, 2*ivec2(gl_GlobalInvocationID) + ivec2(1, 0), 0);
		color += texelFetch(srcImage, 2*ivec2(gl_GlobalInvocationID) + ivec2(0, 1), 0);
		color += texelFetch(srcImage, 2*ivec2(gl_GlobalInvocationID) + ivec2(1, 1), 0);
		color /= 4;

		vec4 borderColor = vec4(0.0f);
		borderColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(-1, +0), ivec2(0), srcBounds-1), 0);
		borderColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(-1, +1), ivec2(0), srcBounds-1), 0);
		borderColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(+2, +0), ivec2(0), srcBounds-1), 0);
		borderColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(+2, +1), ivec2(0), srcBounds-1), 0);
		borderColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(+0, -1), ivec2(0), srcBounds-1), 0);
		borderColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(+1, -1), ivec2(0), srcBounds-1), 0);
		borderColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(+1, +2), ivec2(0), srcBounds-1), 0);
		borderColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(+1, +2), ivec2(0), srcBounds-1), 0);
		borderColor /= 8.0f;


		vec4 cornerColor = vec4(0.0f);
		cornerColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(-1, -1), ivec2(0), srcBounds-1), 0);
		cornerColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(+2, -1), ivec2(0), srcBounds-1), 0);
		cornerColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(-1, +2), ivec2(0), srcBounds-1), 0);
		cornerColor += texelFetch(srcImage, clamp(2*ivec2(gl_GlobalInvocationID) + ivec2(+2, +2), ivec2(0), srcBounds-1), 0);
		cornerColor /= 4.0f;

		color = mix(color, borderColor, 0.5f);

//		vec2 texelSize = vec2(1.0f) / srcBounds;
//		vec2 coords = (vec2(gl_GlobalInvocationID)+vec2(0.25f)) / destBounds;
//		const int H = 2;
//		float weights = 0.0f;
//		for(int j=-H; j<=H; j++){
//			for(int i=-H; i<=H; i++){
//				const float sigma = 0.75f;
//
//				const float weight = exp(-length2(vec2(i, j)) / (sigma*sigma) * 0.5f);
//				const vec2 samplingCoords = coords + texelSize * vec2(i, j);
//
//				const vec4 c = textureLod(srcImage, samplingCoords, 0);
//
//				const vec2 texelCoords = srcBounds * samplingCoords;
//				const bool insideBounds =
//						texelCoords.x >= 0.5f && texelCoords.y >= 0.5f &&
//						texelCoords.x <= srcBounds.x-0.5f && texelCoords.y <= srcBounds.y - 0.5f;
//
//				if(insideBounds){
//					color += c * weight;
//					weights += weight;
//				}
//			}
//		}
//		color = color / weights;

		imageStore(dstImage, ivec2(gl_GlobalInvocationID), color);
	}
	
}

