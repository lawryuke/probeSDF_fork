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

#version 460 core
#extension GL_ARB_compute_shader :              enable
#extension GL_ARB_shader_storage_buffer_object: enable

const int GROUP_WIDTH = 8;
const int FILTER_WIDTH = 1;
layout(local_size_x = GROUP_WIDTH, local_size_y = GROUP_WIDTH, local_size_z = 1) in;


const int GROUP_SIZE = GROUP_WIDTH*GROUP_WIDTH;
const int REGION_WIDTH = 2*GROUP_WIDTH+2*FILTER_WIDTH;
const int REGION_SIZE = REGION_WIDTH*REGION_WIDTH;
const int NEIGHBORHOOD_SIZE = (2*FILTER_WIDTH+1)*(2*FILTER_WIDTH+1);

layout(binding=0, rgba8) uniform restrict readonly image2DArray srcImage;
layout(binding=1, rgba8) uniform restrict writeonly image2DArray dstImage;

shared vec4 regionShared[REGION_SIZE];

int getRegionIndex(ivec2 offset){
	ivec2 regionCoords = ivec2(FILTER_WIDTH) + ivec2(gl_LocalInvocationID)*2 + offset;
	return regionCoords.y * REGION_WIDTH + regionCoords.x;
}

ivec2 toRegionCoord(int region_index){
	int y = region_index / REGION_WIDTH;
	int x = region_index - y * REGION_WIDTH;
	return ivec2(x, y);
}

ivec2 getTexelCoord(int region_index){
	return toRegionCoord(region_index) - ivec2(FILTER_WIDTH) + ivec2(gl_GlobalInvocationID.xy)*2 - ivec2(gl_LocalInvocationID)*2;
}

float length2(vec2 v){
	return dot(v, v);
}

void main(void){
	int layer = int(gl_WorkGroupID.z);

	ivec2 texBounds = imageSize(srcImage).xy - ivec2(1);

	for(int region_index = int(gl_LocalInvocationIndex); region_index < REGION_SIZE; region_index += GROUP_SIZE){
		ivec2 coords = clamp(getTexelCoord(region_index), ivec2(0), texBounds);
		regionShared[region_index] = imageLoad(srcImage, ivec3(coords, layer));
	}
	
	memoryBarrierShared();
	barrier();
	
	
	vec4 color = vec4(0.0f);
	const int H = FILTER_WIDTH;
	float weights = 0.0f;
	for(int j=-H; j<=H+1; j++){
		for(int i=-H; i<=H+1; i++){
			int neighbor_index = getRegionIndex(ivec2(i, j));
			float weight = exp(-length2(vec2(i, j) - vec2(0.5)));
			color += regionShared[neighbor_index] * weight;
			weights += weight;
		}
	}
	
	color = color / weights;
	imageStore(dstImage, ivec3(gl_GlobalInvocationID.xy,layer), color);
}

