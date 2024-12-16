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
//-- #extension GL_KHR_shader_subgroup_arithmetic : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable


#include "../common/projection.h"

const int FILTER_WIDTH = 4;
//-- layout(local_size_x = DEPTHMAP_TILE_WIDTH, local_size_y = DEPTHMAP_TILE_WIDTH, local_size_z = 1) in;


const int GROUP_SIZE = DEPTHMAP_TILE_WIDTH*DEPTHMAP_TILE_WIDTH;
const int REGION_WIDTH = 2*DEPTHMAP_TILE_WIDTH+2*FILTER_WIDTH;
const int REGION_SIZE = REGION_WIDTH*REGION_WIDTH;
const int NEIGHBORHOOD_SIZE = (2*FILTER_WIDTH+1)*(2*FILTER_WIDTH+1);

uniform int camIndex;
uniform int dstLOD;

//-- layout(std430, binding = 0) restrict buffer AtomicBlock {
	uint GlobalTileCounter[];
//-- };

shared float regionShared[REGION_SIZE];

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
	return toRegionCoord(region_index) - ivec2(FILTER_WIDTH) + ivec2(gl_GlobalInvocationID)*2 - ivec2(gl_LocalInvocationID)*2;
}

float length2(vec2 v){
	return dot(v, v);
}

shared int partial_sums[32];
int groupAdd(int v){

	v = subgroupAdd(v);
	if(subgroupElect()){
		partial_sums[gl_SubgroupID] = v;
	}

	memoryBarrierShared();
	barrier();

	if(gl_SubgroupID == 0){
		v = gl_SubgroupInvocationID < gl_NumSubgroups ? partial_sums[gl_SubgroupInvocationID] : int(0);
		int w = subgroupAdd(v);
		partial_sums[gl_SubgroupInvocationID] = w;
	}

	memoryBarrierShared();
	barrier();

	return partial_sums[gl_SubgroupID];
}

shared int offset;

void main(void){

    sampler2D srcAlpha = sampler2D(sceneUniforms.lods[dstLOD-1].imageData[camIndex].texture.tex);
    sampler2D srcColor = sampler2D(sceneUniforms.lods[dstLOD].imageData[camIndex].texture.tex);
	/*-- restrict writeonly --*/ image2D dst = /*-- restrict writeonly --*/ image2D(sceneUniforms.lods[dstLOD].imageData[camIndex].texture.img);


	const ivec2 texBounds = textureSize(srcAlpha,0) - ivec2(1);

	for(int region_index = int(gl_LocalInvocationIndex); region_index < REGION_SIZE; region_index += GROUP_SIZE){
		ivec2 coords = clamp(getTexelCoord(region_index), ivec2(0), texBounds);
		regionShared[region_index] = texelFetch(srcAlpha, coords, 0).a;
	}
	
	memoryBarrierShared();
	barrier();
	
	
	float alpha = 0.0f;
	const int H = FILTER_WIDTH;
	float weights = 0.0f;
	for(int j=-H; j<=H+1; j++){
		for(int i=-H; i<=H+1; i++){
			int neighbor_index = getRegionIndex(ivec2(i, j));
			float weight = exp(-length2(vec2(i, j) - vec2(0.5)));
            alpha += regionShared[neighbor_index] * weight;
			weights += weight;
		}
	}

    alpha /= weights;

	bool isInsideVisualHull = alpha > 0.0f;

    vec4 color = texelFetch(srcColor, ivec2(gl_GlobalInvocationID), 0);
    color.a = alpha;
	
	imageStore(dst, ivec2(gl_GlobalInvocationID), color);
	
	int validPixels = groupAdd(int(isInsideVisualHull));
	
	if(validPixels > 0){
		if(gl_LocalInvocationIndex == 0){
			offset = int(atomicAdd(GlobalTileCounter[camIndex], 1u));

			if(offset < sceneUniforms.lods[dstLOD].tileDescriptors2D.size){
				TileDescriptor2D desc = TileDescriptor2D(i16vec2(gl_WorkGroupID), int16_t(validPixels), int16_t(camIndex));
				ArrayStore(TileDescriptor2D, sceneUniforms.lods[dstLOD].tileDescriptors2D, offset, desc);
			}

			/*-- layout(r32i) restrict writeonly --*/ iimage2D occupancyImage = /*-- layout(r32i) restrict writeonly --*/ iimage2D(sceneUniforms.lods[dstLOD].imageData[camIndex].occupancy.img);
			imageStore(occupancyImage, ivec2(gl_WorkGroupID), ivec4(offset, 0, 0, 0));
		}

		memoryBarrierShared();
		barrier();

		int64_t n = int64_t(offset * DEPTHMAP_TILE_SIZE + gl_LocalInvocationIndex);
		if(n < sceneUniforms.lods[dstLOD].tiles2D.size){
			ArrayStore(f16vec4, sceneUniforms.lods[dstLOD].tiles2D, n, f16vec4(color));
		}

	}
		
}

