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
//-- #extension GL_KHR_shader_subgroup_ballot:		enable
//-- #extension GL_KHR_shader_subgroup_arithmetic:   enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"

const int FILTER_WIDTH = 1;
//-- layout(local_size_x = DEPTHMAP_TILE_WIDTH, local_size_y = DEPTHMAP_TILE_WIDTH, local_size_z = 1) in;

const int GROUP_SIZE = DEPTHMAP_TILE_SIZE;
const int REGION_WIDTH = DEPTHMAP_TILE_WIDTH+2*DEPTHMAP_TILE_WIDTH;
const int REGION_SIZE = REGION_WIDTH*REGION_WIDTH;
const int NEIGHBORHOOD_SIZE = (2*FILTER_WIDTH+1)*(2*FILTER_WIDTH+1);

/*--layout(bindless_sampler) --*/ uniform sampler2D srcImage;
/*--layout(binding=1)  --*/ uniform  sampler2D decisionImage;
/*--layout(bindless_image)  --*/ uniform restrict writeonly image2D dstImage;

uniform int camIndex;
uniform float DecisionBoundary;
uniform int UseSrcAlphaChannelAsDecision;

//-- layout(std430, binding = 0) restrict buffer AtomicBlock {
	uint GlobalPointCounter;
	uint GlobalPointBorderCounter;
//-- };

//-- layout(std140, binding = 0) uniform CommonUniformsBlock0
//-- {
SceneUniforms sceneUniforms;
//-- };

shared uvec2 GlobalOffsets;
shared int regionShared[REGION_SIZE];
shared uvec2 partial_sums[gl_NumSubgroups];

uvec2 prefixSum(uvec2 v){
	
	uvec2 w = subgroupExclusiveAdd(v);
	if(gl_SubgroupInvocationID == gl_SubgroupSize-1){
		partial_sums[gl_SubgroupID] = w + v;
	}
	
	barrier();
	
	if(gl_SubgroupID == 0){
		uvec2 v2 = gl_SubgroupInvocationID < gl_NumSubgroups ? partial_sums[gl_SubgroupInvocationID] : uvec2(0);
		uvec2 w2 = subgroupExclusiveAdd(v2);
		
		if(gl_SubgroupInvocationID == gl_SubgroupSize-1){
			uvec2 globalSums = w2 + v2;
			
			///////////////////////////  Custom behavior for the overall sums
			GlobalOffsets = uvec2(-1);
			if(globalSums.x > 0){
				ivec2 tileCoords = ivec2(gl_WorkGroupID);
				
				GlobalOffsets.x = atomicAdd(GlobalPointCounter, GROUP_SIZE);
				int offset = int(GlobalOffsets.x);
				offset /= GROUP_SIZE;
				
				if(offset < sceneUniforms.visualHullData.tileDescriptors2D.size) {
					TileDescriptor2D v = TileDescriptor2D(i16vec2(tileCoords), int16_t(globalSums.x), int16_t(camIndex));
					ArrayStore(TileDescriptor2D, sceneUniforms.visualHullData.tileDescriptors2D, offset, v);
				}
			}
			if(globalSums.y > 0){
				GlobalOffsets.y = atomicAdd(GlobalPointBorderCounter, uint(globalSums.y));
			}
			/////////////////////////////
			
		}
		
		partial_sums[gl_SubgroupInvocationID] = w2;
	}
	
	barrier();
	
	return w + partial_sums[gl_SubgroupID];
}

int getRegionIndex(ivec2 offset){
	ivec2 regionCoords = ivec2(FILTER_WIDTH) + ivec2(gl_LocalInvocationID) + offset;
	return regionCoords.y * REGION_WIDTH + regionCoords.x;
}

ivec2 toRegionCoord(int region_index){
	int y = region_index / REGION_WIDTH;
	int x = region_index - y * REGION_WIDTH;
	return ivec2(x, y);
}

ivec2 getTexelCoord(int region_index){
	return toRegionCoord(region_index) - ivec2(FILTER_WIDTH) + ivec2(gl_GlobalInvocationID) - ivec2(gl_LocalInvocationID);
}

void main(void){


	for(int region_index = int(gl_LocalInvocationIndex); region_index < REGION_SIZE; region_index += GROUP_SIZE){
		ivec2 coords = getTexelCoord(region_index);
        bool isInside = false;
        if(UseSrcAlphaChannelAsDecision > 0){
            isInside = texelFetch(srcImage, coords, 0).a != 0.0f;
        }else{
            float decision = texelFetch(decisionImage, coords, 0).x;
            isInside = decision > DecisionBoundary;
        }
		regionShared[region_index] = int(isInside);
	}
	
	barrier();
	
	int decision = regionShared[getRegionIndex(ivec2(0, 0))];
	
	int u0 = regionShared[getRegionIndex(ivec2(-1, 0))];
	int u1 = regionShared[getRegionIndex(ivec2(+1, 0))];
	int u2 = regionShared[getRegionIndex(ivec2(0, -1))];
	int u3 = regionShared[getRegionIndex(ivec2(0, +1))];
	
	int neighborsOutsideFlags = 0;
	neighborsOutsideFlags |= int(u0==0) << 0;
	neighborsOutsideFlags |= int(u1==0) << 1;
	neighborsOutsideFlags |= int(u2==0) << 2;
	neighborsOutsideFlags |= int(u3==0) << 3;
	neighborsOutsideFlags |= int(regionShared[getRegionIndex(ivec2(-1, -1))]==0) << 4;
	neighborsOutsideFlags |= int(regionShared[getRegionIndex(ivec2(+1, -1))]==0) << 5;
	neighborsOutsideFlags |= int(regionShared[getRegionIndex(ivec2(+1, +1))]==0) << 6;
	neighborsOutsideFlags |= int(regionShared[getRegionIndex(ivec2(-1, +1))]==0) << 7;
	
	bool isInside = decision!=0;
	bool isOnBorder = isInside && neighborsOutsideFlags > 0;
	
	vec4 color = texelFetch(srcImage, ivec2(gl_GlobalInvocationID), 0);
    if(UseSrcAlphaChannelAsDecision == 0){
        color.a = float(int(isInside));
    }

	imageStore(dstImage, ivec2(gl_GlobalInvocationID), color);
	
	uvec2 indices = prefixSum(uvec2(uint(isInside), uint(isOnBorder)));

	vec2 uv = vec2(gl_GlobalInvocationID) + vec2(0.5f);
	
	if(isOnBorder){
		int64_t n = int64_t(GlobalOffsets.y + indices.y);
		if(n < sceneUniforms.visualHullData.borderPixels.size) {
			BorderPoint v = BorderPoint(vec4(uv, camIndex, neighborsOutsideFlags));
			ArrayStore(BorderPoint, sceneUniforms.visualHullData.borderPixels, n, v);
		}
	}

}

