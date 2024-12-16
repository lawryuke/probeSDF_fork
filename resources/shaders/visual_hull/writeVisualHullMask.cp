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
//-- #extension GL_KHR_shader_subgroup_vote : enable
//-- #extension GL_KHR_shader_subgroup_ballot : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"

//-- layout(local_size_x = DEPTHMAP_TILE_WIDTH, local_size_y = DEPTHMAP_TILE_WIDTH, local_size_z = 1) in;


#include "../common/projection.h"

//-- layout(std430, binding = 0) restrict buffer AtomicBlock {
	uint GlobalTileCounter[];
//-- };

uniform int camIndex;
uniform int LOD;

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
	
	ivec2 uv = ivec2(gl_GlobalInvocationID);
	
	/*-- layout(rg32ui) restrict --*/ uimage2D compressed_occupancy =
            /*-- layout(rg32ui) restrict --*/ uimage2D(sceneUniforms.visualHullData.handles[camIndex].compressed_occupancy.img);

	bool currentlyInsideVisualHull = false;
	float alpha = 0.0f;
	float weights = 0.0f;
	const int H = 4;
	for(int j=-H; j<=+H; j++){
		for(int i=-H; i<=+H; i++){
			const ivec2 samplingCoords = uv + ivec2(i, j);
			const ivec2 globalSamplingCoords = samplingCoords / DEPTHMAP_TILE_WIDTH;
			const ivec2 localSamplingCoords = samplingCoords % DEPTHMAP_TILE_WIDTH;
					
			uvec2 data = uvec2(imageLoad(compressed_occupancy, globalSamplingCoords));
			int k = (localSamplingCoords.y % 4) * DEPTHMAP_TILE_WIDTH + localSamplingCoords.x;
	
			bool insideVisualHull = ((localSamplingCoords.y >= 4 ? data.y : data.x) & (1<<k)) != 0;
			
			if(i==0 && j==0){
				currentlyInsideVisualHull = insideVisualHull;
			}
			
			float weight = exp(-(i*i+j*j) / (H*H));
			if(insideVisualHull){
				alpha += weight;
			}
			weights += weight;
		}
	}
	alpha = clamp(2.0f * alpha / weights, 0.0f, 1.0f);
	
	if(currentlyInsideVisualHull){
		alpha = 1.0f;
	}
	
	vec4 color = texelFetch(sampler2D(sceneUniforms.lods[LOD].imageData[camIndex].texture.tex), uv, 0);
	color.a = alpha;
	imageStore(restrict writeonly image2D(sceneUniforms.lods[LOD].imageData[camIndex].texture.img), uv, color);

	int validPixels = groupAdd(int(alpha > 0.0f));
	
	if(validPixels > 0){
		if(gl_LocalInvocationIndex == 0){
			offset = int(atomicAdd(GlobalTileCounter[camIndex], 1u));

			if(offset < sceneUniforms.lods[LOD].tileDescriptors2D.size){
				TileDescriptor2D desc = TileDescriptor2D(i16vec2(gl_WorkGroupID), int16_t(validPixels), int16_t(camIndex));
				ArrayStore(TileDescriptor2D, sceneUniforms.lods[LOD].tileDescriptors2D, offset, desc);
			}

			/*-- layout(r32i) restrict writeonly --*/ iimage2D occupancyImage = /*-- layout(r32i) restrict writeonly --*/ iimage2D(sceneUniforms.lods[LOD].imageData[camIndex].occupancy.img);
			imageStore(occupancyImage, ivec2(gl_WorkGroupID), ivec4(offset, 0, 0, 0));

		}

		memoryBarrierShared();
		barrier();

		int64_t n = int64_t(offset * DEPTHMAP_TILE_SIZE + gl_LocalInvocationIndex);
		if(n < sceneUniforms.lods[LOD].tiles2D.size){
			ArrayStore(f16vec4, sceneUniforms.lods[LOD].tiles2D, n, f16vec4(color));
		}
	}
	
}

