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

#include "../common/GPUCommonTypes.h"
#include "../common/projection.h"

//-- layout(local_size_x = DEPTHMAP_TILE_WIDTH, local_size_y = DEPTHMAP_TILE_WIDTH, local_size_z = 1) in;

uniform int segmentationPyramidLevel;

//-- layout(std430, binding = 0) restrict writeonly buffer DepthBlock{
	float depth_buff[];
//-- };

float averageDepths(ivec2 pixel, int camIndex){
	const int LOD = segmentationPyramidLevel;

	const int s = 1 <<(sceneUniforms.CURRENT_LOD - segmentationPyramidLevel);

	float averageDepth = 0;
	float minDepth = +1.0f / 0.0f;
	float weights = 0;
	for(int j=0; j<s; j++){
		for(int i=0; i<s; i++){
			const ivec2 visualHullPixel = pixel * s + ivec2(i, j);
			const ivec2 depthTileUV = visualHullPixel / DEPTHMAP_TILE_WIDTH;
			const ivec2 depthPixelUV = visualHullPixel % DEPTHMAP_TILE_WIDTH;

			const int depthPixelLocalIndex = depthPixelUV.y * DEPTHMAP_TILE_WIDTH + depthPixelUV.x;

			isampler2D occupancy2D = isampler2D(sceneUniforms.visualHullData.handles[camIndex].occupancy.tex);
			const int depthTileIndex = texelFetch(occupancy2D, depthTileUV, 0).r;

			if(depthTileIndex == -1){
				continue;
			}

			const int depthPixelGlobalIndex = depthTileIndex * DEPTHMAP_TILE_SIZE + depthPixelLocalIndex;

			const float depth = ArrayLoad(float, sceneUniforms.visualHullData.tiles_depth2D, depthPixelGlobalIndex, 10.0f);

			if(depth == 0.0){
				continue;
			}

			minDepth = min(minDepth, depth);

			float w = 1;//1.0f / (i*i + j*j);
			averageDepth += depth * w;
			weights += w;

		}
	}

	return minDepth;
//	return weights == 0 ? 0.0f : averageDepth / weights;
}

void main(void){
	const int depthTileIndex = int(gl_WorkGroupID.x);
	TileDescriptor2D desc = ArrayLoad(TileDescriptor2D, sceneUniforms.lods[sceneUniforms.CURRENT_LOD].tileDescriptors2D,
                                      depthTileIndex, default_TileDescriptor2D());

	ivec2 pixel = desc.tileCoords * DEPTHMAP_TILE_WIDTH + ivec2(gl_LocalInvocationID);

	const float depth = averageDepths(pixel, desc.camIndex);

	const int n = depthTileIndex * DEPTHMAP_TILE_SIZE + int(gl_LocalInvocationIndex);
	depth_buff[n] = depth;
	
}
