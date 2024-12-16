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
//-- #extension GL_NV_shader_subgroup_partitioned : enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"
#include "../common/projection.h"
#include "../common/sampling3D.h"
#include "../common/SparseGridCommon.h"
#include "../common/Exposure.h"

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

//-- layout(std430, binding = 0) restrict readonly buffer DepthBlock{
	float depth_buff[];
//-- };

vec4 visualHullInit(vec3 voxelCenter){

	float NEGATIVE_SDF = -1.0f / 0.0f;
	float POSITIVE_SDF = +1.0f / 0.0f;

	float TSDF = 0;
	float weights = 0;
	vec3 color = vec3(0.0f);

	const int LOD = sceneUniforms.CURRENT_LOD;

	int inside = 0;
	int outside = 0;
	int dontKnow = 0;
	for(int camIndex=0; camIndex<sceneUniforms.NumCameras; camIndex++){

		vec3 proj = project(voxelCenter, camIndex);
		const float voxelDepth = proj.z;
		if(voxelDepth <= 0.0f){
			dontKnow++;
			continue;
		}
		proj.x /= voxelDepth;
		proj.y /= voxelDepth;
		vec2 pixelUV = toPixels(vec2(proj), camIndex, LOD);

		const vec2 image_size = getImageSize(camIndex, LOD);
		if(!isInsideImageRange(pixelUV, image_size)){
			dontKnow++;
			continue;
		}

		const ivec2 pixelUV_int = ivec2(round(pixelUV));
		const ivec2 depthTileUV = pixelUV_int / DEPTHMAP_TILE_WIDTH;
		const ivec2 depthPixelUV = pixelUV_int % DEPTHMAP_TILE_WIDTH;

		const int depthPixelLocalIndex = depthPixelUV.y * DEPTHMAP_TILE_WIDTH + depthPixelUV.x;

		isampler2D occupancy2D = isampler2D(sceneUniforms.lods[LOD].imageData[camIndex].occupancy.tex);
		const int depthTileIndex = texelFetch(occupancy2D, depthTileUV, 0).x;

		if(depthTileIndex == -1){
			outside++;//The voxel projects outside of the image tiles
			continue;
		}

		const int depthPixelGlobalIndex = depthTileIndex * DEPTHMAP_TILE_SIZE + depthPixelLocalIndex;

		const float depth = depth_buff[depthPixelGlobalIndex];
		sampler2D img = sampler2D(sceneUniforms.lods[LOD].imageData[camIndex].texture.tex);
		const vec3 c = vec3(texelFetch(img, pixelUV_int, 0));

		if(!isinf(depth)){
			float tsdf = (depth - voxelDepth) / (sceneUniforms.hyperparameters.TSDFInverseSlope * svo.voxel_size);

			if(tsdf < 0 && abs(tsdf) < abs(NEGATIVE_SDF)){
				NEGATIVE_SDF = tsdf;
			}
			if(tsdf > 0 && abs(tsdf) < abs(POSITIVE_SDF)){
				POSITIVE_SDF = tsdf;
			}

			if(abs(tsdf) <= 1.0f){
				if(tsdf < 0){
					inside++; // behind the depthmap but close: we are inside for sure
				}
				TSDF += tsdf;
				weights += 1.0f;
				color += c;
			}
			if(tsdf >= 0){
				outside++; // in front of the depthmap: outside for sure
			}

		}else{
			outside++; // does not project in the visual hull: outside for sure
		}

	}

	if(weights == 0){
		if(outside > 0){
			TSDF = +1.0f;
		}else{
			TSDF = -1.0f;
		}
	}else{
		TSDF /= weights;
		color /= weights;
	}

	vec4 data;

	if(abs(TSDF) < 0.95f){
		data.x = TSDF;
	}else{
		if(TSDF > 0.0f){
			data.x = POSITIVE_SDF;
		}else{
			data.x = NEGATIVE_SDF;
		}
	}

	data = vec4(data.x, color);
	data = clamp(data, -10.0f, +10.0f);

//    data.x *= sceneUniforms.TSDFInverseSlope;

	return data;
}

void main(void){
	const int block_id = int(gl_WorkGroupID.x);

	const ivec3 atlasCoords = unwind3D(block_id, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide);
	const ivec3 leafAtlasCoords = (atlasCoords << 2) | ivec3(gl_LocalInvocationID);

	const BlockDescriptor descriptor = fetchBlockDescriptor(2, block_id);
	if(descriptor.allocated == NOT_ALLOCATED){
		return;
	}

	const vec3 voxelCenter = toWorldCoord(descriptor.globalCoords * 4 + ivec3(gl_LocalInvocationID) + 0.5f);

	vec4 v = visualHullInit(voxelCenter);

    restrict writeonly image3D voxels = restrict writeonly image3D(svo.tsdf.img);
    imageStore(voxels, leafAtlasCoords, v);

}
