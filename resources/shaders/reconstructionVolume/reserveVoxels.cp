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

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

//-- layout(binding = 0, std430) restrict buffer AtomicsBlock{
	ivec4 data;
//-- };

#include "../common/projection.h"
#include "../common/SparseGridCommon.h"

uniform int RemoveOutsideFOV;
uniform int AllocateBlocks;
uniform int UnreliableVisualHullMode;

bool isPointInsideVisualHull(vec3 point){

	int validCameras = 0;//number of cameras that can see the voxel
	int insideCounter = 0;//number of cameras that found the voxel inside the visual hull
	int outsideCounter = 0;//number of cameras that found the voxel outside the visual hull but inside their field of fiew
	int outsideFieldOfView = 0; // number of cameras that found the voxel outside their field of view

	if(any(greaterThanEqual(point, GetMaxCorner()))){
		return false;
	}

    if(UnreliableVisualHullMode > 0){
        return true;
    }

	for(int camIndex = 0; camIndex < sceneUniforms.NumCameras; camIndex++){

		vec3 proj = project(point, camIndex);
		vec2 NDCCoords = vec2(proj) / proj.z;
		vec2 pixelCoords = toPixels(NDCCoords, camIndex, sceneUniforms.CURRENT_LOD);

			const vec2 image_size = vec2(getImageSize(camIndex, sceneUniforms.CURRENT_LOD));
			if(any(greaterThanEqual(pixelCoords, image_size)) || any(lessThan(pixelCoords, vec2(0)))){
				const int margin = 15;
				if(any(greaterThanEqual(pixelCoords-margin, image_size)) || any(lessThan(pixelCoords+margin, vec2(0)))){
					outsideFieldOfView++;
				}

				continue;
			}

			isampler2D tileOccupancy2D = isampler2D(sceneUniforms.lods[sceneUniforms.CURRENT_LOD].imageData[camIndex].occupancy.tex);

			int depth_tile_id = texelFetch(tileOccupancy2D, ivec2(pixelCoords / DEPTHMAP_TILE_WIDTH), 0).x;
			if(depth_tile_id >= 0){
				insideCounter++;
			}else{
				outsideCounter++;
			}
			validCameras++;

	}

	return outsideCounter < 0.3f * float(sceneUniforms.NumCameras) && validCameras != 0 && (RemoveOutsideFOV==0 || outsideFieldOfView==0);
}


shared int sharedOffsets[gl_NumSubgroups];
shared uint sharedMask[gl_NumSubgroups];
shared int group_total;
shared int group_coarse_offset;

void main(void){

	bool ok = false;
	if(all(lessThan(ivec3(gl_GlobalInvocationID)*4, svo.voxels_per_side))) {
		const vec3 gridCoord = (vec3(gl_GlobalInvocationID) + 0.5f) * 4.0f;
		const vec3 world_pos = toWorldCoord(gridCoord);
		ok = isPointInsideVisualHull(world_pos);
	}

	int subgroup_offset = subgroupExclusiveAdd(int(ok));
	uint subgroup_mask = subgroupBallot(ok).x;

	if(gl_SubgroupInvocationID == gl_SubgroupSize-1){
		sharedOffsets[gl_SubgroupID] = subgroup_offset + int(ok);
		sharedMask[gl_SubgroupID] = subgroup_mask;
	}
	barrier();
	memoryBarrierShared();
	if(gl_LocalInvocationIndex == 0){
		ivec2 subgroup_total = ivec2(sharedOffsets[0], sharedOffsets[1]);
		group_total = subgroup_total.x + subgroup_total.y;
		if(group_total > 0){
			group_coarse_offset = atomicAdd(data.x, 1);
			int current_accumulation = atomicAdd(data.y, group_total);
			sharedOffsets[0] = current_accumulation;
			sharedOffsets[1] = subgroup_total.x + current_accumulation;
		}
	}
	barrier();
	memoryBarrierShared();

	if(group_total == 0 || AllocateBlocks == 0){
		return;
	}

	const int offset = sharedOffsets[gl_SubgroupID] + subgroup_offset;
	const int atlasCoordsFine = packivec3(unwind3D(offset, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide));
	const int atlasCoordsCoarse = packivec3(unwind3D(group_coarse_offset, svo.blockDescriptorLevel[1].compressedOccupancyTextureSide));
	const ivec3 coordsFine = (unpackivec3(atlasCoordsCoarse) << 2) | ivec3(gl_LocalInvocationID);

	if(gl_LocalInvocationIndex == 0){
		imageStore(iimage3D(svo.blockDescriptorLevel[0].occupancy.img), ivec3(gl_WorkGroupID), ivec4(atlasCoordsCoarse, 0, 0, 0));
		setCompressedOccupancy(0, ivec3(gl_WorkGroupID) >> 2, ivec3(gl_WorkGroupID) & 3, true);

		atomicAdd(svo.blockDescriptorLevel[1].free_blocks_count, -1);
		atomicAdd(svo.blockDescriptorLevel[2].free_blocks_count, -group_total);

	}

	if(ok){
		imageStore(iimage3D(svo.blockDescriptorLevel[1].occupancy.img), coordsFine, ivec4(atlasCoordsFine, 0, 0, 0));
	}

//	setCompressedOccupancy(0, 1, coordsFine >> 2, ivec3(gl_LocalInvocationID), true);

	if(gl_LocalInvocationIndex == 0){
		const uint64_t mask = packUint2x32(uvec2(sharedMask[0], sharedMask[1]));
		const int K = wind3D(coordsFine >> 2, svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
		ArrayStore(uint64_t, svo.blockDescriptorLevel[1].compressedOccupancy, K, mask);
		ArrayStore(BlockDescriptor, svo.blockDescriptorLevel[1].blocks, K, BlockDescriptor(ivec3(gl_WorkGroupID), ALLOCATED));

		const int capacity = svo.blockDescriptorLevel[1].capacity;
		ArrayStore(int, svo.blockDescriptorLevel[1].free_blocks_array, capacity-1 - K, -1);
	}

	if(ok){
		ArrayStore(uint64_t, svo.blockDescriptorLevel[2].compressedOccupancy, offset, uint64_t(-1));

		ArrayStore(BlockDescriptor, svo.blockDescriptorLevel[2].blocks, offset, BlockDescriptor(ivec3(gl_GlobalInvocationID), ALLOCATED));

		const int capacity = svo.blockDescriptorLevel[2].capacity;
		ArrayStore(int, svo.blockDescriptorLevel[2].free_blocks_array, capacity-1 - offset, -1);
	}

}
