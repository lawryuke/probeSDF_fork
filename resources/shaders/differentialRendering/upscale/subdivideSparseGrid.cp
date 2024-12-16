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
//-- #extension GL_KHR_shader_subgroup_clustered : enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../../common/GPUCommonTypes.h"

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4*8) in;

//-- layout(binding = 0, std430) restrict buffer AtomicsBlock{
	ivec4 data;
//-- };

#include "../../common/projection.h"
#include "../../common/SparseGridCommon.h"
#include "../../common/sampling3D.h"
#include "../../common/PrevLOD.h"

uniform int AllocateBlocks;

shared ivec2 shared_group_ExclusiveAdd_ivec2[gl_NumSubgroups];
shared ivec2 shared_group_total;
shared ivec2 current_total;


ivec2 reduce(const ivec2 v){

	const ivec2 w = subgroupExclusiveAdd(v);
	if(gl_SubgroupInvocationID == 31){
		shared_group_ExclusiveAdd_ivec2[gl_SubgroupID] = w + v;
	}

	barrier();

	if(gl_SubgroupID == 0){
		const ivec2 v2 = gl_SubgroupInvocationID < gl_NumSubgroups ? shared_group_ExclusiveAdd_ivec2[gl_SubgroupInvocationID] : ivec2(0);
		const ivec2 w2 = subgroupExclusiveAdd(v2);
		shared_group_ExclusiveAdd_ivec2[gl_SubgroupInvocationID] = w2;
		shared_group_total = w2 + v2;
	}

	barrier();

	return shared_group_ExclusiveAdd_ivec2[gl_SubgroupID] + w;
}


void main(void){


	const ivec3 sub_block_coords = ivec3(gl_LocalInvocationID) % 4;
	const ivec3 upper_block_coord = unwind3D(int(gl_LocalInvocationID.z/4), 2);

	// count the number of coarse blocks and fine blocks needed for the current lod
	// 1 group per coarse block of the previous lod
	// 1 thread per fine block of the current lod
	const int coarse_block_id = int(gl_WorkGroupID.x);
	BlockDescriptor coarseDescriptor = fetchPrevBlockDescriptor(1, coarse_block_id);

    if(coarseDescriptor.allocated != ALLOCATED){
        return;
    }

	bool coarse_block_ok = false;
	{
		const uint64_t mask = fetchPrevCompressedOccupancy(1, coarse_block_id);
		// check that at least one of the 8 voxels blocks are used
		for(int i=0; i<8; i++){
			const ivec3 subCoords = upper_block_coord * 2 + (ivec3(i >> 0, i >> 1, i >> 2) & 1);
			coarse_block_ok = coarse_block_ok || checkMask(mask, subCoords);
		}
	}

	bool fine_block_ok = false;
	if(coarse_block_ok){
		const ivec3 c = unwind3D(coarse_block_id, previousLOD.blockDescriptorLevel[1].compressedOccupancyTextureSide);
		const int atlasCoords = texelFetch(isampler3D(previousLOD.blockDescriptorLevel[1].occupancy.tex),
				c * 4 + (upper_block_coord * 4 + sub_block_coords) / 2, 0).x;

		if(atlasCoords >= 0){
			const int fine_block_id = wind3D(unpackivec3(atlasCoords), previousLOD.blockDescriptorLevel[2].compressedOccupancyTextureSide);

			// check that at least one of the 8 voxels are used
			const uint64_t voxel_mask = fetchPrevCompressedOccupancy(2, fine_block_id);
			for(int i=0; i<8; i++){
				const ivec3 subCoords = ivec3(sub_block_coords&1) * 2 + (ivec3(i >> 0, i >> 1, i >> 2) & 1);
				const bool ok = checkMask(voxel_mask, subCoords);
				fine_block_ok = fine_block_ok || ok;
			}
		}
	}

	const bool firstInCoarseBlock = gl_LocalInvocationIndex % 64 == 0;
	const ivec2 exclusive_add_result = reduce(ivec2(int(coarse_block_ok), int(fine_block_ok)));


	if(gl_LocalInvocationIndex == 0){
        current_total.x = atomicAdd(data.x, shared_group_total.x / 64);
		current_total.y = atomicAdd(data.y, shared_group_total.y);
	}

	if(AllocateBlocks == 0){
		return;
	}

	if(gl_LocalInvocationIndex == 0){
		atomicAdd(svo.blockDescriptorLevel[1].free_blocks_count, -shared_group_total.x/64);
		atomicAdd(svo.blockDescriptorLevel[2].free_blocks_count, -shared_group_total.y);
	}


	barrier();

	if(!coarse_block_ok){
		return;
	}

	const ivec2 offsets = current_total + ivec2(exclusive_add_result.x / 64, exclusive_add_result.y);
	const int atlasCoordsFine = packivec3(unwind3D(offsets.y, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide));
	const int atlasCoordsCoarse = packivec3(unwind3D(offsets.x, svo.blockDescriptorLevel[1].compressedOccupancyTextureSide));
	const ivec3 coordsFine = unpackivec3(atlasCoordsCoarse) * 4 + sub_block_coords;

	const ivec3 globalCoordsCoarse = coarseDescriptor.globalCoords * 2 + upper_block_coord;



	if(firstInCoarseBlock){
		imageStore(iimage3D(svo.blockDescriptorLevel[0].occupancy.img), globalCoordsCoarse, ivec4(atlasCoordsCoarse, 0, 0, 0));
		setCompressedOccupancy(0, globalCoordsCoarse >> 2, globalCoordsCoarse & 3, true);

		ArrayStore(BlockDescriptor, svo.blockDescriptorLevel[1].blocks, offsets.x, BlockDescriptor(globalCoordsCoarse, ALLOCATED));

		const int capacity = svo.blockDescriptorLevel[1].capacity;
		ArrayStore(int, svo.blockDescriptorLevel[1].free_blocks_array, capacity-1 - offsets.x, -1);
	}

	if(fine_block_ok){
		imageStore(iimage3D(svo.blockDescriptorLevel[1].occupancy.img), coordsFine, ivec4(atlasCoordsFine, 0, 0, 0));
		setCompressedOccupancy(1, offsets.x, sub_block_coords, true);

		ArrayStore(uint64_t, svo.blockDescriptorLevel[2].compressedOccupancy, offsets.y, uint64_t(-1));
		ArrayStore(BlockDescriptor, svo.blockDescriptorLevel[2].blocks, offsets.y, BlockDescriptor(globalCoordsCoarse * 4 + sub_block_coords, ALLOCATED));

		const int capacity = svo.blockDescriptorLevel[2].capacity;
		ArrayStore(int, svo.blockDescriptorLevel[2].free_blocks_array, capacity-1 - offsets.y, -1);
	}


}
