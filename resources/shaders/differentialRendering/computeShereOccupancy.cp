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
//-- #extension GL_KHR_shader_subgroup_clustered : enable
//-- #extension GL_NV_gpu_shader_fp64 : 				enable
//-- #extension GL_NV_shader_atomic_float64 : 		enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"
#include "../common/SparseGridCommon.h"

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

uniform int level; // 0, 1 or 2

shared uvec2 shared_occupancy[27];

bool is_Occupied(ivec3 offset){
	ivec3 coords = ivec3(gl_LocalInvocationID)+offset+4;
	return checkMask(shared_occupancy[wind3D(coords / 4, 3)], u16vec3(coords & 3));
}

void updateSharedOccupancy(bool occupied){
	uint32_t vote = subgroupBallot(occupied).x;
	if(gl_SubgroupInvocationID == 0){
		shared_occupancy[wind3D(ivec3(1), 3)][gl_SubgroupID] = vote;
	}
	memoryBarrierShared();
	barrier();
}

int getAtlasCoord(ivec3 voxel_p){
	if(any(lessThan(voxel_p, ivec3(0))) || any(
			greaterThanEqual(voxel_p, svo.lods[0].voxels_per_side))){
		return -1;
	}

	isampler3D coarseOccupancy = isampler3D(svo.lods[0].blockDescriptorLevel[0].occupancy.tex);
	isampler3D fineOccupancy = isampler3D(svo.lods[0].blockDescriptorLevel[1].occupancy.tex);

	const ivec3 node_p = voxel_p >> 2;
	const ivec3 coarseAncestry = node_p >> 2;
	const ivec3 fineAncestry = node_p & 3;

	int atlasCoords = texelFetch(coarseOccupancy, coarseAncestry, 0).x;
	if(level == 1){
		return atlasCoords;
	}
	if(atlasCoords >= 0){
		atlasCoords = texelFetch(fineOccupancy, (unpackivec3(atlasCoords) << 2) | fineAncestry, 0).x;
	}
	return atlasCoords;

}

void main() {

	if(level == 0){
		if(gl_LocalInvocationIndex < 27){
			ivec3 c = ivec3(gl_WorkGroupID) + unwind3D(int(gl_LocalInvocationIndex), 3) - 1;
			const bool inside = all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, divUp(svo.lods[0].voxels_per_side, 64)));

			uint64_t occupancy = 0ul;
			if(inside){
				occupancy = fetchCompressedOccupancy(0, level, c);
			}
			shared_occupancy[gl_LocalInvocationIndex] = unpackUint2x32(occupancy);
		}
	}else{

		const BlockDescriptor desc = fetchBlockDescriptor(0, level, int(gl_WorkGroupID.x));
		if(desc.allocated != ALLOCATED){

			if(gl_LocalInvocationIndex == 0){
				int N = int(gl_WorkGroupID.x);
				ArrayStore(uint64_t, svo.lods[0].blockDescriptorLevel[level].compressedSphereOccupancy, N, 0ul);
			}
			return;
		}
		if(gl_LocalInvocationIndex < 27){

			ivec3 c = desc.globalCoords + unwind3D(int(gl_LocalInvocationIndex), 3) - 1;

			const bool inside = any(lessThan(c, ivec3(0))) || any(
					greaterThanEqual(c, divUp(svo.lods[0].voxels_per_side, level == 1 ? 16 : 4)));

			uint64_t occupancy = 0ul;
			if(inside){
				const int atlasCoords = getAtlasCoord(level == 1 ? c * 16 : c * 4);
				if(atlasCoords >= 0){
					occupancy = fetchCompressedOccupancy(0, level, unpackivec3(atlasCoords));
				}
			}
			shared_occupancy[gl_LocalInvocationIndex] = unpackUint2x32(occupancy);
		}
	}
	memoryBarrierShared();
	barrier();

	bool occupied = is_Occupied(ivec3(+0, +0, +0));
	occupied = occupied || is_Occupied(ivec3(-1, +0, +0));
	occupied = occupied || is_Occupied(ivec3(+1, +0, +0));
	updateSharedOccupancy(occupied);

	occupied = occupied || is_Occupied(ivec3(+0, -1, +0));
	occupied = occupied || is_Occupied(ivec3(+0, +1, +0));
	updateSharedOccupancy(occupied);

	occupied = occupied || is_Occupied(ivec3(+0, +0, -1));
	occupied = occupied || is_Occupied(ivec3(+0, +0, +1));
	updateSharedOccupancy(occupied);

	if(gl_LocalInvocationIndex == 0){
		int N = 0;
		if(level == 0){
			const ivec3 atlasCoords = ivec3(gl_WorkGroupID);
			N = wind3D(atlasCoords, svo.lods[0].blockDescriptorLevel[0].compressedOccupancyTextureSide);
		}else{
			N = int(gl_WorkGroupID.x);
		}
		ArrayStore(uint64_t, svo.lods[0].blockDescriptorLevel[level].compressedSphereOccupancy, N,
				packUint2x32(shared_occupancy[wind3D(ivec3(1), 3)]));
	}

}

	
	
