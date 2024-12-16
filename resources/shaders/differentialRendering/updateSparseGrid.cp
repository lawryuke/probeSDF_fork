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

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

#include "../common/SparseGridUpdate.h"

uniform int AllocateOrDelete; // 1 to allocate, 0 to delete
uniform float allocationThreshold;

//-- layout(std430, binding = 0) buffer AtomicBlock{
int voxels_to_change_counter;
int active_voxels;
//-- };
//-- layout(std430, binding = 1) buffer VoxelsBlock{
ivec4 voxels_to_change[];
//-- };

void markVoxelToChange(ivec3 gridCoord, float tsdf, bool shouldChange){

	const int localIndex = subgroupExclusiveAdd(int(shouldChange));

	int globalIndex=0;
	if(gl_SubgroupInvocationID == 31) {
		const int subgroupTotal = localIndex + int(shouldChange);
		if(subgroupTotal > 0){
			globalIndex = atomicAdd(voxels_to_change_counter, subgroupTotal);
		}
	}
	globalIndex = subgroupBroadcast(globalIndex, 31);

	const int index = globalIndex + localIndex;
	if(shouldChange) {
		voxels_to_change[index] = ivec4(gridCoord, floatBitsToInt(tsdf));
	}

}

void main() {

    const int block_id = int(gl_WorkGroupID.x);

    if(!fill_tsdf_block(block_id)){
        return;
    }

    const ivec3 local_coords = ivec3(gl_LocalInvocationID);

    uint insideFlags = 0;
    uint validFlags = 0;
    uint gtzFlags = 0;
    uint bigFlags = 0;
    uint smallFlags = 0;
    uint withinVolFlags = 0;
    int oppositeSignNeighbors = 0;

    const float centerTSDF = shared_tsdf_block[wind3D(local_coords + 2, 8)];

    const float eps = 1.25f;

    for(int k=-2; k<=2; k++){
        for(int j=-2; j<=2; j++){
            for(int i=-2; i<=2; i++){
                bool insideGrid = false;
                bool inoutFlag = false;
                bool withinVolFlag = false;
                const float tsdf = read_from_tsdf_block(local_coords + ivec3(i, j, k), insideGrid, inoutFlag, withinVolFlag);

                if(i>=-1 && i<=1 && j>=-1 && j<=1 && k>=-1 && k<=1){
                    const uint l = wind3D(ivec3(i, j,k)+1, 3);
                    insideFlags |= uint(inoutFlag) << l;
                    validFlags |= uint(insideGrid) << l;
                    gtzFlags |= uint(tsdf >= 0.0f) << l;
                    bigFlags |= uint(abs(tsdf) > eps*allocationThreshold) << l;
                    smallFlags |= uint(abs(tsdf) < allocationThreshold) << l;
                    withinVolFlags |= uint(withinVolFlag) << l;
                }

                if(insideGrid && sign(centerTSDF) != sign(tsdf)){
                    oppositeSignNeighbors += int(sign(centerTSDF) != sign(tsdf));
                }
            }
        }
    }


    const bool isVoxelAllocated = (validFlags & 0x2000) == 0x2000;

    bool shouldChange = false;
    ivec3 offset = ivec3(0);
    if(isVoxelAllocated){
        const int validNeighbors = bitCount(validFlags & 0x415410);
        if(AllocateOrDelete == 0){
            // test for deletion
            const bool tooBig = (bigFlags & 0x2000) == 0x2000;
            const bool smallNeighbors = (smallFlags & validFlags) != 0;
            const bool alone = validNeighbors <= 1;
            shouldChange = (tooBig && !smallNeighbors && oppositeSignNeighbors==0) || alone;

        }else{
            // test for allocation
            const bool tooSmall = (smallFlags & 0x2000) == 0x2000;
            const uint candidatesFlags = (~validFlags) & 0x415410 & withinVolFlags;
            const int index = findLSB(candidatesFlags);
            shouldChange = validNeighbors < 6 && tooSmall && index != -1 && bool(centerTSDF < 0.0f) == bool((insideFlags >> index) & 1);

            offset = unwind3D(index, 3) - 1;

        }
    }

    subgroupBarrier();

    const BlockDescriptor blockDescriptor = fetchBlockDescriptor(2, block_id);
    const ivec3 gridCoord = blockDescriptor.globalCoords * 4 + local_coords;
    markVoxelToChange(gridCoord + offset, centerTSDF * 1.05f + sign(centerTSDF) * 0.05f, shouldChange);

}



