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

//-- layout(std430, binding = 0) buffer AtomicBlock{
int voxels_to_change_counter;
int active_voxels;
//-- };



void main() {

    const int block_id = int(gl_WorkGroupID.x);

    if(!fill_tsdf_block(block_id)){
        return;
    }

    const ivec3 local_coords = ivec3(gl_LocalInvocationID);

    uint validFlags = 0;

    for(int k=0; k<=1; k++){
        for(int j=0; j<=1; j++){
            for(int i=0; i<=1; i++){
                bool insideGrid = false;
                bool inoutFlag = false;
                bool withinVolFlag = false;
                const float tsdf = read_from_tsdf_block(local_coords + ivec3(i, j, k), insideGrid, inoutFlag, withinVolFlag);

                const uint l = wind3D(ivec3(i, j,k)+1, 3);
                validFlags |= uint(insideGrid) << l;
            }
        }
    }

    const uint interpolation_mask = subgroupBallot((validFlags & 0x6C36000) == 0x6C36000).x;
    const bool isVoxelAllocated = (validFlags & 0x2000) == 0x2000;
    int local_count = subgroupAdd(int(isVoxelAllocated));

    if(gl_SubgroupInvocationID == 0u){
        buffer_handle buff = {svo.compressedOccupancyInterpolation.ptr, svo.compressedOccupancyInterpolation.size*2};
        ArrayStore(uint32_t, buff, block_id*2+int(gl_SubgroupID), interpolation_mask);
        atomicAdd(active_voxels, local_count);
    }

}



