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

//-- layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;

uniform int LEVEL;

#include "../../common/projection.h"
#include "../../common/SparseGridCommon.h"
#include "../../common/PrevLOD.h"

shared int subgroup_sums[32];

int prefixSum(bool ok, const int capacity, int* const stack_ptr){

    int local_offset = subgroupExclusiveAdd(int(ok));

    if(gl_SubgroupInvocationID == 31){
        subgroup_sums[gl_SubgroupID] = local_offset + int(ok);
    }

    barrier();

    if(gl_SubgroupID == 0){

        int subgroup_offset = subgroupExclusiveAdd(subgroup_sums[gl_SubgroupInvocationID]);
        int globalOffset = 0;
        if(gl_SubgroupInvocationID == 31){
            int groupTotal = subgroup_offset + subgroup_sums[gl_SubgroupInvocationID];
            globalOffset = capacity - atomicAdd(stack_ptr, -groupTotal);
        }
        globalOffset = subgroupBroadcast(globalOffset, 31);

        subgroup_sums[gl_SubgroupInvocationID] = globalOffset + subgroup_offset;
    }

    barrier();

    return local_offset + subgroup_sums[gl_SubgroupID];
}

void main(void){

    // one thread per allocated tile

    const int prevBlockID = int(gl_GlobalInvocationID.x);

    bool allocated = false;

    BlockDescriptor desc;
    desc.allocated = NOT_ALLOCATED;
    desc.globalCoords = ivec3(0);

    uint64_t compressedOccupancyMask = 0UL;
    uint64_t inOutFlagsMask = 0UL;

    const int oldCapacity = previousLOD.blockDescriptorLevel[LEVEL].capacity;
    const int newCapacity = svo.blockDescriptorLevel[LEVEL].capacity;

    if(prevBlockID < oldCapacity){
        desc = fetchPrevBlockDescriptor(LEVEL, prevBlockID);
        compressedOccupancyMask = fetchPrevCompressedOccupancy(LEVEL, prevBlockID);
        inOutFlagsMask = fetchPrevInOutFlags(LEVEL, prevBlockID);
    }

    int* const stack_ptr = svo.blockDescriptorLevel[LEVEL].free_blocks_count;
    int newBlockID = prefixSum(desc.allocated != NOT_ALLOCATED, newCapacity, stack_ptr);

    if(desc.allocated != NOT_ALLOCATED){
        // store the block

        if(LEVEL == 1){
            setCompressedOccupancy(0, desc.globalCoords >> 2, desc.globalCoords & 3, true);
        }

        ArrayStore(uint64_t, svo.blockDescriptorLevel[LEVEL].compressedOccupancy, newBlockID, compressedOccupancyMask);
        ArrayStore(uint64_t, svo.blockDescriptorLevel[LEVEL].inoutFlags, newBlockID, inOutFlagsMask);
        ArrayStore(BlockDescriptor, svo.blockDescriptorLevel[LEVEL].blocks, newBlockID, desc);
        ArrayStore(int, svo.blockDescriptorLevel[LEVEL].free_blocks_array, newCapacity - 1 - newBlockID, -1);

        // write in the occupancy texture of the previous level
        const int atlasCoords = packivec3(unwind3D(newBlockID, svo.blockDescriptorLevel[LEVEL].compressedOccupancyTextureSide));

        if(LEVEL == 1){
            const ivec3 coordsCoarse = desc.globalCoords;
            imageStore(iimage3D(svo.blockDescriptorLevel[LEVEL-1].occupancy.img), coordsCoarse, ivec4(atlasCoords, 0, 0, 0));
        }else{// LEVEL == 2
            const int atlasCoordsCoarse = imageLoad(/*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[LEVEL-2].occupancy.img), desc.globalCoords / 4).x;
            const ivec3 coordsFine = unpackivec3(atlasCoordsCoarse) * 4 + (desc.globalCoords % 4);
            imageStore(iimage3D(svo.blockDescriptorLevel[LEVEL-1].occupancy.img), coordsFine, ivec4(atlasCoords, 0, 0, 0));
        }

    }


}
