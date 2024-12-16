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

#include "../common/SceneUniforms.h"
#include "../common/SparseGridCommon.h"

//-- layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;

uniform int voxelsToChange;
uniform int AllocateOrDelete; // 1 to allocate, 0 to delete
uniform int Stage;

// Allocation is split into 3 stages
const int Stage_Coarse = 0;
const int Stage_Fine = 1;
const int Stage_Voxels = 2;

//-- layout(std430, binding = 0) buffer AtomicBlock{
int voxels_to_change_counter;
int active_voxels;
//-- };
//-- layout(std430, binding = 1) buffer VoxelsBlock{
ivec4 voxels_to_change[];
//-- };



int stack_pop(volatile int* count, int s){
    int old_count = *count;

    int assumed;
    do{
        assumed = old_count;
        if(assumed < s){
            return -1;
        }
        old_count = atomicCompSwap(count, assumed, assumed - s);
    }while(assumed != old_count);

    return old_count - s;
}
int stack_push(volatile int* count, int s){
    return atomicAdd(count, s);
}


const int LOCK = -5;
const int LOCKED_BLOCKS_FAILED = -7;

void allocateBlock(
        const ivec3 coord,
        const ___in BlockDescriptorLevel blockDescriptorLevel,
        restrict volatile /*-- layout(r32i) --*/iimage3D atlasImage,
        ___out int atlasCoords,
        ___out bool isAllocationSuccessful,
        float tsdf)
{

    isAllocationSuccessful = false;
    atlasCoords = imageLoad(atlasImage, coord).x;

    if(atlasCoords >= 0){
        return; // the tile is already allocated
    }

    const int old = imageAtomicCompSwap(atlasImage, coord, NOT_ALLOCATED, LOCK);

    if(old != NOT_ALLOCATED){
        return; // somone else has the lock, give up
    }
    // we have the lock on this 3D tile
    atlasCoords = NOT_ALLOCATED;

    // pop the stack of free block indices
    int stack_ptr = stack_pop((volatile int*)blockDescriptorLevel.free_blocks_count, 1);

    if(stack_ptr >= 0){
        // the stack is not empty, we're good
        const int block_index = ArrayLoad(int, blockDescriptorLevel.free_blocks_array, stack_ptr, -1);
        ArrayStore(int, blockDescriptorLevel.free_blocks_array, stack_ptr, -1);
        atlasCoords = packivec3(unwind3D(block_index, blockDescriptorLevel.compressedOccupancyTextureSide));
        ArrayStore(uint64_t, blockDescriptorLevel.inoutFlags, block_index, (tsdf < 0.0f ? -1UL : 0UL));
        isAllocationSuccessful = true;
        imageAtomicExchange(atlasImage, coord, atlasCoords); // write atlas coord to release the lock
    }else{
        // keep locked, hint that we couldn't allocate the block
        imageAtomicExchange(atlasImage, coord, LOCKED_BLOCKS_FAILED);
    }


}

void allocateVoxel(ivec3 gridCoord, float tsdf){
    // A given voxel can be allocated by multiple threads at the same time

    // Coord layout
    // 0b 00 00 00 00
    //            |voxel coords
    //         |fine Occupancy coords
    //      |coarse occupancy coords

    const ivec3 coarseBlockCoord = gridCoord >> 4;

    if(Stage == Stage_Coarse){
        int atlasCoords;
        bool isAllocationSuccessful;
        allocateBlock(coarseBlockCoord,
                      svo.blockDescriptorLevel[1],
                /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img),
                      atlasCoords,
                      isAllocationSuccessful, tsdf);

        if(atlasCoords < 0){
            return;//couldn't allocate
        }

        if(isAllocationSuccessful) { // A block has been allocated
            const int block_index = wind3D(unpackivec3(atlasCoords), svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);

            // mark the block as being allocated
            BlockDescriptor descriptor;
            descriptor.globalCoords =  gridCoord >> 4;
            descriptor.allocated = ALLOCATED;
            ArrayStore(BlockDescriptor, svo.blockDescriptorLevel[1].blocks, block_index, descriptor);

            setCompressedOccupancy(0,
                                   coarseBlockCoord >> 2,
                                   coarseBlockCoord & 3, true);
            setInOutFlag(0,
                         coarseBlockCoord >> 2,
                         coarseBlockCoord & 3, tsdf < 0.0f);
        }
    }else if(Stage == Stage_Fine){

        int atlasCoords = imageLoad(restrict volatile /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img), coarseBlockCoord).x;

        if(atlasCoords == NOT_ALLOCATED){
            return;
        }else if(atlasCoords == LOCKED_BLOCKS_FAILED){
            // unlock and return
            imageAtomicExchange(/*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img), coarseBlockCoord, NOT_ALLOCATED);
            return;
        }

        const ivec3 fineBlockCoord = (unpackivec3(atlasCoords) << 2) | ((gridCoord >> 2) & 3);
        bool isAllocationSuccessful;
        allocateBlock(fineBlockCoord,
                      svo.blockDescriptorLevel[2],
                /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[1].occupancy.img),
                      atlasCoords,
                      isAllocationSuccessful, tsdf);

        if(atlasCoords < 0){
            return;//couldn't allocate
        }

        if(isAllocationSuccessful) { // A block has been allocated
            const int block_index = wind3D(unpackivec3(atlasCoords), svo.blockDescriptorLevel[2].compressedOccupancyTextureSide);

            // mark the block as being allocated
            BlockDescriptor descriptor;
            descriptor.globalCoords =  gridCoord >> 2;
            descriptor.allocated = ALLOCATED;
            ArrayStore(BlockDescriptor, svo.blockDescriptorLevel[2].blocks, block_index, descriptor);

            setCompressedOccupancy(1,
                                   fineBlockCoord >> 2,
                                   fineBlockCoord & 3, true);
            setInOutFlag(1,
                         fineBlockCoord >> 2,
                         fineBlockCoord & 3, tsdf < 0.0f);
        }
    }else if(Stage == Stage_Voxels){

        int atlasCoords0 = imageLoad(restrict volatile /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img), coarseBlockCoord).x;

        if(atlasCoords0 == NOT_ALLOCATED){
            // failed to allocate
            return;
        }else if(atlasCoords0 < 0){
            // sanity check, this shouldn't happen
            reportBufferError(__LINE__, 0, 0, ivec4(atlasCoords0, coarseBlockCoord));
            return;
        }

        const ivec3 fineBlockCoord = (unpackivec3(atlasCoords0) << 2) | ((gridCoord >> 2) & 3);
        int atlasCoords1 = imageLoad(restrict volatile /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[1].occupancy.img), fineBlockCoord).x;

        if(atlasCoords1 == NOT_ALLOCATED){
            // failed to allocate
            return;
        }else if(atlasCoords1 == LOCKED_BLOCKS_FAILED){
            // unlock and return
            int old = imageAtomicExchange(restrict volatile /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[1].occupancy.img), fineBlockCoord, NOT_ALLOCATED);

            if(old == LOCKED_BLOCKS_FAILED){
                // check if the coarse block is empty
                const uint64_t mask1 = fetchCompressedOccupancy(1, fineBlockCoord >> 2);
                if(mask1 == 0){
                    // the coarse block is empty
                    old = imageAtomicExchange(restrict volatile /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img), coarseBlockCoord, NOT_ALLOCATED);
                    if(old == atlasCoords0){
                        const int K1 = wind3D(fineBlockCoord >> 2, svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
                        pushFreeBlockStack(svo.blockDescriptorLevel[1], K1);

                        const uint64_t mask0 = setCompressedOccupancy(0, coarseBlockCoord >> 2, coarseBlockCoord & 3, false);
                        setInOutFlag(0, coarseBlockCoord >> 2, coarseBlockCoord & 3, tsdf < 0.0f);

                        {
                            const int block_index = wind3D(unpackivec3(atlasCoords0), svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
                            BlockDescriptor descriptor;
                            descriptor.globalCoords =  gridCoord >> 4;
                            descriptor.allocated = NOT_ALLOCATED;
                            ArrayStore(BlockDescriptor, svo.blockDescriptorLevel[1].blocks, block_index, descriptor);
                        }
                    }
                }
            }

            return;
        }else if(atlasCoords1 < 0){
            // should not happen
            reportBufferError(__LINE__, 0, 0, ivec4(atlasCoords1, coarseBlockCoord));
            return;
        }


        const ivec3 voxelCoord = (unpackivec3(atlasCoords1) << 2) | ((gridCoord >> 0) & 3);
        setCompressedOccupancy(2,
                               voxelCoord >> 2,
                               voxelCoord & 3, true);
        setInOutFlag(2,
                     voxelCoord >> 2,
                     voxelCoord & 3, tsdf < 0.0f);

        imageStore(image3D(svo.tsdf.img), voxelCoord, vec4(tsdf, 0, 0, 0));
        imageStore(image3D(svo.convolved_tsdf.img), voxelCoord, vec4(tsdf, 0, 0, 0));
        imageStore(image3D(svo.convolved_tsdf2.img), voxelCoord, vec4(tsdf, 0, 0, 0));
        imageStore(image3D(svo.adam_g1.img), voxelCoord, vec4(0));
        imageStore(image3D(svo.adam_g2.img), voxelCoord, vec4(0));

    }


}

void deleteVoxel(ivec3 gridCoord, float tsdf){
    // Coord layout
    // 0b 00 00 00 00
    //            |voxel coords
    //         |fine Occupancy coords
    //      |coarse occupancy coords

    restrict /*-- layout(r32i) --*/ iimage3D coarseOccupancy = /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img);
    restrict /*-- layout(r32i) --*/ iimage3D fineOccupancy = /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[1].occupancy.img);

    const ivec3 coarseBlockCoord = gridCoord >> 4;
    const int atlasCoords0 = imageLoad(coarseOccupancy, coarseBlockCoord).x;
    const ivec3 fineBlockCoord = (unpackivec3(atlasCoords0) << 2) | ((gridCoord >> 2) & 3);
    const int atlasCoords1 = imageLoad(fineOccupancy, fineBlockCoord).x;
    const ivec3 voxelCoord = (unpackivec3(atlasCoords1) << 2) | ((gridCoord >> 0) & 3);

    const uint64_t mask2 = setCompressedOccupancy(2, voxelCoord >> 2, voxelCoord & 3, false);
    setInOutFlag(2, voxelCoord >> 2, voxelCoord & 3, tsdf < 0.0f);

    imageStore(image3D(svo.tsdf.img), voxelCoord, vec4(0));
    imageStore(image3D(svo.convolved_tsdf.img), voxelCoord, vec4(0));
    imageStore(image3D(svo.convolved_tsdf2.img), voxelCoord, vec4(0));
    imageStore(image3D(svo.voxels_colors.img), voxelCoord, vec4(0));
    imageStore(image3D(svo.convolved_voxels_colors.img), voxelCoord, vec4(0));

    if(mask2 != 0UL){
        return;
    }

    const int K2 = wind3D(voxelCoord >> 2, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide);
    pushFreeBlockStack(svo.blockDescriptorLevel[2], K2);

    const uint64_t mask1 = setCompressedOccupancy(1, fineBlockCoord >> 2, fineBlockCoord & 3, false);
    setInOutFlag(1, fineBlockCoord >> 2, fineBlockCoord & 3, tsdf < 0.0f);
    imageAtomicExchange(fineOccupancy, fineBlockCoord, NOT_ALLOCATED);

    {
        const int block_index = wind3D(unpackivec3(atlasCoords1), svo.blockDescriptorLevel[2].compressedOccupancyTextureSide);
        BlockDescriptor descriptor;
        descriptor.globalCoords =  gridCoord >> 2;
        descriptor.allocated = NOT_ALLOCATED;
        ArrayStore(BlockDescriptor, svo.blockDescriptorLevel[2].blocks, block_index, descriptor);
    }


    if(mask1 != 0UL){
        return;
    }

    const int K1 = wind3D(fineBlockCoord >> 2, svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
    pushFreeBlockStack(svo.blockDescriptorLevel[1], K1);

    const uint64_t mask0 = setCompressedOccupancy(0, coarseBlockCoord >> 2, coarseBlockCoord & 3, false);
    setInOutFlag(0, coarseBlockCoord >> 2, coarseBlockCoord & 3, tsdf < 0.0f);
    imageAtomicExchange(coarseOccupancy, coarseBlockCoord, NOT_ALLOCATED);

    {
        const int block_index = wind3D(unpackivec3(atlasCoords0), svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
        BlockDescriptor descriptor;
        descriptor.globalCoords =  gridCoord >> 4;
        descriptor.allocated = NOT_ALLOCATED;
        ArrayStore(BlockDescriptor, svo.blockDescriptorLevel[1].blocks, block_index, descriptor);
    }

}

void main() {

    const int max_voxels_to_change = min(voxels_to_change_counter, voxels_to_change.length());


    for(int index = int(gl_GlobalInvocationID.x);
        index < max_voxels_to_change;
        index += int(gl_NumWorkGroups.x * gl_WorkGroupSize.x))
    {

        const ivec4 data = voxels_to_change[index];
        const ivec3 gridCoord = ivec3(data);
        const float tsdf = intBitsToFloat(data.w);
        if(AllocateOrDelete == 0){
            deleteVoxel(gridCoord, tsdf);
        }else{
            allocateVoxel(gridCoord, tsdf);
        }

    }


}

