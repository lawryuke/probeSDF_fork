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

/*
 * SparseGridCommon.h
 *
 *  Created on: 5 juin 2023
 *      Author: Briac
 */

#ifndef COMMON_SPARSEGRIDCOMMON_H_
#define COMMON_SPARSEGRIDCOMMON_H_

#include "./GPUCommonTypes.h"

//-- layout(std140, binding = 1) uniform CommonUniformsBlock1
//-- {
SparseGridGPU svo;
//-- };

vec3 toGridCoord(vec3 worldCoord){
	return (worldCoord - svo.minCorner) / svo.voxel_size;
}
vec3 toWorldCoord(vec3 gridCoord){
	return gridCoord * svo.voxel_size + svo.minCorner;
}

vec3 GetMaxCorner(){
	return svo.minCorner + svo.volumeExtents;
}

uint64_t fetchCompressedOccupancy(const int level, const int block_id){
	return ArrayLoad(uint64_t, svo.blockDescriptorLevel[level].compressedOccupancy, block_id, 0UL);
}

uint64_t fetchCompressedOccupancy(const int level, const ivec3 coords){
	return fetchCompressedOccupancy( level, wind3D(coords, svo.blockDescriptorLevel[level].compressedOccupancyTextureSide));
}

uint64_t fetchInOutFlags(const int level, const int block_id){
    return ArrayLoad(uint64_t, svo.blockDescriptorLevel[level].inoutFlags, block_id, 0UL);
}

uint64_t fetchInOutFlags(const int level, const ivec3 coords){
    return fetchInOutFlags(level, wind3D(coords, svo.blockDescriptorLevel[level].compressedOccupancyTextureSide));
}

BlockDescriptor fetchBlockDescriptor(const int level, const int block_id){
	return ArrayLoad(BlockDescriptor, svo.blockDescriptorLevel[level].blocks, block_id, BlockDescriptor(ivec3(-1), -1));
}

BlockDescriptor fetchBlockDescriptor(const int level, const ivec3 coords){
	return fetchBlockDescriptor(level, wind3D(coords, svo.blockDescriptorLevel[level].compressedOccupancyTextureSide));
}

// Return the new value
uint64_t setCompressedOccupancy(const int level, const int block_id, const ivec3 subCoords, const bool b){ // in [0, 3]
	const int n = (subCoords.x<<0) | (subCoords.y<<2) | (subCoords.z<<4);
	const int K = block_id;
	if(TestBounds(K, svo.blockDescriptorLevel[level].compressedOccupancy.size)){
		if(b){
			const uint64_t mask = 1UL << n;
			return atomicOr(((restrict uint64_t*)svo.blockDescriptorLevel[level].compressedOccupancy.ptr)+K, mask) | mask;
		}else{
			const uint64_t mask = ~(1UL << n);
			return atomicAnd(((restrict uint64_t*)svo.blockDescriptorLevel[level].compressedOccupancy.ptr)+K, mask) & mask;
		}
	}else{
		return -1;
	}
}
// Return the new value
uint64_t setCompressedOccupancy(const int level, const ivec3 coords, const ivec3 subCoords, const bool b){ // in [0, 3]
	const int K = wind3D(coords, svo.blockDescriptorLevel[level].compressedOccupancyTextureSide);
	return setCompressedOccupancy(level, K, subCoords, b);
}

// Return the new value
uint64_t setInOutFlag(const int level, const int block_id, const ivec3 subCoords, const bool b){ // in [0, 3]
    const int n = (subCoords.x<<0) | (subCoords.y<<2) | (subCoords.z<<4);
    const int K = block_id;
    if(TestBounds(K, svo.blockDescriptorLevel[level].compressedOccupancy.size)){
        if(b){
            const uint64_t mask = 1UL << n;
            return atomicOr(((restrict uint64_t*)svo.blockDescriptorLevel[level].inoutFlags.ptr)+K, mask) | mask;
        }else{
            const uint64_t mask = ~(1UL << n);
            return atomicAnd(((restrict uint64_t*)svo.blockDescriptorLevel[level].inoutFlags.ptr)+K, mask) & mask;
        }
    }else{
        return -1;
    }
}
// Return the new value
uint64_t setInOutFlag(const int level, const ivec3 coords, const ivec3 subCoords, const bool b){ // in [0, 3]
    const int K = wind3D(coords, svo.blockDescriptorLevel[level].compressedOccupancyTextureSide);
    return setInOutFlag(level, K, subCoords, b);
}

bool isInsideReconstructionVolume(vec3 world_pos){
	const ivec3 grid_coord = ivec3(floor(toGridCoord(world_pos)));
	return all(greaterThanEqual(grid_coord, ivec3(0))) &&
			all(lessThan(grid_coord, svo.voxels_per_side));
}

bool isInsideGrid(vec3 world_pos, ___out bool inoutFlag){
	bool insideGrid = false;
	const ivec3 grid_coord = ivec3(floor(toGridCoord(world_pos)));
	if(all(greaterThanEqual(grid_coord, ivec3(0))) && all(lessThan(grid_coord, svo.voxels_per_side))){
		isampler3D coarseOccupancy = isampler3D(svo.blockDescriptorLevel[0].occupancy.tex);
		int atlasCoords = texelFetch(coarseOccupancy, grid_coord >> 4, 0).x;
		if(atlasCoords >= 0){
			isampler3D fineOccupancy = isampler3D(svo.blockDescriptorLevel[1].occupancy.tex);
            const ivec3 c0 = (unpackivec3(atlasCoords) << 2) | ((grid_coord >> 2) & 3);
			atlasCoords = texelFetch(fineOccupancy, c0, 0).x;
			if(atlasCoords >= 0){
				const ivec3 fineCoords = (unpackivec3(atlasCoords) << 2) | (grid_coord & 3);
				const uint64_t mask = fetchCompressedOccupancy(2, fineCoords >> 2);
				insideGrid = checkMask(mask, fineCoords & 3);

                inoutFlag = checkMask(fetchInOutFlags(2, fineCoords >> 2), fineCoords & 3);
            }else{
                inoutFlag = checkMask(fetchInOutFlags(1, c0 >> 2), c0 & 3);
            }
        }else{
            inoutFlag = checkMask(fetchInOutFlags(0, grid_coord >> 6), (grid_coord >> 4) & 3);
        }
	}

	return insideGrid;
}

void pushFreeBlockStack(const ___in BlockDescriptorLevel blockDescriptorLevel, int index){
	const int current_count = atomicAdd(blockDescriptorLevel.free_blocks_count, 1);
	ArrayStore(int, blockDescriptorLevel.free_blocks_array, current_count, index);
}


bool isWithinVolumeBounds(const ivec3 gridCoord, const ivec3 voxels_per_side){
    return  gridCoord.x >= 0 && gridCoord.x < voxels_per_side.x &&
            gridCoord.y >= 0 && gridCoord.y < voxels_per_side.y &&
            gridCoord.z >= 0 && gridCoord.z < voxels_per_side.z;
}


#endif /* COMMON_SPARSEGRIDCOMMON_H_ */
