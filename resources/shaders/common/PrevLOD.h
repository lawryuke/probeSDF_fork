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

//
// Created by Briac on 08/01/24.
//

#ifndef MYPROJECT_PREVLOD_H
#define MYPROJECT_PREVLOD_H

#include "GLSLDefines.h"
#include "GPUCommonTypes.h"

//-- layout(std140, binding = 3) uniform CommonUniformsBlock2
//-- {
PreviousLODGPU previousLOD;
//-- };

vec3 toGridCoordPrev(vec3 worldCoord){
    return (worldCoord - previousLOD.minCorner) / previousLOD.voxel_size;
}

BlockDescriptor fetchPrevBlockDescriptor(const int level, const int block_id){
    return ArrayLoad(BlockDescriptor, previousLOD.blockDescriptorLevel[level].blocks, block_id, BlockDescriptor(ivec3(-1), -1));
}

uint64_t fetchPrevCompressedOccupancy(const int level, const int block_id){
    return ArrayLoad(uint64_t, previousLOD.blockDescriptorLevel[level].compressedOccupancy, block_id, 0UL);
}

uint64_t fetchPrevCompressedOccupancy(const int level, const ivec3 coords){
    return fetchPrevCompressedOccupancy( level, wind3D(coords, previousLOD.blockDescriptorLevel[level].compressedOccupancyTextureSide));
}

uint64_t fetchPrevInOutFlags(const int level, const int block_id){
    return ArrayLoad(uint64_t, previousLOD.blockDescriptorLevel[level].inoutFlags, block_id, 0UL);
}

uint64_t fetchPrevInOutFlags(const int level, const ivec3 coords){
    return fetchPrevInOutFlags(level, wind3D(coords, previousLOD.blockDescriptorLevel[level].compressedOccupancyTextureSide));
}

ivec3 getPrevNearestAtlasCoord(ivec3 voxel_p){

    if(any(lessThan(voxel_p, ivec3(0))) || any(
            greaterThanEqual(voxel_p, previousLOD.voxels_per_side))){
        return ivec3(-1, 0, 0);
    }

    isampler3D coarseOccupancy = isampler3D(previousLOD.blockDescriptorLevel[0].occupancy.tex);
    isampler3D fineOccupancy = isampler3D(previousLOD.blockDescriptorLevel[1].occupancy.tex);

    const ivec3 node_p = voxel_p >> 2;

    const ivec3 coarseAncestry = node_p >> 2;
    const ivec3 fineAncestry = node_p & 3;

    bool insideGrid = false;
    ivec3 fineCoords;
    int atlasCoords = texelFetch(coarseOccupancy, coarseAncestry, 0).x;
    if(atlasCoords >= 0){
        atlasCoords = texelFetch(fineOccupancy, (unpackivec3(atlasCoords) << 2) | fineAncestry, 0).x;

        if(atlasCoords >= 0){
            fineCoords = (unpackivec3(atlasCoords) << 2) | (voxel_p & 3);
            const uint64_t mask = fetchPrevCompressedOccupancy(2, fineCoords >> 2);
            insideGrid = checkMask(mask, voxel_p & 3);
        }
    }

    return !insideGrid ? ivec3(-1, 0, 0) : fineCoords;
}

ivec3 getPrevNearestAtlasCoord(vec3 world_pos){
    // the size of a voxel is 1
    vec3 p = toGridCoordPrev(world_pos) - vec3(0.5f);
    const ivec3 voxel_p = ivec3(round(p));
    return getPrevNearestAtlasCoord(voxel_p);
}

bool getPrevAtlasCoords(vec3 world_pos,___out int atlasCoords[8], ___out vec3 fract_p){
    // the size of a voxel is 1
    vec3 p = toGridCoordPrev(world_pos) - vec3(0.5f);
    const vec3 floor_p = floor(p);
    fract_p = vec3(p - floor_p);
    const ivec3 int_p = ivec3(floor_p);

    if(any(lessThan(int_p, ivec3(0))) || any(greaterThanEqual(int_p+1, previousLOD.voxels_per_side))){
        return false;
    }

    bool ok = true;
    isampler3D coarseOccupancy = isampler3D(previousLOD.blockDescriptorLevel[0].occupancy.tex);
    for(int i=0; i<8; i++){
        const ivec3 voxel_p = int_p + ivec3((i>>0)&1, (i>>1)&1, (i>>2)&1);
        const ivec3 coarseAncestry = voxel_p >> 4;
        atlasCoords[i] = texelFetch(coarseOccupancy, coarseAncestry, 0).x;
        ok = ok && (atlasCoords[i] >= 0);
    }

    if(ok){
        isampler3D fineOccupancy = isampler3D(previousLOD.blockDescriptorLevel[1].occupancy.tex);
        for(int i=0; i<8; i++){
            const ivec3 voxel_p = int_p + ivec3((i>>0)&1, (i>>1)&1, (i>>2)&1);
            const ivec3 node_p = voxel_p >> 2;
            const ivec3 fineAncestry = node_p & 3;

            if(atlasCoords[i] >= 0){
                atlasCoords[i] = texelFetch(fineOccupancy, (unpackivec3(atlasCoords[i]) << 2) | fineAncestry, 0).x;
                if(atlasCoords[i] >= 0){
                    atlasCoords[i] = (atlasCoords[i] * 4) + packivec3(voxel_p & 3);
                }else{
                    ok = false;
                }
            }
        }
    }

    if(ok){
        const int block_id = wind3D(unpackivec3(atlasCoords[0])>>2, previousLOD.blockDescriptorLevel[2].compressedOccupancyTextureSide);
        const uint64_t mask = ArrayLoad(uint64_t, previousLOD.compressedOccupancyInterpolation, block_id, 0UL);
        ok = ok && checkMask(mask, int_p & 3);
    }

    return ok;
}

bool isInsideGridPrev(vec3 world_pos, ___out bool inoutFlag){
    bool insideGrid = false;
    const ivec3 grid_coord = ivec3(floor(toGridCoordPrev(world_pos)));
    if(all(greaterThanEqual(grid_coord, ivec3(0))) && all(lessThan(grid_coord, previousLOD.voxels_per_side))){
        isampler3D coarseOccupancy = isampler3D(previousLOD.blockDescriptorLevel[0].occupancy.tex);
        int atlasCoords = texelFetch(coarseOccupancy, grid_coord >> 4, 0).x;
        if(atlasCoords >= 0){
            isampler3D fineOccupancy = isampler3D(previousLOD.blockDescriptorLevel[1].occupancy.tex);
            const ivec3 c0 = (unpackivec3(atlasCoords) << 2) | ((grid_coord >> 2) & 3);
            atlasCoords = texelFetch(fineOccupancy, c0, 0).x;
            if(atlasCoords >= 0){
                const ivec3 fineCoords = (unpackivec3(atlasCoords) << 2) | (grid_coord & 3);
                const uint64_t mask = fetchPrevCompressedOccupancy(2, fineCoords >> 2);
                insideGrid = checkMask(mask, fineCoords & 3);

                inoutFlag = checkMask(fetchPrevInOutFlags(2, fineCoords >> 2), fineCoords & 3);
            }else{
                inoutFlag = checkMask(fetchPrevInOutFlags(1, c0 >> 2), c0 & 3);
            }
        }else{
            inoutFlag = checkMask(fetchPrevInOutFlags(0, grid_coord >> 6), (grid_coord >> 4) & 3);
        }
    }

    return insideGrid;
}

#endif //MYPROJECT_PREVLOD_H
