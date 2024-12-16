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
// Created by Briac on 10/06/24.
//

#ifndef MYPROJECT_SPARSEGRIDUPDATE_H
#define MYPROJECT_SPARSEGRIDUPDATE_H

#include "../common/GPUCommonTypes.h"
#include "../common/SceneUniforms.h"
#include "../common/sampling3D.h"

float getTSDF(const ivec3 voxel_p, ___out bool insideGrid, ___out bool inoutFlag, ___out bool withinVolFlag){
    isampler3D coarseOccupancy = isampler3D(svo.blockDescriptorLevel[0].occupancy.img);
    isampler3D fineOccupancy = isampler3D(svo.blockDescriptorLevel[1].occupancy.img);

    const ivec3 node_p = voxel_p >> 2;

    float tsdf = 0.0f;
    insideGrid = false;
    inoutFlag = false;
    withinVolFlag = false;
    if(isWithinVolumeBounds(voxel_p, svo.voxels_per_side)){
        const ivec3 coarseAncestry = node_p >> 2;
        const ivec3 fineAncestry = node_p & 3;
        int k = texelFetch(coarseOccupancy, coarseAncestry, 0).x;
        if(k >= 0){
            const ivec3 c0 = (unpackivec3(k) << 2) | fineAncestry;

            k = texelFetch(fineOccupancy, c0, 0).x;
            if(k >= 0){
                const ivec3 c1 = (unpackivec3(k) << 2) | (voxel_p & 3);
                tsdf = texelFetch(sampler3D(svo.convolved_tsdf.tex), c1, 0).x;
                insideGrid = checkMask(fetchCompressedOccupancy(2, c1 >> 2), voxel_p & 3);
                inoutFlag = checkMask(fetchInOutFlags(2, c1 >> 2), voxel_p & 3);
            }else{
                inoutFlag = checkMask(fetchInOutFlags(1, c0 >> 2), fineAncestry);
            }
        }else{
            inoutFlag = checkMask(fetchInOutFlags(0, coarseAncestry >> 2), coarseAncestry & 3);
        }
        withinVolFlag = true;
    }
    return tsdf;
}

shared float16_t shared_tsdf_block[8*8*8];
shared uint8_t shared_flags_block[8*8*8];


bool fill_tsdf_block(const int block_id){
    const BlockDescriptor blockDescriptor = fetchBlockDescriptor(2, block_id);

    if(blockDescriptor.allocated != ALLOCATED){
        return false;
    }

    for(int k = int(gl_LocalInvocationIndex); k < 8*8*8; k += 64){
        const ivec3 local_coords = unwind3D(k, 8) - 2;
        const ivec3 gridCoord = blockDescriptor.globalCoords * 4 + local_coords;

        bool insideGrid = false;
        bool inoutFlag = false;
        bool withinVolFlag = false;
        shared_tsdf_block[k] = float16_t(getTSDF(gridCoord, insideGrid, inoutFlag, withinVolFlag));
        shared_flags_block[k] = uint8_t(int(insideGrid) | (int(inoutFlag) << 1) | (int(withinVolFlag) << 2));
    }

    barrier();

    return true;
}

/**
 *
 * @param local_coords in [-1, 5]
 * @return
 */
float read_from_tsdf_block(const ivec3 local_coords, ___out bool insideGrid, ___out bool inoutFlag, ___out bool withinVolFlag){
    const uint k = wind3D(local_coords + 2, 8);

    float tsdf = shared_tsdf_block[k];
    int flags = int(shared_flags_block[k]);

    insideGrid = bool(flags & 1);
    inoutFlag = bool((flags>>1) & 1);
    withinVolFlag = bool((flags>>2) & 1);

    return tsdf;
}


#endif //MYPROJECT_SPARSEGRIDUPDATE_H
