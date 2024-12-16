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

#include "../common/SparseGridCommon.h"

// one thread per fine tile, one block per coarse tile


int getFineTileAtlasCoords(const ivec3 node_p){
    isampler3D coarseOccupancy = isampler3D(svo.blockDescriptorLevel[0].occupancy.img);
    isampler3D fineOccupancy = isampler3D(svo.blockDescriptorLevel[1].occupancy.img);

    int k=-1;
    if(isWithinVolumeBounds(node_p, divUp(svo.voxels_per_side,4))){
        const ivec3 coarseAncestry = node_p >> 2;
        const ivec3 fineAncestry = node_p & 3;
        k = texelFetch(coarseOccupancy, coarseAncestry, 0).x;
        if(k >= 0){
            k = texelFetch(fineOccupancy, (unpackivec3(k) << 2) | fineAncestry, 0).x;
        }
    }
    return k;
}

void main() {
    const int block_id = int(gl_WorkGroupID.x);

    BlockDescriptor block = fetchBlockDescriptor(1, block_id);
    if(block.allocated != ALLOCATED){
        return;
    }

    const ivec3 local_coords = ivec3(gl_LocalInvocationID);
    int neighbors[8];
    for(int i=0; i<8; i++){
        neighbors[i] = getFineTileAtlasCoords(block.globalCoords * 4 + local_coords + unwind3D(i, 2));
    }

    const ivec3 c = unwind3D(block_id, svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
    imageStore(/*-- layout(rgba32i) --*/ iimage3D(svo.fineOccupancyNeighbors1.img),
                                         c * 4 + local_coords,
                                         ivec4(neighbors[0], neighbors[1], neighbors[2], neighbors[3]));
    imageStore(/*-- layout(rgba32i) --*/ iimage3D(svo.fineOccupancyNeighbors2.img),
                                         c * 4 + local_coords,
                                         ivec4(neighbors[4], neighbors[5], neighbors[6], neighbors[7]));

}



