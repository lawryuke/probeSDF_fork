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
//-- #extension GL_KHR_shader_subgroup_shuffle : enable
//-- #extension GL_NV_shader_atomic_int64 : enable


#include "../../common/sampling3D.h"
#include "../../common/PrevLOD.h"

//-- layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

uniform int Band;

void main(){
    const int num_blocks = svo.blockDescriptorLevel[1].capacity;
    const int block_id = int(gl_WorkGroupID.x) % num_blocks;
    const int axis = int(gl_WorkGroupID.x) / num_blocks;

    const BlockDescriptor blockDescriptor = fetchBlockDescriptor(1, block_id);
    if(blockDescriptor.allocated != ALLOCATED){
        return;
    }

    const ivec3 prev_global_coords = blockDescriptor.globalCoords / 2;

    int prev_block_id = -1;
    const int coarseAtlasCoords = texelFetch(isampler3D(previousLOD.blockDescriptorLevel[0].occupancy.tex), prev_global_coords, 0).x;
    if(coarseAtlasCoords >= 0){
        prev_block_id = wind3D(unpackivec3(coarseAtlasCoords), previousLOD.blockDescriptorLevel[1].compressedOccupancyTextureSide);
    }



    // x (y, z) | y (z, x) | z (x,y)

    const int prev_num_blocks = previousLOD.blockDescriptorLevel[1].capacity;
    ivec2 uv = ivec2(0);
    if(axis == 0){
        uv = ivec2(blockDescriptor.globalCoords.y, blockDescriptor.globalCoords.z) * 16 + ivec2(gl_LocalInvocationID);
    }else if(axis == 1){
        uv = ivec2(blockDescriptor.globalCoords.z, blockDescriptor.globalCoords.x) * 16 + ivec2(gl_LocalInvocationID);
    }else if(axis == 2){
        uv = ivec2(blockDescriptor.globalCoords.x, blockDescriptor.globalCoords.y) * 16 + ivec2(gl_LocalInvocationID);
    }
    uv = (uv % 32) / 2;

    const int offset = (prev_num_blocks * axis + prev_block_id) * 256 + wind2D(uv / 4, 4) * 16 + wind2D(uv % 4, 4);

    // No lerp
    vec4 value = vec4(0.0f);
    if(prev_block_id >= 0){
        value = ArrayLoad(f16vec4, previousLOD.features.features16f[Band], offset, f16vec4(0.0f));
    }

    const int index = wind2D(ivec2(gl_LocalInvocationID) / 4, 4) * 16 + wind2D(ivec2(gl_LocalInvocationID) % 4, 4);
    ArrayStore(vec4, svo.features.features[Band], (num_blocks * axis + block_id) * 256 + index, value);
    ArrayStore(f16vec4, svo.features.features16f[Band], (num_blocks * axis + block_id) * 256 + index, f16vec4(value));

}