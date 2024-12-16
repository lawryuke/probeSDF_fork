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
//-- #extension GL_NV_shader_atomic_fp16_vector : enable

#include "../common/GPUCommonTypes.h"
#include "../common/SparseGridCommon.h"
#include "../common/SceneUniforms.h"

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;

void main(void){
    const int block_id = int(gl_WorkGroupID.x);

    const BlockDescriptor blockDescriptor = fetchBlockDescriptor(2, block_id);
    uint64_t mask = fetchCompressedOccupancy(2, block_id);

    const bool ok = checkMask(mask, ivec3(gl_LocalInvocationID));
    const ivec3 atlasCoords = unwind3D(block_id, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide);
    const ivec3 leafAtlasCoords = (atlasCoords << 2) | ivec3(gl_LocalInvocationID);
    const ivec3 gridCoord = blockDescriptor.globalCoords * 4 + ivec3(gl_LocalInvocationID);

    if(!ok){
        imageStore(restrict image3D(svo.tsdf.img), leafAtlasCoords, vec4(0.0f));
        imageStore(restrict image3D(svo.adam_g1.img), leafAtlasCoords, vec4(0.0f));
        imageStore(restrict image3D(svo.adam_g2.img), leafAtlasCoords, vec4(0.0f));
    }

}