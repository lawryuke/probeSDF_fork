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

//-- layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

shared uint64_t voxel_occupancy_masks[4*4*4];

// x (y, z) | y (z, x) | z (x,y)

void main(void){
    const int num_blocks = svo.blockDescriptorLevel[1].capacity;
    const int block_id = int(gl_WorkGroupID.x) % num_blocks;
    const int axis = int(gl_WorkGroupID.x) / num_blocks;

    const BlockDescriptor blockDescriptor = fetchBlockDescriptor(1, block_id);
    if(blockDescriptor.allocated != ALLOCATED){
        return;
    }

    if(gl_LocalInvocationIndex < 64){
        uint64_t mask = 0UL;

        const int coarseAtlasCoords = texelFetch(isampler3D(svo.blockDescriptorLevel[0].occupancy.tex), blockDescriptor.globalCoords, 0).x;
        if(coarseAtlasCoords >= 0){
            const int fineAtlasCoords = texelFetch(isampler3D(svo.blockDescriptorLevel[1].occupancy.tex), unpackivec3(coarseAtlasCoords) * 4 + unwind3D(int(gl_LocalInvocationIndex), 4), 0).x;
            if(fineAtlasCoords >= 0){
                mask = fetchCompressedOccupancy(2, unpackivec3(fineAtlasCoords));
            }
        }
        voxel_occupancy_masks[gl_LocalInvocationIndex] = mask;
    }

    barrier();

    // x (y, z) | y (z, x) | z (x,y)
    bool ok = false;
    if(axis == 0){
        for(int i=0; i<16; i++){
            const ivec3 c = ivec3(i, gl_LocalInvocationID.x, gl_LocalInvocationID.y);
            ok = ok || checkMask(voxel_occupancy_masks[wind3D(c / 4, 4)], wind3D(c % 4, 4));
        }
    }else if(axis == 1){
        for(int i=0; i<16; i++){
            const ivec3 c = ivec3(gl_LocalInvocationID.y, i, gl_LocalInvocationID.x);
            ok = ok || checkMask(voxel_occupancy_masks[wind3D(c / 4, 4)], wind3D(c % 4, 4));
        }
    }else{
        for(int i=0; i<16; i++){
            const ivec3 c = ivec3(gl_LocalInvocationID.x, gl_LocalInvocationID.y, i);
            ok = ok || checkMask(voxel_occupancy_masks[wind3D(c / 4, 4)], wind3D(c % 4, 4));
        }
    }

    if(!ok){
        const ivec2 center = ivec2(gl_LocalInvocationID);
        const int index = wind2D(center / 4, 4) * 16 + wind2D(center % 4, 4);
        for(int Band = 0; Band < divUp(sceneUniforms.hyperparameters.MLP_SURFACE_FEATURES, 4); Band++){
            ((vec4*)svo.features.features[Band].ptr)[(num_blocks * axis + block_id) * 256 + index] = vec4(0.0f);
            ((f16vec4*)svo.features.features16f[Band].ptr)[(num_blocks * axis + block_id) * 256 + index] = f16vec4(0.0f);
        }
    }


}