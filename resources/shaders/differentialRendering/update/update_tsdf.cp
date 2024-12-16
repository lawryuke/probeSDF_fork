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
//-- #extension GL_KHR_shader_subgroup_shuffle : enable
//-- #extension GL_NV_shader_atomic_int64 : enable


#include "../../common/GPUCommonTypes.h"
#include "../../common/projection.h"
#include "../../common/constants.h"
#include "../../common/SparseGridCommon.h"

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

float apply_additional_tsdf_regs(const ivec3 leafAtlasCoords, const ivec3 gridCoord, const float tsdf){
    float convolved_tsdf = texelFetch(sampler3D(svo.convolved_tsdf.tex), leafAtlasCoords, 0).x;
    float convolved_tsdf2 = texelFetch(sampler3D(svo.convolved_tsdf2.tex), leafAtlasCoords, 0).x;

    float grads = 0.0f;

    if(sceneUniforms.hyperparameters.NonStickRegularization > 0.0f){
        const int d = min(min3(gridCoord), min3(svo.voxels_per_side - gridCoord - 1));
        const int margin = 2;
        if(d < margin && tsdf < 0.1f){
//            grads -= sceneUniforms.hyperparameters.NonStickRegularization * (margin-d) / margin;
        }
    }
//    grads += (data*data - 1.0f) * data * 4.0f * sceneUniforms.hyperparameters.BinarizationReg3D;

    const float tsdf_falloff = 1.0f / (1.0f + abs(tsdf) * 5.0f);
    const float TSDFSmoothingReg = sceneUniforms.hyperparameters.TSDFSmoothingReg * tsdf_falloff;

    grads += (tsdf - 2.0f * convolved_tsdf + convolved_tsdf2) * TSDFSmoothingReg
             / (min(abs(tsdf), abs(convolved_tsdf)) + 1.0E-3f);
    grads += (tsdf - convolved_tsdf) * TSDFSmoothingReg;


    grads -= tsdf * 0.001f;

    return grads;
}

void adam_optim(const ivec3 leafAtlasCoords, const ivec3 gridCoord, const bool isVoxelAllocated){
    float v = float(0.0f);
    float g1 = float(0.0f);
    float g2 = float(0.0f);

    if(isVoxelAllocated){

        float data = texelFetch(sampler3D(svo.tsdf.tex), leafAtlasCoords, 0).x;
        float grads = texelFetch(sampler3D(svo.convolved_tsdf_grads.tex), leafAtlasCoords, 0).x;

        const int block_id = int(gl_WorkGroupID.x);
        const int voxel_id = block_id * 64 + int(gl_LocalInvocationIndex);
        const uint visibility = ArrayLoad(uint8_t, svo.visibilityCounters, voxel_id, uint8_t(0));

        if(visibility == 0){
            grads *= sceneUniforms.hyperparameters.InvCamsInBatch;
        }else{
            grads /= visibility;
        }

        grads += apply_additional_tsdf_regs(leafAtlasCoords, gridCoord, data);

        const float G1 = grads;
        const float G2 = G1 * G1;

        // Fetch the running averages of the gradients
        g1  = texelFetch(sampler3D(svo.adam_g1.tex), leafAtlasCoords, 0).x;
        g2  = texelFetch(sampler3D(svo.adam_g2.tex), leafAtlasCoords, 0).x;

        // Update the momentum
        g1 = mix(G1, g1, sceneUniforms.hyperparameters.beta.x);
        g2 = sqrt(mix(G2, g2*g2, sceneUniforms.hyperparameters.beta.y));

        // Clamp the momentum
        const float m = 1000;
        g1 = clamp(g1, -m, +m);
        g2 = clamp(g2, 0.0f, +m);

        float lr = sceneUniforms.hyperparameters.LearningRate;
        if(sceneUniforms.hyperparameters.iteration < 50){
            lr *= mix(0.1f, 1.0f, float(sceneUniforms.hyperparameters.iteration) / 50);
        }

        if(visibility == 0) lr *= 0.1f;

        // Apply ADAM
        float dv = clamp(
                (lr * sceneUniforms.hyperparameters.BiasCorrections.x)
                * g1 * inversesqrt(sceneUniforms.hyperparameters.BiasCorrections.y * g2 * g2 + adam_epsilon),
                -GRADIENT_CLIP, +GRADIENT_CLIP);

        // Apply the update on the parameters
        v = data - dv;

        // Clamp the parameters
        v = clamp(v, -10.0f, +10.0f);

    }

    // Update the voxels
    imageStore(restrict image3D(svo.tsdf.img), leafAtlasCoords, vec4(v));

    // Update the momentum
    imageStore(restrict image3D(svo.adam_g1.img), leafAtlasCoords, vec4(g1));
    imageStore(restrict image3D(svo.adam_g2.img), leafAtlasCoords, vec4(g2));
}

void main() {
	const int block_id = int(gl_WorkGroupID.x);

    const uint64_t mask = fetchCompressedOccupancy(2, block_id);
    const BlockDescriptor blockDescriptor = fetchBlockDescriptor(2, block_id);

    if(blockDescriptor.allocated != ALLOCATED){
        return;
    }

	const bool isVoxelAllocated = checkMask(mask, ivec3(gl_LocalInvocationID));

	const ivec3 atlasCoords = unwind3D(block_id, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide);
	const ivec3 leafAtlasCoords = (atlasCoords << 2) | ivec3(gl_LocalInvocationID);
	const ivec3 gridCoord = blockDescriptor.globalCoords * 4 + ivec3(gl_LocalInvocationID);

    adam_optim(leafAtlasCoords, gridCoord, isVoxelAllocated);
}
	
	
