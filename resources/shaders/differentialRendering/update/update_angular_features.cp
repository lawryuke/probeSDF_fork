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

#include "../../common/GPUCommonTypes.h"
#include "../../common/SceneUniforms.h"
#include "../../common/SparseGridCommon.h"
#include "../../common/constants.h"

//-- layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

uniform int Band;

void main(){
    const int AngularFeaturesSHCoeffs = svo.AngularFeaturesSHCoeffs;

    const int index = int(gl_GlobalInvocationID.x);
    const int num_blocks = svo.blockDescriptorLevel[1].capacity;
    const int block_id = index / (AngularFeaturesSHCoeffs*8);
    const int local_index = index % (AngularFeaturesSHCoeffs*8);
    const int sh_coeff = local_index / 8;
    const int sh_band = (int)sqrt(sh_coeff);

    if(block_id >= num_blocks){
        return;
    }

    BlockDescriptor desc = fetchBlockDescriptor(1, block_id);
    if(desc.allocated != ALLOCATED){
        return;
    }

    vec4 data = ArrayLoad(vec4, svo.angular_features.features[Band], index, vec4(0.0f));

    vec4 avgGrads = vec4(0.0f);
    vec4 avgData = vec4(0.0f);
    int validNeighbors = 0;

    // sum the gradient from all the overlapping corners of the neighboring coarse blocks
    const ivec3 local_block_pos = unwind3D(local_index % 8, 2);
    for(int i=0; i<8; i++){
        const ivec3 offset = unwind3D(i, 2);
        ivec3 tile_offset = ivec3(0);
        tile_offset = mix(ivec3(+1), ivec3(-1), equal(local_block_pos, ivec3(0)));
        tile_offset = mix(tile_offset, ivec3(0), equal(offset, ivec3(0)));

        const ivec3 neighbor_local_block_pos = mix(1-local_block_pos, local_block_pos, equal(offset, ivec3(0)));

        bool ok = isWithinVolumeBounds(desc.globalCoords + tile_offset, divUp(svo.voxels_per_side, 16));
        if(ok) {
            isampler3D coarseOccupancy = isampler3D(svo.blockDescriptorLevel[0].occupancy.tex);
            const int atlasCoords = texelFetch(coarseOccupancy, desc.globalCoords + tile_offset, 0).x;
            if(atlasCoords >= 0)
            {
                const int neighbor_block_id = wind3D(unpackivec3(atlasCoords), svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
                const int neighbor_index = neighbor_block_id * (AngularFeaturesSHCoeffs*8) + wind3D(neighbor_local_block_pos, 2) + (local_index & (~7));

                const vec4 neighbors_grad = ArrayLoad(f16vec4, svo.angular_features.features_grads[Band], neighbor_index, f16vec4(0.0f));
                const vec4 neighbors_data = ArrayLoad(f16vec4, svo.angular_features.features16f[Band], neighbor_index, f16vec4(0.0f));

                avgData += neighbors_data;
                avgGrads += neighbors_grad;
                validNeighbors++;
            }
        }
    }
    avgData /= float(validNeighbors);

    avgGrads *= sceneUniforms.hyperparameters.InvCamsInBatch;
    avgGrads += (data - avgData) / (max(abs(data), abs(avgData)) + 0.0001f) * 2.0f * sceneUniforms.hyperparameters.AngularFeaturesSpatialSmoothness;
//    avgGrads += (data) * (exp(+sh_band * sh_band * sceneUniforms.hyperparameters.AngularFeaturesAngularSmoothness) - 1.0f);

    // Fetch the running averages of the gradients
    vec4 g1  = ArrayLoad(vec4, svo.angular_features.features_adam_g1[Band], index, vec4(0.0f));
    vec4 g2  = ArrayLoad(vec4, svo.angular_features.features_adam_g2[Band], index, vec4(0.0f));

    const vec2 Beta = sceneUniforms.hyperparameters.MLPbeta;
    const vec2 Bias = sceneUniforms.hyperparameters.MLPBiasCorrections;
    float lr = sceneUniforms.hyperparameters.MLPLearningRate;

    // Update the momentum
    g1 = mix(avgGrads, g1, Beta.x);
    g2 = sqrt(mix(avgGrads*avgGrads, g2*g2, Beta.y));

    // Clamp the momentum
    const float m = 1000;
    g1 = clamp(g1, -m, +m);
    g2 = clamp(g2, 0.0f, +m);

    // Update the momentum
    ArrayStore(vec4, svo.angular_features.features_adam_g1[Band], index, g1);
    ArrayStore(vec4, svo.angular_features.features_adam_g2[Band], index, g2);

    if(sceneUniforms.hyperparameters.iteration < 50){
        lr *= mix(0.1f, 1.0f, float(sceneUniforms.hyperparameters.iteration) / 50);
    }

    // Apply ADAM
    vec4 dv = (lr * Bias.x)
              * g1 * inversesqrt(Bias.y * g2 * g2 + adam_epsilon);

    dv += data * lr * 0.01f; // weight decay

    dv = clamp(
        dv,
        vec4(-GRADIENT_CLIP),
        vec4(+GRADIENT_CLIP)
    );

    // Apply the update on the parameters
    vec4 v = data - dv;

    // Clamp the parameters
    v = clamp(v, -5.0f, +5.0f);

    // Make sure unused features are zero
    const bvec4 band_mask = greaterThanEqual(ivec4(
                         4*Band+0,
                         4*Band+1,
                         4*Band+2,
                         4*Band+3),
                 ivec4(sceneUniforms.hyperparameters.MLP_ANGULAR_FEATURES));


    data = mix(v, vec4(0.0f), band_mask);

    if(sh_band >= sceneUniforms.hyperparameters.AngularFeaturesAngularSmoothness){
        data = vec4(0);
    }

    // Update the features
    ArrayStore(vec4, svo.angular_features.features[Band], index, data);

}
