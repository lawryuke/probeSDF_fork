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
    const int index = int(gl_GlobalInvocationID.x);
    const int num_blocks = svo.blockDescriptorLevel[1].capacity;

    const int axis = index / (256 * num_blocks);
    const int block_id = (index / 256) % num_blocks;
    BlockDescriptor desc = fetchBlockDescriptor(1, block_id);

    if(desc.allocated == NOT_ALLOCATED){
        return;
    }

    vec4 data = ArrayLoad(vec4, svo.features.features[Band], index, vec4(0.0f));
    vec4 grads = ArrayLoad(f16vec4, svo.features.features_grads[Band], index, f16vec4(0.0f)) * sceneUniforms.hyperparameters.InvCamsInBatch;

    const vec4 G1 = grads;
    const vec4 G2 = G1 * G1;

    // Fetch the running averages of the gradients
    vec4 g1  = ArrayLoad(vec4, svo.features.features_adam_g1[Band], index, vec4(0.0f));
    vec4 g2  = ArrayLoad(vec4, svo.features.features_adam_g2[Band], index, vec4(0.0f));

    // Update the momentum
    g1 = mix(G1, g1, sceneUniforms.hyperparameters.beta.x);
    g2 = sqrt(mix(G2, g2*g2, sceneUniforms.hyperparameters.beta.y));

    // Clamp the momentum
    const float m = 1000;
    g1 = clamp(g1, -m, +m);
    g2 = clamp(g2, 0.0f, +m);

    // Update the momentum
    ArrayStore(vec4, svo.features.features_adam_g1[Band], index, g1);
    ArrayStore(vec4, svo.features.features_adam_g2[Band], index, g2);

    float lr = sceneUniforms.hyperparameters.LearningRate;
    if(sceneUniforms.hyperparameters.iteration < 50){
        lr *= mix(0.1f, 1.0f, float(sceneUniforms.hyperparameters.iteration) / 50);
    }

    // Apply ADAM
    vec4 dv = (lr * sceneUniforms.hyperparameters.BiasCorrections.x)
              * g1 * inversesqrt(sceneUniforms.hyperparameters.BiasCorrections.y * g2 * g2 + adam_epsilon);

    dv += data * lr * 0.05f; // weight decay

    dv = clamp(
        dv,
        vec4(-GRADIENT_CLIP),
        vec4(+GRADIENT_CLIP)
    );

    // Apply the update on the parameters
    vec4 v = data - dv;

    // Clamp the parameters
    v = clamp(v, 0.0f, +5.0f);

    // Make sure unused features are zero
    const bvec4 band_mask = greaterThanEqual(ivec4(
             4*Band+0,
             4*Band+1,
             4*Band+2,
             4*Band+3),
         ivec4(sceneUniforms.hyperparameters.MLP_SURFACE_FEATURES));


    data = mix(v, vec4(0.0f), band_mask);

    // Update the voxels
    ArrayStore(vec4, svo.features.features[Band], index, data);
    ArrayStore(f16vec4, svo.features.features16f[Band], index, f16vec4(data));


}
