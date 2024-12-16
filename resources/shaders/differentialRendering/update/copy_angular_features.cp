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

    if(block_id >= num_blocks){
        return;
    }

    BlockDescriptor desc = fetchBlockDescriptor(1, block_id);
    if(desc.allocated != ALLOCATED){
        return;
    }

    vec4 data = ArrayLoad(vec4, svo.angular_features.features[Band], index, vec4(0.0f));
    ArrayStore(f16vec4, svo.angular_features.features16f[Band], index, f16vec4(data));

    const ivec3 local_block_pos = unwind3D(local_index % 8, 2);
    const ivec3 tex_coord = ivec3(unwind2D(block_id, svo.packedAngularFeaturesTexHalfWidth),
                                  local_index / 8) * 2 + local_block_pos;
    imageStore(writeonly image3D(svo.angular_features.packed_features16f[Band].img), tex_coord, data);

}
