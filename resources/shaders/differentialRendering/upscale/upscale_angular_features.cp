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


    sampler3D prevPackedFeatures = sampler3D(previousLOD.angular_features.packed_features16f[Band].tex);

    ivec3 prevPackedFeaturesSize = textureSize(prevPackedFeatures, 0);
    vec3 prevPackedFeaturesFetchCoords = vec3(unwind2D(prev_block_id, prevPackedFeaturesSize.x/2), local_index/8)*2.0f;
    const ivec3 local_block_pos = unwind3D(local_index % 8, 2);

    prevPackedFeaturesFetchCoords += vec3((blockDescriptor.globalCoords%2) + local_block_pos)*0.5f + 0.5f;
    prevPackedFeaturesFetchCoords /= prevPackedFeaturesSize;

    vec4 value = texture(prevPackedFeatures, prevPackedFeaturesFetchCoords);

    ArrayStore(vec4, svo.angular_features.features[Band], index, value);
    ArrayStore(f16vec4, svo.angular_features.features16f[Band], index, f16vec4(value));

    const ivec3 tex_coord = ivec3(unwind2D(block_id, svo.packedAngularFeaturesTexHalfWidth), local_index/8) * 2 + local_block_pos;
    imageStore(writeonly image3D(svo.angular_features.packed_features16f[Band].img), tex_coord, value);

}