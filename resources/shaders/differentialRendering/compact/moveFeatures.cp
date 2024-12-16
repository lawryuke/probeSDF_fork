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
//-- #extension GL_NV_shader_subgroup_partitioned : enable
//-- #extension GL_KHR_shader_subgroup_clustered : enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../../common/GPUCommonTypes.h"

//-- layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

#include "../../common/SceneUniforms.h"
#include "../../common/SparseGridCommon.h"
#include "../../common/PrevLOD.h"

void main(void){

    const int prevBlockID = int(gl_WorkGroupID.x);

    BlockDescriptor desc;
    desc.allocated = NOT_ALLOCATED;
    desc.globalCoords = ivec3(0);

    const int LEVEL = 1;

    const int oldCapacity = previousLOD.blockDescriptorLevel[LEVEL].capacity;
    const int newCapacity = svo.blockDescriptorLevel[LEVEL].capacity;

    if(prevBlockID < oldCapacity){
        desc = fetchPrevBlockDescriptor(LEVEL, prevBlockID);
    }

    if(desc.allocated == NOT_ALLOCATED){
        return;
    }
    
    int k = imageLoad(/*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img), desc.globalCoords).x;
    const int blockID = wind3D(unpackivec3(k), svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);

    for(int band = 0; band < divUp(sceneUniforms.hyperparameters.MLP_SURFACE_FEATURES, 4); band++){
        for(int axis = 0; axis < 3; axis++){
            f16vec4 v = ArrayLoad(f16vec4, previousLOD.features.features16f[band], (oldCapacity * axis + prevBlockID) * 256 + int(gl_LocalInvocationIndex), f16vec4(0));
            ArrayStore(vec4, svo.features.features[band], (newCapacity * axis + blockID) * 256 + int(gl_LocalInvocationIndex), vec4(v));
            ArrayStore(f16vec4, svo.features.features16f[band], (newCapacity * axis + blockID) * 256 + int(gl_LocalInvocationIndex), v);
        }
    }

}
