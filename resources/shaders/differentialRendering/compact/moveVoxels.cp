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

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

#include "../../common/SceneUniforms.h"
#include "../../common/SparseGridCommon.h"
#include "../../common/PrevLOD.h"

void main(void){

    const int prevBlockID = int(gl_WorkGroupID.x);

    BlockDescriptor desc;
    desc.allocated = NOT_ALLOCATED;
    desc.globalCoords = ivec3(0);

    const int LEVEL = 2;

    const int oldCapacity = previousLOD.blockDescriptorLevel[LEVEL].capacity;
    const int newCapacity = svo.blockDescriptorLevel[LEVEL].capacity;

    if(prevBlockID < oldCapacity){
        desc = fetchPrevBlockDescriptor(LEVEL, prevBlockID);
    }

    if(desc.allocated == NOT_ALLOCATED){
        return;
    }

    int k1 = imageLoad(/*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img), desc.globalCoords / 4).x;
    k1 = imageLoad(/*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[1].occupancy.img), unpackivec3(k1) * 4 + (desc.globalCoords % 4)).x;
    ivec3 dstCoord = unpackivec3(k1) * 4 + ivec3(gl_LocalInvocationID);

    int k2 = imageLoad(/*-- layout(r32i) --*/ iimage3D(previousLOD.blockDescriptorLevel[0].occupancy.img), desc.globalCoords / 4).x;
    k2 = imageLoad(/*-- layout(r32i) --*/ iimage3D(previousLOD.blockDescriptorLevel[1].occupancy.img), unpackivec3(k2) * 4 + (desc.globalCoords % 4)).x;
    ivec3 srcCoord = unpackivec3(k2) * 4 + ivec3(gl_LocalInvocationID);

    float tsdf = imageLoad(/*-- layout(r32f) --*/ image3D(previousLOD.tsdf.img), srcCoord).x;
    imageStore(image3D(svo.tsdf.img), dstCoord, vec4(tsdf, 0, 0, 0));

}
