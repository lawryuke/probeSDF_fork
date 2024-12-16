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

#include "../common/GPUCommonTypes.h"
#include "../common/SceneUniforms.h"
#include "../common/SparseGridCommon.h"

//-- layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;

uniform int CONVOLUTION_MODE;

const int CONVOLVE_TSDF1 = 0;
const int CONVOLVE_TSDF2 = 1;
const int CONVOLVE_GRADS = 2;

struct SharedData{
    int nodeAtlasCoords[3*3*3]; // one int per tile of the 8*8*8 volume
    uint32_t compressed_occupancy[16]; // one bit per voxel of the 8*8*8 volume
    uint8_t occupancy[8 * 8 * 4];
    float volume_data[8*8*4];
};

shared SharedData shared_data[gl_NumSubgroups];


bool readNodeAtlasCoords(int block_id){

    const BlockDescriptor blockDescriptor = fetchBlockDescriptor(2, block_id);

    if(blockDescriptor.allocated != ALLOCATED){
        return false;
    }

    uint64_t nodeMasks = 0UL;

    const int lane_id = int(gl_SubgroupInvocationID);
    if(lane_id < 27){
        const ivec3 node_p = blockDescriptor.globalCoords + unwind3D(lane_id, 3) - 1;

        int k = -1;
        if(isWithinVolumeBounds(node_p*4, svo.voxels_per_side)){
            const ivec3 coarseAncestry = node_p >> 2;
            const ivec3 fineAncestry = node_p & 3;
            k = texelFetch(isampler3D(svo.blockDescriptorLevel[0].occupancy.tex), coarseAncestry, 0).x;
            if(k >= 0){
                k = texelFetch(isampler3D(svo.blockDescriptorLevel[1].occupancy.tex), (unpackivec3(k) << 2) | fineAncestry, 0).x;
                if(k >= 0){
                    nodeMasks = fetchCompressedOccupancy(2, unpackivec3(k));
                }
            }
        }
        shared_data[gl_SubgroupID].nodeAtlasCoords[lane_id] = k;
    }

    subgroupBarrier();

    for(int k=0; k<2; k++){
        for(int j=0; j<2; j++){
            for(int i=0; i<2; i++){

                for(int z=0; z<2; z++){
                    const ivec3 local_coords = ivec3(lane_id % 4, (lane_id / 4) % 4, lane_id / 16 + z * 2);
                    const ivec3 gridCoord = ivec3(i, j, k) * 4 + local_coords - 2; // [-2 ; 5]

                    const uint64_t mask = subgroupShuffleU64(nodeMasks, wind3D((gridCoord + 4) / 4, 3));
                    const bool ok = checkMask(mask, (gridCoord + 4) & 3);

                    const uint vote = subgroupBallot(ok).x;
                    if(lane_id == 0){
                        const int m = wind3D(ivec3(i,j,k), 2)*2+int(z);
                        shared_data[gl_SubgroupID].compressed_occupancy[m] = vote;
                    }
                }


            }
        }
    }

    return true;
}

bool isVoxelValid(
        const ivec3 local_coord // in [0, 8[
){
    const int k = wind3D(local_coord >> 2, 2); // in [0, 8[
    const int l = wind3D(local_coord &  3, 4); // in [0, 64[
    return (shared_data[gl_SubgroupID].compressed_occupancy[k*2+l/32] & (1u << (l%32))) != 0;
}

float readVoxelFromGlobalMem(
        const uint64_t tex,
        const ivec3 local_coord,	// in [0, 8[
        ___out bool ok
){
    ok = isVoxelValid(local_coord);

    if(ok){ // no need to test nodeAtlasCoord >= 0 since we already test that when writing shared_occupancy
        const int nodeAtlasCoord = shared_data[gl_SubgroupID].nodeAtlasCoords[wind3D((local_coord+2) / 4, 3)];
        const ivec3 leafAtlasCoords = (unpackivec3(nodeAtlasCoord) * 4) + ((local_coord + 2) % 4);
        return texelFetch(sampler3D(tex), leafAtlasCoords, 0).x;
    }
    return 0.0f;
}

float kernelMultMasked5(const float a[8], const bool b[8], const int n, const float w[3], ___out bool ok){
    ok = b[n + 0] || b[n + 1] || b[n + 2] || b[n + 3] || b[n + 4];

    const float zero = 0.0f;
    const float epsilon = 1.0E-4f;
    const float total_weight =
            (b[n + 0] ? w[2] : zero) +
            (b[n + 1] ? w[1] : zero) +
            (b[n + 2] ? w[0] : zero) +
            (b[n + 3] ? w[1] : zero) +
            (b[n + 4] ? w[2] : zero);
    float mult =
            a[n + 0] * (b[n + 0] ? w[2] : zero) +
            a[n + 1] * (b[n + 1] ? w[1] : zero) +
            a[n + 2] * (b[n + 2] ? w[0] : zero) +
            a[n + 3] * (b[n + 3] ? w[1] : zero) +
            a[n + 4] * (b[n + 4] ? w[2] : zero);

    return total_weight < epsilon ? 0.0f : (mult * (1.0f / total_weight));
}

float getBandFromSharedMem(const int k, ___out bool ok){
    ok = shared_data[gl_SubgroupID].occupancy[k] != 0u;
    return float(shared_data[gl_SubgroupID].volume_data[k]);
}

void storeBandToSharedMem(const int q, const float v, const bool ok){
    shared_data[gl_SubgroupID].occupancy[q] = uint8_t(ok);
    shared_data[gl_SubgroupID].volume_data[q] = v;
}

void main(){

    const float w[3] = {
            sceneUniforms.hyperparameters.gaussian_weights[0],
            sceneUniforms.hyperparameters.gaussian_weights[1],
            sceneUniforms.hyperparameters.gaussian_weights[2]
    };

    uint64_t src = svo.tsdf.tex;
    uint64_t dst = svo.convolved_tsdf.img;

    if(CONVOLUTION_MODE == CONVOLVE_TSDF2){
        src = svo.convolved_tsdf.tex;
        dst = svo.convolved_tsdf2.img;
    }else if(CONVOLUTION_MODE == CONVOLVE_GRADS){
        src = svo.tsdf_grads.tex;
        dst = svo.convolved_tsdf_grads.img;
    }

    for (int block_id = int(gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID);
            block_id < svo.blockDescriptorLevel[2].capacity;
            block_id += int(gl_SMCountNV * gl_NumSubgroups)) {

        const bool isNodeAllocated = readNodeAtlasCoords(block_id);

        subgroupBarrier();

        if(!isNodeAllocated){
            continue;
        }

        float a[8];
        bool b[8];

        const int lane_id = int(gl_SubgroupInvocationID);

        for(int m=0; m < 2; m++) { // Reduce along Z
            const int i = int(lane_id % 8); // in [0, 8[
            const int j = int(lane_id / 8) + 4 * m; // in [0, 8[

            const int q = wind3D(ivec3(i, j, 0), 8);

            for(int n=0; n < 8; n++)
                a[n] = readVoxelFromGlobalMem(src, ivec3(i, j, n), b[n]);

            for(int n=0; n < 4; n++){
                bool ok;
                float v = kernelMultMasked5(a, b, n, w, ok);
                storeBandToSharedMem(q + 64 * n, v, ok);
            }

        }

        subgroupBarrier();

        { // Reduce along Y
            const int i = int(lane_id % 8); // in [0, 8[
            const int j = int(lane_id / 8); // in [0, 4[

            const int q = wind3D(ivec3(i, 0, j), 8);

            for(int n=0; n < 8; n++)
                a[n] = getBandFromSharedMem(q + 8 * n, b[n]);

            for(int n=0; n < 4; n++){
                bool ok;
                float v = kernelMultMasked5(a, b, n, w, ok);
                storeBandToSharedMem(q + 8 * n, v, ok);
            }

        }

        subgroupBarrier();

        if(lane_id < 16){ // Reduce along X
            const int i = int(lane_id % 4); // in [0, 4[
            const int j = int(lane_id / 4); // in [0, 4[

            const int q = wind3D(ivec3(0, i, j), 8);

            for(int n=0; n < 8; n++)
                a[n] = getBandFromSharedMem(q + n, b[n]);

            for(int n=0; n < 4; n++){
                bool ok;
                float v = kernelMultMasked5(a, b, n, w, ok);
                storeBandToSharedMem(q + n, v, ok);
            }

        }

        subgroupBarrier();

        const int nodeAtlasCoord = shared_data[gl_SubgroupID].nodeAtlasCoords[wind3D(ivec3(1), 3)];

        for(int z=0; z<4; z+=2) {
            const ivec3 local_coords = ivec3(lane_id % 4, (lane_id / 4) % 4, lane_id / 16 + z);
            bool ok;
            float convolved_value = getBandFromSharedMem(wind3D(local_coords, 8), ok);
            const ivec3 leafAtlasCoords = (unpackivec3(nodeAtlasCoord) * 4) + local_coords;
            imageStore(restrict image3D(dst), leafAtlasCoords, vec4(convolved_value, 0, 0, 0));
        }
        subgroupBarrier();
    }

}