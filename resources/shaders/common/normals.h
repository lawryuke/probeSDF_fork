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

/*
 *
 *  Created on: 11 mars 2024
 *      Author: Briac
 */

#ifndef COMMON_NORMALS_H_
#define COMMON_NORMALS_H_

#include "../common/GPUCommonTypes.h"
#include "../common/sampling3D.h"

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

struct SharedData{
    int nodeAtlasCoords[7]; // one int per tile
    uint64_t compressed_occupancy[7]; // one bit per voxel
    float16_t tsdf[7][4*4*4];
    float tsdf_grads[7][4*4*4];
};
shared SharedData shared_data;

/**
 * Reads the node coords in a 1-neighborhood
 * @param block_id
 * @return true if the center node is allocated
 */
bool readNodeAtlasCoords(int block_id){
    // workgroup size == 4x4x4

    isampler3D coarseOccupancy = isampler3D(svo.blockDescriptorLevel[0].occupancy.img);
    isampler3D fineOccupancy = isampler3D(svo.blockDescriptorLevel[1].occupancy.img);

    const BlockDescriptor blockDescriptor = fetchBlockDescriptor(2, block_id);

    if(blockDescriptor.allocated != ALLOCATED){
        return false;
    }

    const int lane_id = int(gl_LocalInvocationIndex);
    if(lane_id < 7){
        const ivec3 offsets[7] = {
                ivec3(0, 0, 0),
                ivec3(+1, 0, 0),
                ivec3(-1, 0, 0),
                ivec3(0, +1, 0),
                ivec3(0, -1, 0),
                ivec3(0, 0, +1),
                ivec3(0, 0, -1)
        };

        const ivec3 node_p = blockDescriptor.globalCoords + offsets[lane_id];
        uint64_t nodeMasks = 0UL;

        int k = -1;
        if(isWithinVolumeBounds(node_p*4, svo.voxels_per_side)){
            const ivec3 coarseAncestry = node_p >> 2;
            const ivec3 fineAncestry = node_p & 3;
            k = texelFetch(coarseOccupancy, coarseAncestry, 0).x;
            if(k >= 0){
                k = texelFetch(fineOccupancy, (unpackivec3(k) << 2) | fineAncestry, 0).x;
                if(k >= 0){
                    nodeMasks = fetchCompressedOccupancy(2, unpackivec3(k));
                }
            }
        }
        shared_data.nodeAtlasCoords[lane_id] = k;
        shared_data.compressed_occupancy[lane_id] = nodeMasks;
    }

    barrier();

    return true;
}

void readTSDFValues(){
    for(int i=0; i<7; i++){
        const int nodeAtlasCoord = shared_data.nodeAtlasCoords[i];
        float f = 0.0f;
        if(nodeAtlasCoord >= 0){
            const bool ok = checkMask(shared_data.compressed_occupancy[i], ivec3(gl_LocalInvocationID));
            const ivec3 leafAtlasCoords = (unpackivec3(nodeAtlasCoord) * 4) + ivec3(gl_LocalInvocationID);
            if(ok){
                f = texelFetch(sampler3D(svo.convolved_tsdf.tex), leafAtlasCoords, 0).x;
            }
        }
        shared_data.tsdf[i][gl_LocalInvocationIndex] = float16_t(f);
    }
    barrier();
}

void zeroTSDFGrads(){
    for(int i=0; i<7; i++){
        shared_data.tsdf_grads[i][gl_LocalInvocationIndex] = 0.0f;
    }
}
void writeTSDFGrads(){
    for(int i=0; i<7; i++){
        const int nodeAtlasCoord = shared_data.nodeAtlasCoords[i];
        if(nodeAtlasCoord >= 0){
            const bool ok = checkMask(shared_data.compressed_occupancy[i], ivec3(gl_LocalInvocationID));
            if(ok){
                const ivec3 leafAtlasCoords = (unpackivec3(nodeAtlasCoord) * 4) + ivec3(gl_LocalInvocationID);
                const float df = shared_data.tsdf_grads[i][gl_LocalInvocationIndex];
                imageAtomicAdd(/*-- layout(r32f) --*/ image3D(svo.tsdf_grads.img), leafAtlasCoords, df);
            }
        }
    }
}

float readCenterTSDF(___out bool ok){
    ok = checkMask(shared_data.compressed_occupancy[0], int(gl_LocalInvocationIndex));
    return shared_data.tsdf[0][gl_LocalInvocationIndex];
}
float readTSDF(const int delta, const int axis, ___out bool ok){
    int block = 0;
    ivec3 coord = ivec3(0);
    if(axis == 0){
        int d = int(gl_LocalInvocationID.x) + delta;
        coord = ivec3(d & 3, gl_LocalInvocationID.y, gl_LocalInvocationID.z);
        block = d < 0 ? 2 : d >= 4 ? 1 : 0;
    }else if(axis == 1){
        int d = int(gl_LocalInvocationID.y) + delta;
        coord = ivec3(gl_LocalInvocationID.x, d & 3, gl_LocalInvocationID.z);
        block = d < 0 ? 4 : d >= 4 ? 3 : 0;
    }else{
        int d = int(gl_LocalInvocationID.z) + delta;
        coord = ivec3(gl_LocalInvocationID.x, gl_LocalInvocationID.y, d & 3);
        block = d < 0 ? 6 : d >= 4 ? 5 : 0;
    }
    const int n = (coord.x<<0) | (coord.y<<2) | (coord.z<<4);
    ok = checkMask(shared_data.compressed_occupancy[block], n);
    return shared_data.tsdf[block][n];
}

void accumulateTSDFGrad(const int delta, const int axis, const float df){
    int block = 0;
    ivec3 coord = ivec3(0);
    if(axis == 0u){
        int d = int(gl_LocalInvocationID.x) + delta;
        coord = ivec3(d & 3, gl_LocalInvocationID.y, gl_LocalInvocationID.z);
        block = d < 0 ? 2 : d >= 4 ? 1 : 0;
    }else if(axis == 1u){
        int d = int(gl_LocalInvocationID.y) + delta;
        coord = ivec3(gl_LocalInvocationID.x, d & 3, gl_LocalInvocationID.z);
        block = d < 0 ? 4 : d >= 4 ? 3 : 0;
    }else{
        int d = int(gl_LocalInvocationID.z) + delta;
        coord = ivec3(gl_LocalInvocationID.x, gl_LocalInvocationID.y, d & 3);
        block = d < 0 ? 6 : d >= 4 ? 5 : 0;
    }
    const int n = (coord.x<<0) | (coord.y<<2) | (coord.z<<4);
    atomicAdd(shared_data.tsdf_grads[block][n], df);
}

float finiteDiffs(bool b0, bool b1, bool b2,
                  float f0, float f1, float f2,
                  ___inout bool ok){
    float f = 0.0f;
    if(b0 && b1 && b2){
        f = f1 - f2;
    }else if(b0 && b1){
        f = (f1 - f0) * 2.0f;
    }else if(b0 && b2){
        f = (f0 - f2) * 2.0f;
    }else{
        ok = false;
    }
    return f;
}

void d_finiteDiffs(bool b0, bool b1, bool b2,
                  ___inout float df0, ___inout float df1, ___inout float df2,
                  const float df,
                  ___inout bool ok){
    if(b0 && b1 && b2){
        df1 += df;
        df2 -= df;
    }else if(b0 && b1){
        df0 -= df * 2.0f;
        df1 += df * 2.0f;
    }else if(b0 && b2){
        df0 += df * 2.0f;
        df2 -= df * 2.0f;
    }else{
        ok = false;
    }
}

vec3 finiteDiffs(const int scale, ___out bool ok, ___out float avgTSDF, ___out float tsdf){

    bool b0, b1, b2, b3, b4, b5, b6;
    float f0 = tsdf = readCenterTSDF(b0);
    float f1 = readTSDF(+scale, 0, b1);
    float f2 = readTSDF(-scale, 0, b2);
    float f3 = readTSDF(+scale, 1, b3);
    float f4 = readTSDF(-scale, 1, b4);
    float f5 = readTSDF(+scale, 2, b5);
    float f6 = readTSDF(-scale, 2, b6);

    ok = true;
    vec3 N = vec3(0);
    N.x = finiteDiffs(b0, b1, b2, f0, f1, f2, ok);
    N.y = finiteDiffs(b0, b3, b4, f0, f3, f4, ok);
    N.z = finiteDiffs(b0, b5, b6, f0, f5, f6, ok);

    const int neighbors = int(b0) + int(b1) + int(b2) + int(b3) + int(b4) + int(b5) + int(b6);
    avgTSDF = neighbors == 0 ? 0.0f : (f0 + f1 + f2 + f3 + f4 + f5 + f6) / float(neighbors);

    if(!ok) N = vec3(0.0f);
    return N / float(scale);
}

void d_finiteDiffs(const int scale, ___inout bool ok, vec3 dN){

    if(!ok){
        return;
    }

    dN *= float(scale);

    bool b0, b1, b2, b3, b4, b5, b6;
    readCenterTSDF(b0);
    readTSDF(+scale, 0, b1);
    readTSDF(-scale, 0, b2);
    readTSDF(+scale, 1, b3);
    readTSDF(-scale, 1, b4);
    readTSDF(+scale, 2, b5);
    readTSDF(-scale, 2, b6);

    float df0 = 0.0f, df1 = 0.0f, df2 = 0.0f, df3 = 0.0f, df4 = 0.0f, df5 = 0.0f, df6 = 0.0f;

    ok = true;
    d_finiteDiffs(b0, b1, b2, df0, df1, df2, dN.x, ok);
    d_finiteDiffs(b0, b3, b4, df0, df3, df4, dN.y, ok);
    d_finiteDiffs(b0, b5, b6, df0, df5, df6, dN.z, ok);

    if(ok){
        atomicAdd(shared_data.tsdf_grads[0][gl_LocalInvocationIndex], df0);
        accumulateTSDFGrad(+scale, 0, df1);
        accumulateTSDFGrad(-scale, 0, df2);
        accumulateTSDFGrad(+scale, 1, df3);
        accumulateTSDFGrad(-scale, 1, df4);
        accumulateTSDFGrad(+scale, 2, df5);
        accumulateTSDFGrad(-scale, 2, df6);
    }

}

float laplacian(bool b0, bool b1, bool b2, bool b3, bool b4,
                  float f0, float f1, float f2, float f3, float f4,
                  const float t,
                  ___inout bool ok){
    // b4 b2 b0 b1 b3
    // f4 f2 f0 f1 f3
    float l = 0.0f;
//    if(b4 && b3 && b1 && b2 && b0){
//        l += 2.0f * f0 - (mix(f1, f3, t) + mix(f2, f4, t)) / (1.0f + t);
//    } else
    if(b1 && b2 && b0){
        l += 2.0f * f0 - (f1 + f2);
    }else{
        ok = false;
    }
    return l;
}

void dLaplacian(bool b0, bool b1, bool b2, bool b3, bool b4,
                 ___inout float df0, ___inout float df1, ___inout float df2, ___inout float df3, ___inout float df4,
                const float t,
                const float dl,
                ___inout bool ok){
    // b4 b2 b0 b1 b3
    // f4 f2 f0 f1 f3
    if(b4 && b3 && b1 && b2 && b0){
        df0 += dl * 2.0f;
        const float inv = 1.0f / (1.0f + t);
        df1 -= dl * (1.0f - t) * inv;
        df2 -= dl * (1.0f - t) * inv;
        df3 -= dl * t * inv;
        df4 -= dl * t * inv;
    } else if(b1 && b2 && b0){
        df0 += dl * 2.0f;
        df1 -= dl;
        df2 -= dl;
    }else{
        ok = false;
    }

}

vec3 safeNormalize(vec3 N){
    return N * inversesqrt(dot(N, N) + 1.0E-6f);
}
float lengthSquared(vec3 N){
    return dot(N, N);
}

vec3 safeNormalizeJacobian(vec3 dY, vec3 X){
    // Y = safeNormalize(X)
    // dX = dY * safeNormalizeJacobian(dY, X)
    const float l2 = dot(X, X);
    if(l2 < 1.0E-6f){
        return vec3(0.0f);
    }else{
        const float invl = inversesqrt(l2 + 1.0E-6f);
        return (dY - X * (invl * invl * dot(dY, X))) * invl;
    }
}


/**
 * Compute normalized normals with finite differences
 */
void computeNormals() {
    const int block_id = int(gl_WorkGroupID.x);

    if(!readNodeAtlasCoords(block_id)){
        return;
    }

    readTSDFValues();

    bool b;
    float avgTSDF, tsdf;
    vec3 N = finiteDiffs(1, b, avgTSDF, tsdf);
    vec3 nN = safeNormalize(N);

    const int nodeAtlasCoord = shared_data.nodeAtlasCoords[0];
    const ivec3 leafAtlasCoords = (unpackivec3(nodeAtlasCoord) << 2) | ivec3(gl_LocalInvocationID);

    imageStore(restrict image3D(svo.normals.img), leafAtlasCoords, vec4(nN, 0.0f));
}

vec3 read_N(const int delta, const int axis, ___out bool ok) {
    int block = 0;
    ivec3 coord = ivec3(0);
    if(axis == 0){
        int d = int(gl_LocalInvocationID.x) + delta;
        coord = ivec3(d & 3, gl_LocalInvocationID.y, gl_LocalInvocationID.z);
        block = d < 0 ? 2 : d >= 4 ? 1 : 0;
    }else if(axis == 1){
        int d = int(gl_LocalInvocationID.y) + delta;
        coord = ivec3(gl_LocalInvocationID.x, d & 3, gl_LocalInvocationID.z);
        block = d < 0 ? 4 : d >= 4 ? 3 : 0;
    }else{
        int d = int(gl_LocalInvocationID.z) + delta;
        coord = ivec3(gl_LocalInvocationID.x, gl_LocalInvocationID.y, d & 3);
        block = d < 0 ? 6 : d >= 4 ? 5 : 0;
    }
    const int n = (coord.x<<0) | (coord.y<<2) | (coord.z<<4);
    ok = checkMask(shared_data.compressed_occupancy[block], n);
    const int nodeAtlasCoord = shared_data.nodeAtlasCoords[block];
    const ivec3 leafAtlasCoords = (unpackivec3(nodeAtlasCoord) << 2) | coord;
    vec3 N = vec3(0.0f);
    if(ok){
        N = vec3(texelFetch(sampler3D(svo.normals.tex), leafAtlasCoords, 0));
    }
    return N;
}

vec3 computeAverageNormal(vec3 nN){
    bool ok = true;

    vec3 N2 = vec3(nN);
    N2 += read_N(+1, 0, ok);
    N2 += read_N(-1, 0, ok);
    N2 += read_N(+1, 1, ok);
    N2 += read_N(-1, 1, ok);
    N2 += read_N(+1, 2, ok);
    N2 += read_N(-1, 2, ok);

//    nN2 += read_N(+2, 0, ok);
//    nN2 += read_N(-2, 0, ok);
//    nN2 += read_N(+2, 1, ok);
//    nN2 += read_N(-2, 1, ok);
//    nN2 += read_N(+2, 2, ok);
//    nN2 += read_N(-2, 2, ok);
//
//    nN2 += read_N(+3, 0, ok);
//    nN2 += read_N(-3, 0, ok);
//    nN2 += read_N(+3, 1, ok);
//    nN2 += read_N(-3, 1, ok);
//    nN2 += read_N(+3, 2, ok);
//    nN2 += read_N(-3, 2, ok);
//
//    nN2 += read_N(+4, 0, ok);
//    nN2 += read_N(-4, 0, ok);
//    nN2 += read_N(+4, 1, ok);
//    nN2 += read_N(-4, 1, ok);
//    nN2 += read_N(+4, 2, ok);
//    nN2 += read_N(-4, 2, ok);

    N2 = safeNormalize(vec3(N2));
    return N2;
}

void computeNormalRegularizations(){
    const int block_id = int(gl_WorkGroupID.x);
    const int voxel_id = block_id * 64 + int(gl_LocalInvocationIndex);

    if(!readNodeAtlasCoords(block_id)){
        return;
    }

    zeroTSDFGrads();
    readTSDFValues();

    bool ok;
    float avgTSDF, tsdf;
    vec3 N = finiteDiffs(1, ok, avgTSDF, tsdf);
    vec3 nN = safeNormalize(N);

    const ivec3 leafAtlasCoords = (unpackivec3(shared_data.nodeAtlasCoords[0]) * 4) + ivec3(gl_LocalInvocationID);

    // photometric derivative with respect to the normalized normal
    vec3 dLphoto_dnN = vec3(texelFetch(sampler3D(svo.normals_grads.tex), leafAtlasCoords, 0));

    // multiply the regularizations by the visibility size since dLoss_dN and dLoss_dtsdf is proportional to the visibility
    float strength = 1.0f;
    uint visibility = uint(ArrayLoad(uint8_t, svo.visibilityCounters, voxel_id, uint8_t(0)));
    strength *= visibility > 0 ? visibility : 1.0f/sceneUniforms.hyperparameters.InvCamsInBatch;

    const float tsdf_falloff = 1.0f / (1.0f + abs(tsdf) * 5.0f);
    strength *= tsdf_falloff;


    const float EikonalReg = sceneUniforms.hyperparameters.EikonalReg * strength;
    const float SmoothNormalReg = sceneUniforms.hyperparameters.SmoothNormalReg * strength;

    const vec3 avg_N = computeAverageNormal(nN);
    vec3 dSmooth_dnN = (nN - avg_N) * SmoothNormalReg * 2.0f;
//    vec3 dSmooth_dnN = sign(nN - avg_N) * SmoothNormalReg * 2.0f * 0.01f * tsdf_falloff;

    if(sceneUniforms.hyperparameters.NonStickRegularization > 0.0f){
        const int margin = 1;
        const BlockDescriptor blockDescriptor = fetchBlockDescriptor(2, block_id);
        const ivec3 gridCoord = blockDescriptor.globalCoords * 4 + ivec3(gl_LocalInvocationID);

        const int d = min(min3(gridCoord), min3(svo.voxels_per_side - gridCoord - 1));
        if(d < margin){
            vec3 expectedNormal = normalize(-vec3(
                    gridCoord.x < margin,
                    gridCoord.y < margin,
                    gridCoord.z < margin
                    ) + vec3(
                    gridCoord.x > svo.voxels_per_side.x - 1 - margin,
                    gridCoord.y > svo.voxels_per_side.y - 1 - margin,
                    gridCoord.z > svo.voxels_per_side.z - 1 - margin
            ));
            dSmooth_dnN += (nN - expectedNormal) * sceneUniforms.hyperparameters.NonStickRegularization * 2.0f;
        }
    }

    vec3 dLoss_dN = safeNormalizeJacobian(dLphoto_dnN + dSmooth_dnN, N);

    const bool UseGeometricEikonal = true;

    const float S = 1.0f / sceneUniforms.hyperparameters.TSDFInverseSlope;
    // Eikonal reg
    if(!UseGeometricEikonal){
        const vec3 G = 0.5f * N;
        const float l = length(G) + 1.0E-3f;

        // L2 Eikonal:  L_Eikonal = (l - S)^2;
//        const float dEikonal_dl = 2.0f * (l - S) * EikonalReg;

        // L1 Eikonal:   L_Eikonal = abs(l - S);
//        const float dEikonal_dl = sign(l - S) * EikonalReg;

        // L2 Eikonal:  L_Eikonal = (l - S)^2 + (1/l - S)^2;
        const float dEikonal_dl = 2.0f * ( log(l) - log(S) ) / l * EikonalReg * 1.0f;

        dLoss_dN += dEikonal_dl * G / l;
    }
    d_finiteDiffs(1, ok, dLoss_dN);

    barrier();

    if(ok){
        // geometric eikonal
        if(UseGeometricEikonal){
            const BlockDescriptor blockDescriptor = fetchBlockDescriptor(2, block_id);

            float tsdf2;
            const vec3 ws = toWorldCoord(vec3(blockDescriptor.globalCoords * 4 + ivec3(gl_LocalInvocationID)) + 0.5f);
            const bool ok2 = getConvolvedTSDFAtLocation(ws - nN * sign(tsdf) * svo.voxel_size, tsdf2);

            float dtsdf = 0.0f;
            if(ok2){
                const float expected_tsdf = tsdf - sign(tsdf) * S;
                dtsdf += 2.0f*(expected_tsdf - tsdf2);
                dtsdf += 2.0f*(expected_tsdf - tsdf2) / (min(abs(expected_tsdf), abs(tsdf2)) + 0.1f);
            }
            shared_data.tsdf_grads[0][gl_LocalInvocationIndex] += dtsdf * EikonalReg * tsdf_falloff;
        }
    }


    writeTSDFGrads();

}

#endif /* COMMON_NORMALS_H_ */

