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

#include "MLP_Cuda.cuh"

#include <chrono>
#include <iostream>
#include "../../../resources/shaders/common/MLP_Defines.h"

#include "Common.cuh"
#include "Convolution.cuh"
#include "projection.cuh"

#include <mma.h>
#include <cuda_device_runtime_api.h>

using namespace nvcuda;

#define ACTIVATION_A ReLU
#define ACTIVATION_B ReLU
#define ACTIVATION_C Sigmoid
#define WARP_MASK 0xFFFFFFFF

__device__ inline int mat_offset(const int x, const int y, const int ldm){
    return x + y * ldm;
}

struct MLP_Cuda_Data {
    float A[NEURONS][MLP_Input_size];
    float B[NEURONS][NEURONS];
    float C[MLP_Output_size][NEURONS];

    float dLoss_dA[NEURONS][MLP_Input_size];
    float dLoss_dB[NEURONS][NEURONS];
    float dLoss_dC[MLP_Output_size][NEURONS];

    __half A16f[NEURONS][MLP_Input_size];
    __half B16f[NEURONS][NEURONS];
    __half C16f[MLP_Output_size][NEURONS];

    float2 adam_A[NEURONS][MLP_Input_size];
    float2 adam_B[NEURONS][ NEURONS];
    float2 adam_C[MLP_Output_size][NEURONS];
};

__device__ inline void fill_mat(__half* __restrict dst, __half* __restrict src, const int R, const int C, const int src_ldm, const int dst_ldm){
    for(int i = int(threadIdx.x); i < R*C; i += int(blockDim.x)){
        const int r = i / C;
        const int c = i % C;
        dst[c + r * dst_ldm] = src[c + r * src_ldm];
    }
}
__device__ inline void zero_mat(float* __restrict dst, const int R, const int C, const int dst_ldm){
    for(int i = int(threadIdx.x); i < R*C; i += int(blockDim.x)){
        const int r = i / C;
        const int c = i % C;
        dst[c + r * dst_ldm] = 0.0f;
    }
}

struct get_func{
    const __half* __restrict__ ptr;
    const uint idx;
    const uint ldm;
    __device__ inline float get_float(const int b) const{
        return __half2float(ptr[ldm * b + idx]);
    }
    __device__ inline __half get_half(const int b) const{
        return ptr[ldm * b + idx];
    }
    __device__ inline __half2 get_half2(const int b) const{
        return make_half2(ptr[ldm * (2*b+0) + idx], ptr[ldm * (2*b+1) + idx]);
    }
    __device__ inline Half4 get_half4(const int b) const{
        return Half4(ptr[ldm * (4*b+0) + idx], ptr[ldm * (4*b+1) + idx], ptr[ldm * (4*b+2) + idx], ptr[ldm * (4*b+3) + idx]);
    }
};

struct set_func{
    __half* __restrict__ ptr;
    const uint idx;
    const uint ldm;

    __device__ inline void operator()(int b, float v) const{
        ptr[ldm * b + idx] = __float2half(v);
    }
    __device__ inline void operator()(int b, __half v) const{
        ptr[ldm * b + idx] = v;
    }
    __device__ inline void operator()(int b, __half2 v) const{
        ptr[ldm * (2*b+0) + idx] = v.x;
        ptr[ldm * (2*b+1) + idx] = v.y;
    }
    __device__ inline void operator()(int b, Half4 v) const{
        ptr[ldm * (4*b+0) + idx] = v.xy.x;
        ptr[ldm * (4*b+1) + idx] = v.xy.y;
        ptr[ldm * (4*b+2) + idx] = v.zw.x;
        ptr[ldm * (4*b+3) + idx] = v.zw.y;
    }
};

__device__ inline bool read_descriptor(
                                const Cuda_PerBatchInputData& perBatchData,
                                const int voxel_index,
                                BlockDescriptorCuda& descriptor,
                                int& coarse_block_id,
                                const bool frustum_culling) {

    const int voxel_block_id = voxel_index / 64;

    if (voxel_block_id >= 0 && voxel_block_id < perBatchData.numBlockDescriptors) {
        if(frustum_culling){
            const bool visible = ((perBatchData.frustumTileVisibility[voxel_block_id / 32] >> (voxel_block_id % 32)) & 1) != 0;
            if(!__any_sync(uint(-1), visible)){
                return false;
            }
        }

        descriptor = perBatchData.blockDescriptorLevel[2].blocks[voxel_block_id];
    }else{
        return false;
    }
    if (descriptor.allocated != ALLOCATED) {
        return false;
    }

    coarse_block_id = read_int_from_surface(perBatchData.blockDescriptorLevel[0].occupancy_surf, descriptor.globalCoords / 4);
    if(coarse_block_id >= 0){
        coarse_block_id = wind3D(unpackivec3(coarse_block_id), perBatchData.blockDescriptorLevel[1].compressedOccupancyTextureSide);
    }

    return true;
}

__device__ inline bool checkMask(
        const Cuda_PerBatchInputData& perBatchData, const int voxel_index, bool &ok){
    const int voxel_block_id = voxel_index / 64;
    const int n = voxel_index % 64;
    const uint64_t mask = perBatchData.blockDescriptorLevel[2].compressedOccupancy[voxel_block_id];
    ok = (mask & (1ULL << n)) != 0;

    uint2 mask_halves;
    memcpy(&mask_halves, &mask, sizeof(uint64_t));

    return (n < 32 ? mask_halves.x : mask_halves.y) != 0;
}

__device__ inline bool read_indices(
        const Cuda_PerBatchInputData& perBatchData, const int voxel_index,
                                     const BlockDescriptorCuda& descriptor,
                                     int3 &leafAtlasCoords, float3& voxelCenter, float3& coarseFrac,
                                     uchar4& local_indices,
                                     Half4& normal,
                                     Half4& dLoss_dCi,
                                     float& tsdf,
                                     const bool &ok,
                                     const bool forward) {
    const int voxel_block_id = voxel_index / 64;

    const int3 localCoords = make_int3(voxel_index % 4, (voxel_index / 4) % 4, (voxel_index / 16) % 4);
    const int3 voxel_global_coords = descriptor.globalCoords * 4 + localCoords;

    leafAtlasCoords = unwind3D(voxel_block_id, perBatchData.blockDescriptorLevel[2].compressedOccupancyTextureSide) * 4 + localCoords;
    voxelCenter = toWorldCoord(make_float3(voxel_global_coords) + 0.5f, perBatchData.voxel_size, perBatchData.minCorner);
    coarseFrac = (make_float3(voxel_global_coords % 16) + 0.5f) / 16.0f;

    // x (y, z) | y (z, x) | z (x,y)
    const auto coil2D = [](int2 c0, int2 c1){
        return c0.y * 64 + c0.x * 16 + c1.y * 4 + c1.x;
    };
    local_indices.x = coil2D(make_int2(descriptor.globalCoords.y % 4, descriptor.globalCoords.z % 4), make_int2(localCoords.y, localCoords.z));
    local_indices.y = coil2D(make_int2(descriptor.globalCoords.z % 4, descriptor.globalCoords.x % 4), make_int2(localCoords.z, localCoords.x));
    local_indices.z = coil2D(make_int2(descriptor.globalCoords.x % 4, descriptor.globalCoords.y % 4), make_int2(localCoords.x, localCoords.y));
    local_indices.w = 0;

    if(ok){
        normal = read_half4_from_surface(perBatchData.normals_surf, leafAtlasCoords);
        tsdf = read_half_from_surface(perBatchData.convolved_tsdf, leafAtlasCoords);
        if(!forward){
            dLoss_dCi = ((Half4*)perBatchData.voxels_colors_grads_linear)[voxel_index];
        }
    }

    if(!forward && __all_sync(WARP_MASK, dLoss_dCi == Half4())){
        return false;
    }

    return true;
}

__device__ inline float getLerpWeight(const int i, const float3 frac){
    switch(i){
        case 0: return ((1.0f - frac.x) * (1.0f - frac.y) * (1.0f - frac.z));
        case 1: return (        frac.x  * (1.0f - frac.y) * (1.0f - frac.z));
        case 2: return ((1.0f - frac.x) *         frac.y  * (1.0f - frac.z));
        case 3: return (        frac.x  *         frac.y  * (1.0f - frac.z));
        case 4: return ((1.0f - frac.x) * (1.0f - frac.y) *         frac.z );
        case 5: return (        frac.x  * (1.0f - frac.y) *         frac.z );
        case 6: return ((1.0f - frac.x) *         frac.y  *         frac.z );
        case 7: return (        frac.x  *         frac.y  *         frac.z );
    }
    return 0.0f;
}

__device__ inline Half4 envmap_sampling(
        const Cuda_PerBatchInputData& perBatchData,
        const Cuda_PerCamInputData& perCamData,
        const int coarse_block_id,
        const int band,
        const float3 R, // normalized sampling vector in [-1, +1]
        const float3 frac
        ){

    const float x = R.x, y = R.y, z = R.z;

    float3 fetchCoords = make_float3(make_float2(unwind2D(coarse_block_id, perBatchData.packed_angular_features_half_dims.x) ), 0) * 2.0f;
    fetchCoords += frac + 0.5f;

    const auto lerp_beta_j = [&](const int j){
        return Half4(tex3D<float4>(perBatchData.packed_angular_features[band], fetchCoords.x, fetchCoords.y, fetchCoords.z + float(j*2)));
    };

    Half4 F = Half4();

    if(perCamData.Visualization_SH_Order >= 1){
        F = lerp_beta_j(0);
    }

    if(perCamData.Visualization_SH_Order >= 2){
        F += lerp_beta_j(1) * x;
        F += lerp_beta_j(2) * y;
        F += lerp_beta_j(3) * z;
    }

    if(perCamData.Visualization_SH_Order >= 3){
        F += lerp_beta_j(4) * (x*y);
        F += lerp_beta_j(5) * (y*z);
        F += lerp_beta_j(6) * (3.0f*z*z - 1.0f);
        F += lerp_beta_j(7) * (x*z);
        F += lerp_beta_j(8) * (x*x-y*y);
    }

    if(perCamData.Visualization_SH_Order >= 4){
        F += lerp_beta_j( 9) * y * (3.0f * x*x - y*y);
        F += lerp_beta_j(10) * (x*y*z);
        F += lerp_beta_j(11) * y * (5.0f*z*z - 1.0f);
        F += lerp_beta_j(12) * z * (5.0f*z*z - 3.0f);
        F += lerp_beta_j(13) * x * (5.0f*z*z - 1.0f);
        F += lerp_beta_j(14) * z * (x*x - y*y);
        F += lerp_beta_j(15) * x * (x*x - 3.0f*y*y);
    }

    return Half4(F);
}

__device__ inline Half4 d_envmap_sampling(
        const Cuda_PerBatchInputData& perBatchData,
        const Cuda_PerCamInputData& perCamData,
        const int coarse_block_id,
        const int band,
        const float3 R, // normalized sampling vector in [-1, +1]
        const float3 frac,
        const Half4 dL_dF,
        __half *__restrict__ smem,
        const uint ldm
){

    const float x = R.x, y = R.y, z = R.z;
    const int lane = threadIdx.x % 32;

    if(perBatchData.angular_features_sh_coeffs <= 16){

        get_func getter{smem, threadIdx.x, ldm};
        set_func setter{smem, threadIdx.x, ldm};

        __syncwarp();
        setter( 0, 1.0f );
        setter( 1, x );
        setter( 2, y );
        setter( 3, z );
        setter( 4, (x*y) );
        setter( 5, (y*z) );
        setter( 6, (3.0f*z*z - 1.0f) );
        setter( 7, (x*z) );
        setter( 8, (x*x-y*y) );
        setter( 9, y * (3.0f * x*x - y*y) );
        setter(10, (x*y*z) );
        setter(11, y * (5.0f*z*z - 1.0f) );
        setter(12, z * (5.0f*z*z - 3.0f) );
        setter(13, x * (5.0f*z*z - 1.0f) );
        setter(14, z * (x*x - y*y) );
        setter(15, x * (x*x - 3.0f*y*y) );
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> left[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> right[2];
        wmma::fragment<wmma::accumulator, 16, 16, 16, __half> accumulator;

        const int warp_id = int(threadIdx.x) / warpSize;
        const int col = warp_id * 32;

        // load transposed
        wmma::load_matrix_sync(right[0], smem + mat_offset( 0 + col, 0, ldm), ldm);
        wmma::load_matrix_sync(right[1], smem + mat_offset(16 + col, 0, ldm), ldm);

        __syncwarp();
        setter(0, dL_dF * ((1.0f - frac.x) * (1.0f - frac.y) * (1.0f - frac.z)));
        setter(1, dL_dF * ((       frac.x) * (1.0f - frac.y) * (1.0f - frac.z)));
        setter(2, dL_dF * ((1.0f - frac.x) * (       frac.y) * (1.0f - frac.z)));
        setter(3, dL_dF * ((       frac.x) * (       frac.y) * (1.0f - frac.z)));
        setter(4, dL_dF * ((1.0f - frac.x) * (1.0f - frac.y) * (       frac.z)));
        setter(5, dL_dF * ((       frac.x) * (1.0f - frac.y) * (       frac.z)));
        setter(6, dL_dF * ((1.0f - frac.x) * (       frac.y) * (       frac.z)));
        setter(7, dL_dF * ((       frac.x) * (       frac.y) * (       frac.z)));
        __syncwarp();

        wmma::fill_fragment(accumulator, 0.0f);
        wmma::load_matrix_sync(left[0], smem + mat_offset( 0 + col,  0, ldm), ldm);
        wmma::load_matrix_sync(left[1], smem + mat_offset(16 + col,  0, ldm), ldm);
        wmma::mma_sync(accumulator, left[0], right[0], accumulator);
        wmma::mma_sync(accumulator, left[1], right[1], accumulator);
        wmma::store_matrix_sync(smem + mat_offset( 0 + col,  0, ldm), accumulator, ldm, wmma::mem_row_major);
        __syncwarp();

        wmma::fill_fragment(accumulator, 0.0f);
        wmma::load_matrix_sync(left[0], smem + mat_offset( 0 + col, 16, ldm), ldm);
        wmma::load_matrix_sync(left[1], smem + mat_offset(16 + col, 16, ldm), ldm);
        wmma::mma_sync(accumulator, left[0], right[0], accumulator);
        wmma::mma_sync(accumulator, left[1], right[1], accumulator);
        wmma::store_matrix_sync(smem + mat_offset( 0 + col,  16, ldm), accumulator, ldm, wmma::mem_row_major);
        __syncwarp();

        if(lane < perBatchData.angular_features_sh_coeffs){
            #pragma unroll
            for(int i=0; i<8; i++){
                Half4 dB = getter.get_half4(i);
                global_atomicAdd(&((Half4*)perBatchData.angular_features_grads[band])[coarse_block_id*8*perBatchData.angular_features_sh_coeffs + lane*8 + i], dB);
            }
        }
        __syncwarp();

    }else{

        for(int i=0; i<8; i++){
            const float w = getLerpWeight(i, frac);

            const auto accumulate = [&](const int j, const float Yj){
                const Half4 tmp = warpReduce(dL_dF * (Yj * w), WARP_MASK);
                if(lane == 0){
                    const int k = i * perBatchData.angular_features_sh_coeffs + j;
                    ((Half4*)smem)[(k % 8) + (ldm / 4) * (k / 8)] = tmp;
                }
            };

            accumulate( 0, 1.0f );

            if(perBatchData.angular_features_sh_order >= 2) {
                accumulate( 1, x );
                accumulate( 2, y );
                accumulate( 3, z );
            }

            if(perBatchData.angular_features_sh_order >= 3) {
                accumulate( 4, (x*y) );
                accumulate( 5, (y*z) );
                accumulate( 6, (3.0f*z*z - 1.0f) );
                accumulate( 7, (x*z) );
                accumulate( 8, (x*x-y*y) );
            }

            if(perBatchData.angular_features_sh_order >= 4) {
                accumulate( 9, y * (3.0f * x*x - y*y) );
                accumulate(10, (x*y*z) );
                accumulate(11, y * (5.0f*z*z - 1.0f) );
                accumulate(12, z * (5.0f*z*z - 3.0f) );
                accumulate(13, x * (5.0f*z*z - 1.0f) );
                accumulate(14, z * (x*x - y*y) );
                accumulate(15, x * (x*x - 3.0f*y*y) );
            }
        }

        for(int k = lane; k < perBatchData.angular_features_sh_coeffs*8*2; k += 32){
            const __half2 f = ((__half2*)smem)[(k % 16) + (ldm / 2) * (k / 16)];
            atomicAdd(&((__half2*)perBatchData.angular_features_grads[band])[
                    coarse_block_id*perBatchData.angular_features_sh_coeffs*8*2 + k], f); // TODO
        }

    }

    const float3 fetchCoords = make_float3(make_float2(unwind2D(coarse_block_id, perBatchData.packed_angular_features_half_dims.x) ), 0) * 2.0f + frac + 0.5f;

    const auto lerp_beta_j = [&](const int j){
        return tex3D<float4>(perBatchData.packed_angular_features[band], fetchCoords.x, fetchCoords.y, fetchCoords.z + float(j*2));
    };

    float4 dL_dF_32f = dL_dF.to_float4();
    float3 dLoss_dR = make_float3(0.0f);

    if(perBatchData.angular_features_sh_order >= 2) {
        dLoss_dR.x += dot(lerp_beta_j(1), dL_dF_32f);
        dLoss_dR.y += dot(lerp_beta_j(2), dL_dF_32f);
        dLoss_dR.z += dot(lerp_beta_j(3), dL_dF_32f);
    }

    if(perBatchData.angular_features_sh_order >= 3) {
        dLoss_dR += make_float3(y, x, 0) * dot(lerp_beta_j(4), dL_dF_32f);
        dLoss_dR += make_float3(0, z, y) * dot(lerp_beta_j(5), dL_dF_32f);
        dLoss_dR.z += 6.0f * z * dot(lerp_beta_j(6), dL_dF_32f);
        dLoss_dR += make_float3(z, 0, x) * dot(lerp_beta_j(7), dL_dF_32f);
        dLoss_dR += make_float3(2.0f * x, -2.0f * y, 0) * dot(lerp_beta_j(8), dL_dF_32f);
    }

    if(perBatchData.angular_features_sh_order >= 4){
        dLoss_dR  += make_float3(6.0f*x*y, 3.0f*(x*x - y*y), 0) * dot(lerp_beta_j( 9), dL_dF_32f);
        dLoss_dR  += make_float3(y*z, x*z, x*y) * dot(lerp_beta_j(10), dL_dF_32f);
        dLoss_dR  += make_float3(0, 5.0f*z*z - 1.0f, 10.0f*y*z) * dot(lerp_beta_j(11), dL_dF_32f);
        dLoss_dR.z  += 3.0f * (5.0f * z*z - 1.0f) * dot(lerp_beta_j(12), dL_dF_32f);
        dLoss_dR  += make_float3(5.0f*z*z - 1.0f, 0, 10.0f*x*z) * dot(lerp_beta_j(13), dL_dF_32f);
        dLoss_dR  += make_float3(2.0f*x*z, -2.0f*y*z, x*x - y*y) * dot(lerp_beta_j(14), dL_dF_32f);
        dLoss_dR  += make_float3(3.0f*(x*x - y*y), -6.0f*x*y, 0) * dot(lerp_beta_j(15), dL_dF_32f);
    }

    return Half4(dLoss_dR, 0.0f);
}

__device__ inline void load_features(
        const Cuda_PerBatchInputData& perBatchData,
        const int coarse_block_id, uchar4& local_indices,
       const set_func& setter,
       const bool disable_surface_features){
    // x (y, z) | y (z, x) | z (x,y)
    const int3 indices = make_int3(
            (perBatchData.numCoarseBlockDescriptors * 0 + coarse_block_id) * 256 + local_indices.x,
            (perBatchData.numCoarseBlockDescriptors * 1 + coarse_block_id) * 256 + local_indices.y,
            (perBatchData.numCoarseBlockDescriptors * 2 + coarse_block_id) * 256 + local_indices.z);

    #pragma unroll
    for(int band = 0; band < MLP_CUDA_MAX_SURFACE_FEATURE_BANDS; band++){
        Half4 f = Half4();
        if(!disable_surface_features && band < perBatchData.MLP_SURFACE_FEATURE_BANDS){
            const Half4 f0 = ((Half4*)perBatchData.features16f[band])[indices.x];
            const Half4 f1 = ((Half4*)perBatchData.features16f[band])[indices.y];
            const Half4 f2 = ((Half4*)perBatchData.features16f[band])[indices.z];
            f = f0 * f1 * f2;
        }
        setter(band, f);
    }
}

__device__ inline void buildLerpWeights(float3 f0, float (&weights)[8]){
    float3 f1 = 1.0f - f0;

    weights[0] = f1.x * f1.y * f1.z;
    weights[1] = f0.x * f1.y * f1.z;

    weights[2] = f1.x * f0.y * f1.z;
    weights[3] = f0.x * f0.y * f1.z;

    weights[4] = f1.x * f1.y * f0.z;
    weights[5] = f0.x * f1.y * f0.z;

    weights[6] = f1.x * f0.y * f0.z;
    weights[7] = f0.x * f0.y * f0.z;
}

__device__ inline void read_interpolated_color(
        const Cuda_PerBatchInputData& perBatchData, const float3 word_pos, Half4& color) {

    int atlasCoords[8];
    float3 fract_p;

    bool ok = true;
    {
        const float3 p = (word_pos - perBatchData.minCorner) / perBatchData.voxel_size - make_float3(0.5f);
        const float3 floor_p = make_float3(floor(p.x), floor(p.y), floor(p.z));
        fract_p = p - floor_p;
        const int3 int_p = make_int3(floor_p);

        if(int_p.x <= 0 || int_p.y <= 0 || int_p.z <= 0 ||
            int_p.x + 1 >= perBatchData.voxels_per_side.x ||
            int_p.y + 1 >= perBatchData.voxels_per_side.y ||
            int_p.z + 1 >= perBatchData.voxels_per_side.z)
        {
            return;
        }


        for(int i=0; i<8; i++){
            const int3 voxel_p = int_p + make_int3((i>>0)&1, (i>>1)&1, (i>>2)&1);
            const int3 coarseAncestry = voxel_p >> 4;
            atlasCoords[i] = read_int_from_surface(perBatchData.blockDescriptorLevel[0].occupancy_surf, coarseAncestry);
            ok = ok && (atlasCoords[i] >= 0);
        }

        if(!ok){
            return;
        }

        for(int i=0; i<8; i++){
            const int3 voxel_p = int_p + make_int3((i>>0)&1, (i>>1)&1, (i>>2)&1);
            const int3 node_p = voxel_p >> 2;
            const int3 fineAncestry = node_p & 3;

            atlasCoords[i] = read_int_from_surface(perBatchData.blockDescriptorLevel[1].occupancy_surf, (unpackivec3(atlasCoords[i])) * 4 + fineAncestry);
            if(atlasCoords[i] >= 0){
                const int block_id = wind3D(unpackivec3(atlasCoords[i]), perBatchData.blockDescriptorLevel[2].compressedOccupancyTextureSide);
                ok = ok && checkCompressedOccupancy(perBatchData.blockDescriptorLevel[2].compressedOccupancy[block_id], voxel_p & 3);
                atlasCoords[i] = (atlasCoords[i] * 4) + packivec3(voxel_p & 3);
            }else{
                ok = false;
            }
        }

    }

    if(!ok){
        return;
    }

    float weights[8];
    buildLerpWeights(fract_p, weights);
    color = Half4();
    for (int i = 0; i < 8; i++) {
        color += read_half4_from_surface(perBatchData.voxels_colors_surf, unpackivec3(atlasCoords[i])) * __float2half(weights[i]);
    }

}

__device__ inline float3 computeReflectedVec(float3 V, float3 N, float NdotV) {
    return V - 2.0f * NdotV * N;
}

__device__ inline Half4 computeReflectedVec(Half4 V, Half4 N, float NdotV) {
    return V - N * (NdotV * 2.0f);
}

__device__ inline float power2(float x){
    return x*x;
}

__device__ inline float power4(float x){
    float x2 = power2(x);
    return x2*x2;
}

__device__ inline float power5(float x){
    float x4 = power4(x);
    return x4*x;
}

__device__ inline void fill_batch_directional_features(
        const Cuda_PerBatchInputData& perBatchData,
        const Cuda_PerCamInputData& perCamData,
        const int coarse_block_id,
        const set_func& setter,
        const Half4 N,
        const Half4 V,
        const float3 frac,
        const bool normal_shading,
        const bool fresnel) {

    const float NdotV = normal_shading ? -1.0f : float(dot_h(N, V));
    const float3 R = make_float3((normal_shading ? N : computeReflectedVec(V, N, NdotV)).to_float4());

    for(int band = 0; band < MLP_CUDA_MAX_ANGULAR_FEATURE_BANDS; band++){
        Half4 f = Half4();
        if(band < perBatchData.MLP_ANGULAR_FEATURE_BANDS){
            f = envmap_sampling(perBatchData, perCamData, coarse_block_id, band, R, frac);
        }
        setter(MLP_CUDA_MAX_SURFACE_FEATURE_BANDS+band, f);
    }

    const float r1 = fresnel ? 1.0f + NdotV : 0.0f;
    const float r2 = r1*r1;
    const float r3 = r2*r1;
    const float r4 = r2*r2;
    const float r5 = r4*r1;

    setter(24, 0.0f);
    setter(25, 0.0f);
    setter(26, r5);
    setter(27, r4);
    setter(28, r3);
    setter(29, r2);
    setter(30, r1);
    setter(31, 1.0f);

}

__device__ inline Half4 compute_d_directional_features(
        const Cuda_PerBatchInputData& perBatchData,
        const Cuda_PerCamInputData& perCamData,
        const int coarse_block_id,
        const Half4 N, const Half4 V, const float3 frac,
        const get_func& getter,
        __half *__restrict__ smem,
        const uint ldm) {

    const float NdotV = float(dot_h(N, V));

    const float3 R = make_float3(computeReflectedVec(V, N, NdotV).to_float4());
    Half4 dLoss_dR = Half4();

    #pragma unroll
    for(int band = 0; band < MLP_CUDA_MAX_ANGULAR_FEATURE_BANDS; band++) {
        if (band < perBatchData.MLP_ANGULAR_FEATURE_BANDS) {
            Half4 d_feature = getter.get_half4(MLP_CUDA_MAX_SURFACE_FEATURE_BANDS+band);
            dLoss_dR += d_envmap_sampling(perBatchData, perCamData, coarse_block_id, band, R, frac, d_feature, smem, ldm);
        }
    }

    // Derivative of the reflect function with respect to N
    Half4 dLoss_dN = (dLoss_dR * NdotV + V * dot_h(N, dLoss_dR)) * -2.0f;

    const float r1 = 1.0f + NdotV;

    float dNdotV = getter.get_float(30) +
            r1*(2.0f*getter.get_float(29) +
                    r1*(3.0f*getter.get_float(28) +
                            r1*(4.0f*getter.get_float(27) +
                                    r1*(5.0f*getter.get_float(26)))));


    // Derivative of NdotV with respect to N
    dLoss_dN += V*dNdotV;

    return dLoss_dN;
}

template <typename A>
__device__ inline void apply_activation(wmma::fragment<wmma::accumulator, 16, 16, 16, __half>& accumulator){
    const A activation;
    for(int i=0; i<accumulator.num_elements/2; i++){
        const __half2 v = activation(__halves2half2(accumulator.x[2*i+0], accumulator.x[2*i+1]));
        accumulator.x[2*i+0] = v.x;
        accumulator.x[2*i+1] = v.y;
    }
}

template <typename A>
__device__ inline void apply_activation(wmma::fragment<wmma::accumulator, 16, 16, 16, __half> (&accumulator)[4]){
    apply_activation<A>(accumulator[0]);
    apply_activation<A>(accumulator[1]);
    apply_activation<A>(accumulator[2]);
    apply_activation<A>(accumulator[3]);
}

template<typename A>
__device__ inline void apply_d_activation(
        const wmma::fragment<wmma::accumulator, 16, 16, 16, __half>& accumulator,
        wmma::fragment<wmma::accumulator, 16, 16, 16, __half>& dst_tile) {
    const A activation;
    for(int i=0; i<accumulator.num_elements/2; i++){
        const __half2 v = make_half2(accumulator.x[2*i+0], accumulator.x[2*i+1]) *
                        activation.d(make_half2(dst_tile.x[2*i+0], dst_tile.x[2*i+1]));
        dst_tile.x[2*i+0] = v.x;
        dst_tile.x[2*i+1] = v.y;
    }
}

template <typename A>
__device__ __forceinline__ void layer_forward(
        const __half *__restrict__ weights_mat,
        const __half *__restrict__ activations_mat,
        __half *__restrict__ dest_mat,
        const uint ldm){

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> weights[4];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> activations[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> accumulator;
    const A activation_f;

    const int warp_id = int(threadIdx.x) / warpSize;
    const int col = warp_id * 32;

    wmma::load_matrix_sync(weights[0], weights_mat + mat_offset( 0,  0, ldm), ldm);
    wmma::load_matrix_sync(weights[1], weights_mat + mat_offset(16,  0, ldm), ldm);
    wmma::load_matrix_sync(weights[2], weights_mat + mat_offset( 0, 16, ldm), ldm);
    wmma::load_matrix_sync(weights[3], weights_mat + mat_offset(16, 16, ldm), ldm);

    // [0, 1]  @  [0, 1]
    // [2, 3]     [2, 3]

    wmma::load_matrix_sync(activations[0], activations_mat + mat_offset( 0 + col,  0, ldm), ldm);
    wmma::load_matrix_sync(activations[1], activations_mat + mat_offset( 0 + col, 16, ldm), ldm);

    wmma::fill_fragment(accumulator, 0.0f);
    wmma::mma_sync(accumulator, weights[0], activations[0], accumulator);
    wmma::mma_sync(accumulator, weights[1], activations[1], accumulator);
    apply_activation<A>(accumulator);
    wmma::store_matrix_sync(dest_mat + mat_offset( 0 + col,  0, ldm), accumulator, ldm, wmma::mem_row_major);

    wmma::fill_fragment(accumulator, 0.0f);
    wmma::mma_sync(accumulator, weights[2], activations[0], accumulator);
    wmma::mma_sync(accumulator, weights[3], activations[1], accumulator);
    apply_activation<A>(accumulator);
    wmma::store_matrix_sync(dest_mat + mat_offset( 0 + col, 16, ldm), accumulator, ldm, wmma::mem_row_major);

    wmma::load_matrix_sync(activations[0], activations_mat + mat_offset(16 + col,  0, ldm), ldm);
    wmma::load_matrix_sync(activations[1], activations_mat + mat_offset(16 + col, 16, ldm), ldm);

    wmma::fill_fragment(accumulator, 0.0f);
    wmma::mma_sync(accumulator, weights[0], activations[0], accumulator);
    wmma::mma_sync(accumulator, weights[1], activations[1], accumulator);
    apply_activation<A>(accumulator);
    wmma::store_matrix_sync(dest_mat + mat_offset(16 + col,  0, ldm), accumulator, ldm, wmma::mem_row_major);

    wmma::fill_fragment(accumulator, 0.0f);
    wmma::mma_sync(accumulator, weights[2], activations[0], accumulator);
    wmma::mma_sync(accumulator, weights[3], activations[1], accumulator);
    apply_activation<A>(accumulator);
    wmma::store_matrix_sync(dest_mat + mat_offset(16 + col, 16, ldm), accumulator, ldm, wmma::mem_row_major);

}

template<wmma::layout_t layout>
__device__ void wmma_atomic_add(float *__restrict__ p, const wmma::fragment<wmma::accumulator, 16, 16, 16, __half>& a, unsigned ldm){

    static_assert(layout == wmma::mem_row_major, "not implemented");

    const int lane_id = threadIdx.x % warpSize;
    const int x = 2 * (lane_id % 4);
    const int y = lane_id / 4;

    const auto check = [](__half f){
        if(__hisinf(f) || __hisnan(f)){
            printf("inf detected in mlp backward pass.\n");
            return 0.0f;
        }
        return float(f);
    };

    atomicAdd(p + mat_offset(x + 0, y + 0, ldm), check(a.x[0]));
    atomicAdd(p + mat_offset(x + 1, y + 0, ldm), check(a.x[1]));

    atomicAdd(p + mat_offset(x + 0, y + 8, ldm), check(a.x[2]));
    atomicAdd(p + mat_offset(x + 1, y + 8, ldm), check(a.x[3]));

    atomicAdd(p + mat_offset(x + 8, y + 0, ldm), check(a.x[4]));
    atomicAdd(p + mat_offset(x + 9, y + 0, ldm), check(a.x[5]));

    atomicAdd(p + mat_offset(x + 8, y + 8, ldm), check(a.x[6]));
    atomicAdd(p + mat_offset(x + 9, y + 8, ldm), check(a.x[7]));

}

/**
 * Given a layer Z = f_n(B @ Y)
 * Compute:
 *      dB += dZ @ Y.T
 *      dY = ( B.T @ dZ ) * F_n-1( Y )
 *
 * With F_k = f'_k o f-1_k
 *
 * @tparam ldm
 * @tparam A
 * @param dZ
 * @param Y
 * @param B16f
 * @param dB16f
 */
template <typename A>
__device__ void layer_backward(
        __half *__restrict__ dZ,
        __half *__restrict__ Y,
        __half *__restrict__ B16f,
        wmma::fragment<wmma::accumulator, 16, 16, 16, __half> (&dB)[4],
        const bool last,
        const uint ldm
) {
    const int warp_id = int(threadIdx.x) / warpSize;
    const int col = warp_id * 32;

    // Compute dB += dZ @ Y.T
    {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frags[4];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frags[2]; // transpose the b_frags

        wmma::load_matrix_sync(a_frags[0], dZ + mat_offset( 0 + col,  0, ldm), ldm);
        wmma::load_matrix_sync(a_frags[1], dZ + mat_offset(16 + col,  0, ldm), ldm);
        wmma::load_matrix_sync(a_frags[2], dZ + mat_offset( 0 + col, 16, ldm), ldm);
        wmma::load_matrix_sync(a_frags[3], dZ + mat_offset(16 + col, 16, ldm), ldm);

        // [0, 1]  @  [0, 1]
        // [2, 3]     [2, 3]

        wmma::load_matrix_sync(b_frags[0], Y + mat_offset( 0 + col,  0, ldm), ldm);
        wmma::load_matrix_sync(b_frags[1], Y + mat_offset(16 + col,  0, ldm), ldm);
        wmma::mma_sync(dB[0], a_frags[0], b_frags[0], dB[0]);
        wmma::mma_sync(dB[0], a_frags[1], b_frags[1], dB[0]);
        wmma::mma_sync(dB[2], a_frags[2], b_frags[0], dB[2]);
        wmma::mma_sync(dB[2], a_frags[3], b_frags[1], dB[2]);

        wmma::load_matrix_sync(b_frags[0], Y + mat_offset( 0 + col, 16, ldm), ldm);
        wmma::load_matrix_sync(b_frags[1], Y + mat_offset(16 + col, 16, ldm), ldm);
        wmma::mma_sync(dB[1], a_frags[0], b_frags[0], dB[1]);
        wmma::mma_sync(dB[1], a_frags[1], b_frags[1], dB[1]);
        wmma::mma_sync(dB[3], a_frags[2], b_frags[0], dB[3]);
        wmma::mma_sync(dB[3], a_frags[3], b_frags[1], dB[3]);

    }

    // Compute dY = (B.T @ dZ) * F(Y)
    // or
    // Compute dX += (A.T @ dY) * F(X)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frags[4]; // transpose the a_frags
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frags[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> accumulator;
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> dst_frags;

    wmma::load_matrix_sync(a_frags[0], B16f + mat_offset(0, 0, ldm), ldm);
    wmma::load_matrix_sync(a_frags[1], B16f + mat_offset(0, 16, ldm), ldm);
    wmma::load_matrix_sync(a_frags[2], B16f + mat_offset(16, 0, ldm), ldm);
    wmma::load_matrix_sync(a_frags[3], B16f + mat_offset(16, 16, ldm), ldm);


    // [0, 1]  @  [0, 1]
    // [2, 3]     [2, 3]

    wmma::load_matrix_sync(b_frags[0], dZ + mat_offset(0 + col, 0, ldm), ldm);
    wmma::load_matrix_sync(b_frags[1], dZ + mat_offset(0 + col, 16, ldm), ldm);

    wmma::fill_fragment(accumulator, 0.0f);
    wmma::mma_sync(accumulator, a_frags[0], b_frags[0], accumulator);
    wmma::mma_sync(accumulator, a_frags[1], b_frags[1], accumulator);
    if(!last){
        wmma::load_matrix_sync(dst_frags, Y + mat_offset(0 + col, 0, ldm), ldm, wmma::mem_row_major);
        apply_d_activation<A>(accumulator, dst_frags); // dst_frags = d_activation(dst_frags) * accumulator
    }
    wmma::store_matrix_sync(Y + mat_offset(0 + col, 0, ldm), last ? accumulator : dst_frags, ldm, wmma::mem_row_major);

    wmma::fill_fragment(accumulator, 0.0f);
    wmma::mma_sync(accumulator, a_frags[2], b_frags[0], accumulator);
    wmma::mma_sync(accumulator, a_frags[3], b_frags[1], accumulator);
    if(!last){
        wmma::load_matrix_sync(dst_frags, Y + mat_offset(0 + col, 16, ldm), ldm, wmma::mem_row_major);
        apply_d_activation<A>(accumulator, dst_frags); // dst_frags = d_activation(dst_frags) * accumulator
    }
    wmma::store_matrix_sync(Y + mat_offset(0 + col, 16, ldm), last ? accumulator : dst_frags, ldm, wmma::mem_row_major);

    wmma::load_matrix_sync(b_frags[0], dZ + mat_offset(16 + col, 0, ldm), ldm);
    wmma::load_matrix_sync(b_frags[1], dZ + mat_offset(16 + col, 16, ldm), ldm);

    wmma::fill_fragment(accumulator, 0.0f);
    wmma::mma_sync(accumulator, a_frags[0], b_frags[0], accumulator);
    wmma::mma_sync(accumulator, a_frags[1], b_frags[1], accumulator);
    if(!last){
        wmma::load_matrix_sync(dst_frags, Y + mat_offset(16 + col, 0, ldm), ldm, wmma::mem_row_major);
        apply_d_activation<A>(accumulator, dst_frags); // dst_frags = d_activation(dst_frags) * accumulator
    }
    wmma::store_matrix_sync(Y + mat_offset(16 + col, 0, ldm), last ? accumulator : dst_frags, ldm, wmma::mem_row_major);

    wmma::fill_fragment(accumulator, 0.0f);
    wmma::mma_sync(accumulator, a_frags[2], b_frags[0], accumulator);
    wmma::mma_sync(accumulator, a_frags[3], b_frags[1], accumulator);
    if(!last){
        wmma::load_matrix_sync(dst_frags, Y + mat_offset(16 + col, 16, ldm), ldm, wmma::mem_row_major);
        apply_d_activation<A>(accumulator, dst_frags); // dst_frags = d_activation(dst_frags) * accumulator
    }
    wmma::store_matrix_sync(Y + mat_offset(16 + col, 16, ldm), last ? accumulator : dst_frags, ldm, wmma::mem_row_major);


}

template <unsigned int R, unsigned int C, unsigned int ldm>
__device__ inline void global_reduce_d_weights(float *__restrict__ dest_mat, __half *__restrict__ src_mat, const float scale) {

    for(uint i = threadIdx.x; i < R*C; i += blockDim.x){
        const int r = i / C;
        const int c = i % C;
        const float f = __half2float(src_mat[c + r * ldm]);
        atomicAdd(dest_mat + i, scale * f);
    }

}

template<typename A, uint K>
__device__ inline Half4 last_layer_forward(const __half2 *__restrict__ left_mat,
                                           const __half *__restrict__ right_mat,
                                           const uint ldm) {
    // Compute [3 x K] * [K x BATCH_SIZE]

    A activation;

    __half2 X[K/2];
    #pragma unroll
    for (int i = 0; i < K/2; i++) {
        X[i] = make_half2(
                right_mat[threadIdx.x + (2 * i + 0) * ldm],
                right_mat[threadIdx.x + (2 * i + 1) * ldm]);
    }

    float value[3] = {};
    #pragma unroll
    for (int j = 0; j < 3; j++) {
        __half2 res = __float2half2_rn(0.0f);
        #pragma unroll
        for (int i = 0; i < K/2; i++) {
            res = __hfma2(left_mat[j * (K/2) + i], X[i], res);
        }
        value[j] = activation(__half2float(res.x + res.y));
    }
    return Half4(0.0f, value[0], value[1], value[2]);
}

/**
 * Compute dC16f += dW @ Z.T and dZ = (C16f.T @ dW) * f'(Z) with dW stored in Z
 *
 * @param dW
 * @param Z
 * @param dC16f
 */
 template<typename A, uint K>
__device__ inline void last_layer_backward(const Half4 dW, __half *__restrict__ Z, const __half2 *__restrict__ C16f, float *__restrict__ dC32f, const uint ldm){
    A activation;
    #pragma unroll
    for(int i=0; i<K/2; i++){
        __half2 z = make_half2(
                Z[threadIdx.x + ldm * (2 * i + 0)],
                Z[threadIdx.x + ldm * (2 * i + 1)]);

        const __half2 gx = warpReduce(z * dW.yy(), WARP_MASK);
        const __half2 gy = warpReduce(z * dW.zz(), WARP_MASK);
        const __half2 gz = warpReduce(z * dW.ww(), WARP_MASK);

        if(threadIdx.x % 32 == 0) {
            atomicAdd(&dC32f[2*i+0 + K * 0], gx.x);
            atomicAdd(&dC32f[2*i+1 + K * 0], gx.y);
            atomicAdd(&dC32f[2*i+0 + K * 1], gy.x);
            atomicAdd(&dC32f[2*i+1 + K * 1], gy.y);
            atomicAdd(&dC32f[2*i+0 + K * 2], gz.x);
            atomicAdd(&dC32f[2*i+1 + K * 2], gz.y);
        }

        const __half2 dz = activation.d(z) * (
                 C16f[i + (K / 2) * 0] * dW.yy() +
                 C16f[i + (K / 2) * 1] * dW.zz() +
                 C16f[i + (K / 2) * 2] * dW.ww()
            );

        Z[threadIdx.x + ldm * (2 * i + 0)] = dz.x;
        Z[threadIdx.x + ldm * (2 * i + 1)] = dz.y;
    }
}

__device__ void dump_matrix(const char* name, __half* matrix, int R, int C, int ldm){
    if(threadIdx.x == 0){
        printf("\nMatrix %s: [%d x %d]\n", name, R, C);
        for(int j=0; j<R; j++){
            for(int i=0; i<C; i++){
                if(i % 32 == 0) printf(" | ");
                printf("% .3f ", __half2float(matrix[j * ldm + i]));
            }
            printf("\n");
        }
    }
}
__device__ void dump_matrix(float* matrix, int R, int C){
    if(threadIdx.x == 0){
        printf("\nMatrix: [%d x %d]\n", R, C);
        for(int j=0; j<R; j++){
            for(int i=0; i<C; i++){
                printf("%.3f ", matrix[j * C + i]);
            }
            printf("\n");
        }
    }
}

__global__ void __launch_bounds__(1024) kernel_mlp_forward(
        const Cuda_PerBatchInputData perBatchData,
        const Cuda_PerCamInputData perCamData,
        const bool normal_shading, // true to compute the shading in the direction of the normal, the reflected direction is used otherwise
        const bool frustum_culling,
        const bool fresnel_term, // true to use the fresnel approximation learned by the MLP
        const bool disable_surface_features // true to set the surface features at zero
) {
    MLP_Cuda_Data* __restrict__ mlp = ((MLP_Cuda_Data*)perBatchData.mlp);
    const uint BATCH_SIZE = 1024; //blockDim.x;
    const uint ldm = BATCH_SIZE + NEURONS + NEURONS + 8; // A+B+BATCH_SIZE+PADDING

    extern __shared__ __half dynamic_alloc[]; // NEURONS * (A+B+BATCH_SIZE+PADDING)

    __half* const __restrict__ X = (__half*)dynamic_alloc; //NEURONS * BATCH_SIZE
    __half* const __restrict__ A16f = X + BATCH_SIZE;  //NEURONS * NEURONS
    __half* const __restrict__ B16f = A16f + NEURONS;  //NEURONS * NEURONS
    __shared__ __half C16f[MLP_Output_size*NEURONS];

    fill_mat(A16f, (__half*)mlp->A16f, NEURONS, MLP_Input_size, NEURONS, ldm);
    fill_mat(B16f, (__half*)mlp->B16f, NEURONS, NEURONS, NEURONS, ldm);
    fill_mat(C16f, (__half*)mlp->C16f, MLP_Output_size, NEURONS, NEURONS, NEURONS);

    __syncthreads();

    if(perBatchData.perCameraLatentCode && threadIdx.x < 32){
        // Replace the bias vector by the camera latent code
        A16f[mat_offset(31, threadIdx.x, ldm)] = perBatchData.cameraLatentCodes[perCamData.camIndex].code[threadIdx.x];
        B16f[mat_offset(31, threadIdx.x, ldm)] = perBatchData.cameraLatentCodes[perCamData.camIndex].code[threadIdx.x + 32];
    }

    __syncthreads();

    const int num_voxels = perBatchData.numBlockDescriptors * 64;
    const int num_batches = (num_voxels + BATCH_SIZE - 1) / BATCH_SIZE;
    for (int batch_index = int(blockIdx.x); batch_index < num_batches; batch_index += int(gridDim.x)) {
        bool ok = false;
        const int voxel_index = batch_index * int(blockDim.x) + int(threadIdx.x);

        BlockDescriptorCuda descriptor;
        int coarse_block_id;

        ok = read_descriptor(perBatchData, voxel_index, descriptor, coarse_block_id, frustum_culling);
        if(!ok){
            continue;
        }

        if(!checkMask(perBatchData, voxel_index, ok)){
            continue;
        }

        int3 leafAtlasCoords = make_int3(0);
        float3 voxelCenter = make_float3(0.0f);
        float3 coarseFrac = make_float3(0.0f);
        uchar4 local_indices;
        Half4 normal = Half4();
        Half4 dLoss_dCi = Half4();
        float tsdf = 0.0f;

        read_indices(perBatchData, voxel_index, descriptor,
                           leafAtlasCoords, voxelCenter, coarseFrac, local_indices,
                     normal, dLoss_dCi, tsdf, ok, true);


        set_func setter {X, threadIdx.x, ldm};

        const Half4 V = Half4(normalize(voxelCenter - perCamData.camCenter), 0);

        __syncwarp();
        load_features(perBatchData, coarse_block_id, local_indices, setter, disable_surface_features);
        fill_batch_directional_features(perBatchData, perCamData, coarse_block_id, setter, normal, V, coarseFrac, normal_shading, fresnel_term);

        __syncwarp();
        layer_forward<ACTIVATION_A>(A16f, X, X, ldm);
        __syncwarp();
        layer_forward<ACTIVATION_B>(B16f, X, X, ldm);
        __syncwarp();
        Half4 value = last_layer_forward<ACTIVATION_C, 32>((__half2 *) C16f, X, ldm);

        if (ok) {
            value.xy.x = tsdf;
            write_half4_to_surface(perBatchData.voxels_colors_surf, value, leafAtlasCoords);
        }
        __syncwarp();

    }
}

__global__ void kernel_mlp_show_sh_features(
        const Cuda_PerBatchInputData perBatchData,
      const Cuda_PerCamInputData perCamData,
      const bool normal_shading, // true to compute the shading in the direction of the normal, the reflected direction is used otherwise
      const bool frustum_culling,
      const int sh_band){

    bool ok = false;
    const int voxel_index = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);

    BlockDescriptorCuda descriptor;
    int coarse_block_id;

    ok = read_descriptor(perBatchData, voxel_index, descriptor, coarse_block_id, frustum_culling);
    if (!ok) {
        return;
    }

    const int voxel_block_id = voxel_index / 64;

    const int3 localCoords = make_int3(voxel_index % 4, (voxel_index / 4) % 4, (voxel_index / 16) % 4);
    const int3 voxel_global_coords = descriptor.globalCoords * 4 + localCoords;

    const int3 leafAtlasCoords = unwind3D(voxel_block_id, perBatchData.blockDescriptorLevel[2].compressedOccupancyTextureSide) * 4 + localCoords;
    const float3 voxelCenter = toWorldCoord(make_float3(voxel_global_coords) + 0.5f, perBatchData.voxel_size, perBatchData.minCorner);
    const float3 frac = (make_float3(voxel_global_coords % 16) + 0.5f) / 16.0f;

    const Half4 N = read_half4_from_surface(perBatchData.normals_surf, leafAtlasCoords);
    const float tsdf = read_half_from_surface(perBatchData.convolved_tsdf, leafAtlasCoords);

    const Half4 V = Half4(normalize(voxelCenter - perCamData.camCenter), 0);
    const float NdotV = normal_shading ? -1.0f : float(dot_h(N, V));
    const float3 R = make_float3((normal_shading ? N : computeReflectedVec(V, N, NdotV)).to_float4());
    const float x = R.x, y = R.y, z = R.z;

//    const int order = perBatchData.angular_features_sh_order;
//    const int current_coeffs = perBatchData.angular_features_sh_coeffs;
//    const int max_coeffs = 16;
//    __shared__ Half4 shared_data[8*max_coeffs];
//    for(int i = int(threadIdx.x); i < 8*current_coeffs; i += 64){
//        shared_data[i] = ((Half4*)perBatchData.angular_features16f[sh_band])[coarse_block_id * 8 * current_coeffs + i];
//    }
//    __syncthreads();

//    float w[8];
//    w[0] = ((1.0f - frac.x) * (1.0f - frac.y) * (1.0f - frac.z));
//    w[1] = (        frac.x  * (1.0f - frac.y) * (1.0f - frac.z));
//    w[2] = ((1.0f - frac.x) *         frac.y  * (1.0f - frac.z));
//    w[3] = (        frac.x  *         frac.y  * (1.0f - frac.z));
//    w[4] = ((1.0f - frac.x) * (1.0f - frac.y) *         frac.z );
//    w[5] = (        frac.x  * (1.0f - frac.y) *         frac.z );
//    w[6] = ((1.0f - frac.x) *         frac.y  *         frac.z );
//    w[7] = (        frac.x  *         frac.y  *         frac.z );
//
//    const auto lerp_beta_j = [&](const int j){
//        Half4 f = Half4();
//        #pragma unroll
//        for(int i=0; i<8; i++){
//            f += ((Half4*)shared_data)[j*8+i] * w[i];
//        }
//        return f;
//    };

    const float3 fetchCoords = make_float3(make_float2(unwind2D(coarse_block_id, perBatchData.packed_angular_features_half_dims.x) ), 0) * 2.0f + frac + 0.5f;
    const auto lerp_beta_j = [&](const int j){
        return Half4(tex3D<float4>(perBatchData.packed_angular_features[sh_band], fetchCoords.x, fetchCoords.y, fetchCoords.z + float(j*2)));
    };


    Half4 F = Half4();

    if(perCamData.Visualization_SH_Order >= 1){
        F = lerp_beta_j(0);
    }

    if(perCamData.Visualization_SH_Order >= 2){
        F += lerp_beta_j(1) * x;
        F += lerp_beta_j(2) * y;
        F += lerp_beta_j(3) * z;
    }

    if(perCamData.Visualization_SH_Order >= 3){
        F += lerp_beta_j(4) * (x*y);
        F += lerp_beta_j(5) * (y*z);
        F += lerp_beta_j(6) * (3.0f*z*z - 1.0f);
        F += lerp_beta_j(7) * (x*z);
        F += lerp_beta_j(8) * (x*x-y*y);
    }

    if(perCamData.Visualization_SH_Order >= 4){
        F += lerp_beta_j( 9) * y * (3.0f * x*x - y*y);
        F += lerp_beta_j(10) * (x*y*z);
        F += lerp_beta_j(11) * y * (5.0f*z*z - 1.0f);
        F += lerp_beta_j(12) * z * (5.0f*z*z - 3.0f);
        F += lerp_beta_j(13) * x * (5.0f*z*z - 1.0f);
        F += lerp_beta_j(14) * z * (x*x - y*y);
        F += lerp_beta_j(15) * x * (x*x - 3.0f*y*y);
    }

    Half4 value = Half4(F * 0.5f); // reduce the value for visualisation
    value.xy = __habs2(value.xy);
    value.zw = __habs2(value.zw);

    value.xy.x = tsdf;
    write_half4_to_surface(perBatchData.voxels_colors_surf, value, leafAtlasCoords);

}

__global__ void kernel_mlp_show_surface_features(
        const Cuda_PerBatchInputData perBatchData,
        const Cuda_PerCamInputData perCamData,
        const bool frustum_culling,
        const int band){

    bool ok = false;
    const int voxel_index = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);

    BlockDescriptorCuda descriptor;
    int coarse_block_id;

    ok = read_descriptor(perBatchData, voxel_index, descriptor, coarse_block_id, frustum_culling);
    if (!ok) {
        return;
    }

    const int voxel_block_id = voxel_index / 64;
    const int3 localCoords = make_int3(voxel_index % 4, (voxel_index / 4) % 4, (voxel_index / 16) % 4);

    // x (y, z) | y (z, x) | z (x,y)
    const auto coil2D = [](int2 c0, int2 c1){
        return c0.y * 64 + c0.x * 16 + c1.y * 4 + c1.x;
    };
    int4 local_indices;
    local_indices.x = coil2D(make_int2(descriptor.globalCoords.y % 4, descriptor.globalCoords.z % 4), make_int2(localCoords.y, localCoords.z));
    local_indices.y = coil2D(make_int2(descriptor.globalCoords.z % 4, descriptor.globalCoords.x % 4), make_int2(localCoords.z, localCoords.x));
    local_indices.z = coil2D(make_int2(descriptor.globalCoords.x % 4, descriptor.globalCoords.y % 4), make_int2(localCoords.x, localCoords.y));
    local_indices.w = 0;

    const int3 leafAtlasCoords = unwind3D(voxel_block_id, perBatchData.blockDescriptorLevel[2].compressedOccupancyTextureSide) * 4 + localCoords;
    const float tsdf = read_half_from_surface(perBatchData.convolved_tsdf, leafAtlasCoords);

    // x (y, z) | y (z, x) | z (x,y)
    const int3 indices = make_int3(
            (perBatchData.numCoarseBlockDescriptors * 0 + coarse_block_id) * 256 + local_indices.x,
            (perBatchData.numCoarseBlockDescriptors * 1 + coarse_block_id) * 256 + local_indices.y,
            (perBatchData.numCoarseBlockDescriptors * 2 + coarse_block_id) * 256 + local_indices.z);

    const Half4 f0 = ((Half4*)perBatchData.features16f[band])[indices.x];
    const Half4 f1 = ((Half4*)perBatchData.features16f[band])[indices.y];
    const Half4 f2 = ((Half4*)perBatchData.features16f[band])[indices.z];
    float4 value = (f0 * f1 * f2).to_float4();
    value *= 10.0f; // for visualization
    value = fabs(value) / (1.0f + fabs(value));

    value = make_float4(value.x, value.x, value.y, value.z);

    value.x = tsdf;
    write_half4_to_surface(perBatchData.voxels_colors_surf, Half4(value), leafAtlasCoords);

}


struct Vertex{
    float4 p;
    float4 n;
};

// col major 4x4 matrix
struct mat4x4{
    float4 c0, c1, c2, c3;
};

__device__ inline float4 operator*(const mat4x4& m, const float4& v){
    return m.c0 * v.x + m.c1 * v.y + m.c2 * v.z + m.c3 * v.w;
}
__device__ inline float4 operator*(const float4& v, const mat4x4& m){
    return make_float4(dot(v, m.c0), dot(v, m.c1), dot(v, m.c2), dot(v, m.c3));
}

__global__ void __launch_bounds__(64) kernel_vertex_colors(
        const Cuda_PerBatchInputData perBatchData,
       Vertex* vertices, int num_vertices, mat4x4 transform
) {

    const int vertex_index = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);

    if(vertex_index >= num_vertices){
        return;
    }

    const Vertex Vert = vertices[vertex_index];
    const float3 world_pos = make_float3(transform * Vert.p);

    Half4 value = Half4();
    read_interpolated_color(perBatchData, world_pos, value);

    const uint c =
        (min(int((value.yf()) * 255), 255) <<  0) |
        (min(int((value.zf()) * 255), 255) <<  8) |
        (min(int((value.wf()) * 255), 255) << 16) |
        (255 << 24);

    vertices[vertex_index].n.w = __uint_as_float(c);

}


__global__ void __launch_bounds__(1024) kernel_accumulate_tsdf_grads(const Cuda_PerBatchInputData perBatchData) {

    const int sm_count = int(gridDim.x);
    const int sm_id = int(blockIdx.x);
    const int blocks_per_sm = 16;

    const int3 local_coords = make_int3(threadIdx.x, threadIdx.y, threadIdx.z % 4);
    for (int block_id = sm_id * blocks_per_sm + int(threadIdx.z / 4); block_id < perBatchData.numBlockDescriptors; block_id += sm_count * blocks_per_sm) {

        const BlockDescriptorCuda descriptor = perBatchData.blockDescriptorLevel[2].blocks[block_id];
        if(descriptor.allocated != ALLOCATED){
            continue;
        }

        const int3 atlasCoords = unwind3D(block_id, perBatchData.blockDescriptorLevel[2].compressedOccupancyTextureSide);
        const int3 leafAtlasCoords = atlasCoords * 4 + local_coords;
        const int voxel_index = block_id * 64 + wind3D(local_coords, 4);

        float4 voxels_colors_grads = ((Half4*)perBatchData.voxels_colors_grads_linear)[voxel_index].to_float4();

        if(voxels_colors_grads == make_float4(0.0f)){
            continue; // this voxel did not contribute, skip the regularizations
        }

        if(perBatchData.ColorSmoothingReg > 0){
            float4 C = read_half4_from_surface(perBatchData.voxels_colors_surf, leafAtlasCoords).to_float4();
            float4 conv_C = read_half4_from_surface(perBatchData.convolved_voxels_colors, leafAtlasCoords).to_float4();
            // Smoothness regularizer
            float4 dConv = (C - conv_C) / (fminf(fabs(C), fabs(conv_C)) + 1.0E-3f) * perBatchData.ColorSmoothingReg * 2.0f;
            voxels_colors_grads += make_float4(0.0f, dConv.y, dConv.z, dConv.w);
        }

        float grads = read_float_from_surface(perBatchData.tsdf_grads, leafAtlasCoords);
        grads += voxels_colors_grads.x;
        write_float_to_surface(perBatchData.tsdf_grads, leafAtlasCoords, grads);

        ((Half4*)perBatchData.voxels_colors_grads_linear)[voxel_index] = Half4(voxels_colors_grads);
        perBatchData.visibilityCounters[voxel_index]++;
    }

}

template<typename A>
__device__ inline Half4 compute_dW(const Half4 W, const Half4 dLoss_dCi, const bool ok){
    const A activation;
    if(ok){
        Half4 dW = dLoss_dCi;
        dW.xy *= activation.d(W.xy);
        dW.zw *= activation.d(W.zw);
        dW.xy.x = __float2half(0.0f);
        return dW;
    }
    return Half4();
}

__device__ inline void write_features_grads(const Cuda_PerBatchInputData perBatchData,
                                            const int voxel_index,
                                            const int coarse_block_id,
                                            const uchar4 local_indices,
                                            const Half4& dLoss_dN,
                                            const get_func& getter,
                                            const bool ok){

    if(ok){
        // x (y, z) | y (z, x) | z (x,y)

        const int3 indices = make_int3(
                (perBatchData.numCoarseBlockDescriptors * 0 + coarse_block_id) * 256 + local_indices.x,
                (perBatchData.numCoarseBlockDescriptors * 1 + coarse_block_id) * 256 + local_indices.y,
                (perBatchData.numCoarseBlockDescriptors * 2 + coarse_block_id) * 256 + local_indices.z);

        const int voxel_block_id = voxel_index / 64;
        const int3 atlasCoords = unwind3D(voxel_block_id, perBatchData.blockDescriptorLevel[2].compressedOccupancyTextureSide);
        const int3 localCoords = make_int3(voxel_index % 4, (voxel_index / 4) % 4, (voxel_index / 16) % 4);
        const int3 leafAtlasCoords = atlasCoords * 4 + localCoords;

        #pragma unroll
        for(int band = 0; band < MLP_CUDA_MAX_SURFACE_FEATURE_BANDS; band++){
            if(band < perBatchData.MLP_SURFACE_FEATURE_BANDS){
                Half4 grad = getter.get_half4(band);
                const Half4 f0 = ((Half4*)perBatchData.features16f[band])[indices.x];
                const Half4 f1 = ((Half4*)perBatchData.features16f[band])[indices.y];
                const Half4 f2 = ((Half4*)perBatchData.features16f[band])[indices.z];

                global_atomicAdd(((Half4*)perBatchData.features_grads[band])[indices.x], grad * f1 * f2);
                global_atomicAdd(((Half4*)perBatchData.features_grads[band])[indices.y], grad * f0 * f2);
                global_atomicAdd(((Half4*)perBatchData.features_grads[band])[indices.z], grad * f0 * f1);
            }
        }

        Half4 g = read_half4_from_surface(perBatchData.normals_grads, leafAtlasCoords);
        g += dLoss_dN;
        write_half4_to_surface(perBatchData.normals_grads, g, leafAtlasCoords);
    }
}

__global__ void kernel_mlp_backward(const Cuda_PerBatchInputData perBatchData, const Cuda_PerCamInputData perCamData, const bool frustum_culling) {
    const uint BATCH_SIZE = blockDim.x;
    const uint ldm = 32 * 2 + BATCH_SIZE * 3 + 8;

    MLP_Cuda_Data* __restrict__ mlp = ((MLP_Cuda_Data*)perBatchData.mlp);

    extern __shared__ __half dynamic_alloc[]; // NEURONS * (A+B+X+Y+Z+PADDING)

    __half* const __restrict__ A16f = (__half*)dynamic_alloc;  //NEURONS * NEURONS
    __half* const __restrict__ B16f = A16f + NEURONS;   //NEURONS * NEURONS
    __half* const __restrict__ X = B16f + NEURONS;      //NEURONS * BATCH_SIZE
    __half* const __restrict__ Y = X + BATCH_SIZE;      //NEURONS * BATCH_SIZE
    __half* const __restrict__ Z = Y + BATCH_SIZE;      //NEURONS * BATCH_SIZE

    __shared__ __half C16f[MLP_Output_size * NEURONS];
    __shared__ float dC32f[MLP_Output_size * NEURONS];

    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> dA16f[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> dB16f[4];

    wmma::fill_fragment(dA16f[0], 0.0f);
    wmma::fill_fragment(dA16f[1], 0.0f);
    wmma::fill_fragment(dA16f[2], 0.0f);
    wmma::fill_fragment(dA16f[3], 0.0f);

    wmma::fill_fragment(dB16f[0], 0.0f);
    wmma::fill_fragment(dB16f[1], 0.0f);
    wmma::fill_fragment(dB16f[2], 0.0f);
    wmma::fill_fragment(dB16f[3], 0.0f);

    fill_mat(A16f, (__half*)mlp->A16f, NEURONS, MLP_Input_size, 32, ldm);
    fill_mat(B16f, (__half*)mlp->B16f, NEURONS, NEURONS, 32, ldm);
    fill_mat(C16f, (__half*)mlp->C16f, MLP_Output_size, NEURONS, 32, NEURONS);

    zero_mat(dC32f, MLP_Output_size, NEURONS, NEURONS);

    __syncthreads();

    if(perBatchData.perCameraLatentCode && threadIdx.x < 32){
        // Replace the bias vector by the camera latent code
        A16f[mat_offset(31, threadIdx.x, ldm)] = perBatchData.cameraLatentCodes[perCamData.camIndex].code[threadIdx.x];
        B16f[mat_offset(31, threadIdx.x, ldm)] = perBatchData.cameraLatentCodes[perCamData.camIndex].code[threadIdx.x + 32];
    }

    __syncthreads();

    const int num_voxels = perBatchData.numBlockDescriptors * 64;
    const int num_batches = (num_voxels + BATCH_SIZE - 1) / BATCH_SIZE;
    for (int batch_index = int(blockIdx.x); batch_index < num_batches; batch_index += int(gridDim.x)) {
        bool ok = false;
        const int voxel_index = batch_index * int(blockDim.x) + int(threadIdx.x);

        BlockDescriptorCuda descriptor;
        int coarse_block_id;

        ok = read_descriptor(perBatchData, voxel_index, descriptor, coarse_block_id, frustum_culling);
        if(!ok){
            continue;
        }

        if(!checkMask(perBatchData, voxel_index, ok)){
            continue;
        }

        int3 leafAtlasCoords = make_int3(0);
        float3 voxelCenter = make_float3(0.0f);
        float3 coarseFrac = make_float3(0.0f);
        uchar4 local_indices;
        Half4 normal = Half4();
        Half4 dLoss_dCi = Half4();
        float tsdf = 0.0f;

        if(!read_indices(perBatchData, voxel_index, descriptor,
                           leafAtlasCoords, voxelCenter, coarseFrac, local_indices,
                         normal, dLoss_dCi, tsdf, ok, false)){
            continue;
        }


        set_func setter {X, threadIdx.x, ldm};

        const Half4 V = Half4(normalize(voxelCenter - perCamData.camCenter), 0.0f);
        load_features(perBatchData, coarse_block_id, local_indices, setter, false);
        fill_batch_directional_features(perBatchData, perCamData, coarse_block_id, setter, normal, V, coarseFrac, false, true);

        __syncwarp();
        layer_forward<ACTIVATION_A>(A16f, X, Y, ldm);
        layer_forward<ACTIVATION_B>(B16f, Y, Z, ldm);
        __syncwarp();
        const Half4 W = last_layer_forward<ACTIVATION_C, 32>((__half2 *) C16f, Z, ldm);
        const Half4 dW = compute_dW<ACTIVATION_C>( W, dLoss_dCi, ok);
        last_layer_backward<ACTIVATION_B, 32>(dW, Z, (__half2 *) C16f, dC32f, ldm);
        __syncwarp();
        layer_backward<ACTIVATION_A>(Z, Y, B16f, dB16f, false, ldm);
        layer_backward<Identity>(Y, X, A16f, dA16f, true, ldm);
        __syncwarp();

        get_func getter{X, threadIdx.x, ldm};

        const Half4 dLoss_dN = compute_d_directional_features(perBatchData, perCamData, coarse_block_id,
                                                       normal, V, coarseFrac, getter, Y, ldm);
        write_features_grads(perBatchData, voxel_index, coarse_block_id, local_indices,
                                              dLoss_dN, getter, ok);
    }

    __syncthreads();

    float* const __restrict__ dA32f = (float*)dynamic_alloc;
    float* const __restrict__ dB32f = (float*)dynamic_alloc + 1024;

    for(int i = int(threadIdx.x); i < 1024; i += BATCH_SIZE){
        dA32f[i] = dB32f[i] = 0.0f;
    }

    __syncthreads();

    // reduce the registers grads to shared mem
    wmma_atomic_add<wmma::mem_row_major>(dA32f + 0, dA16f[0], 32);
    wmma_atomic_add<wmma::mem_row_major>(dA32f + 16, dA16f[1], 32);
    wmma_atomic_add<wmma::mem_row_major>(dA32f + 512, dA16f[2], 32);
    wmma_atomic_add<wmma::mem_row_major>(dA32f + 512 + 16, dA16f[3], 32);

    wmma_atomic_add<wmma::mem_row_major>(dB32f + 0, dB16f[0], 32);
    wmma_atomic_add<wmma::mem_row_major>(dB32f + 16, dB16f[1], 32);
    wmma_atomic_add<wmma::mem_row_major>(dB32f + 512, dB16f[2], 32);
    wmma_atomic_add<wmma::mem_row_major>(dB32f + 512 + 16, dB16f[3], 32);

    __syncthreads();

    const auto check = [](float f){
        if(isinf(f) || isnan(f)){
            printf("inf detected in mlp backward pass.\n");
            return 0.0f;
        }
        return f;
    };

    for(int i = int(threadIdx.x); i < 1024; i += BATCH_SIZE){
        dA32f[i] = check(dA32f[i]);
        dB32f[i] = check(dB32f[i]);
    }

    __syncthreads();

    if(perBatchData.perCameraLatentCode){
        if(threadIdx.x < 32){
            atomicAdd(&perBatchData.cameraLatentCodes[perCamData.camIndex].code_grads[threadIdx.x],
                      dA32f[mat_offset(31, threadIdx.x, 32)]);
            dA32f[mat_offset(31, threadIdx.x, 32)] = 0.0f;

            atomicAdd(&perBatchData.cameraLatentCodes[perCamData.camIndex].code_grads[threadIdx.x + 32],
                      dB32f[mat_offset(31, threadIdx.x, 32)]);
            dB32f[mat_offset(31, threadIdx.x, 32)] = 0.0f;
        }
        __syncthreads();
    }

    for(int i = int(threadIdx.x); i < 1024; i += BATCH_SIZE){
        atomicAdd((float*)mlp->dLoss_dA + i, dA32f[i]);
        atomicAdd((float*)mlp->dLoss_dB + i, dB32f[i]);
    }

    for(uint i = threadIdx.x; i < MLP_Output_size * NEURONS; i += blockDim.x){
        atomicAdd((float*)mlp->dLoss_dC + i, dC32f[i]);
    }

}

__device__ inline void update_mlp_coeff(const Cuda_PerBatchInputData& perBatchData, float& value, float& grad, float& adam1, float& adam2){
    grad *= perBatchData.InvCamsInBatch;

    float new_adam1 = custom_math::lerp(grad, adam1, perBatchData.MLPbeta.x);
    float new_adam2 = sqrt(custom_math::lerp(grad*grad, adam2*adam2, perBatchData.MLPbeta.y));

    float lr = perBatchData.MLPLearningRate;
    if(perBatchData.iteration < 50){
        lr *= custom_math::lerp(0.1f, 1.0f, float(perBatchData.iteration) / 50);
    }

    float dv = lr * perBatchData.MLPBiasCorrections.x * new_adam1
                    / sqrtf(perBatchData.MLPBiasCorrections.y * new_adam2 * new_adam2 + 1.0E-7f);

    const float clip = 0.025f;
    float new_value = value - clamp(dv, -clip, +clip);

    float max_val = 10.0f;
    new_value = clamp(new_value, -max_val, +max_val);

    value = new_value;
    adam1 = new_adam1;
    adam2 = new_adam2;
}

__host__ __device__ int divUp(int a, int d){
    return (a + d - 1) / d;
}

__global__ void kernel_mlp_update(const Cuda_PerBatchInputData perBatchData, const bool ignore_fresnel_term){
    int id = int(threadIdx.x + blockIdx.x * blockDim.x);
    MLP_Cuda_Data* __restrict__ mlp = ((MLP_Cuda_Data*)perBatchData.mlp);

    const int S = 64;
    const int threads_A = divUp(WEIGHTS_LAYER_A, S) * S;
    const int threads_B = divUp(WEIGHTS_LAYER_B, S) * S;
    const int threads_C = divUp(WEIGHTS_LAYER_C, S) * S;

    int ABC = 0;
    if(id < threads_A){
        ABC = 0;
    }else if(id < threads_A + threads_B){
        ABC = 1;
        id -= threads_A;
    } else if(id < threads_A + threads_B + threads_C){
        ABC = 2;
        id -= threads_A + threads_B;
    }

    if(ABC == 0 && id < WEIGHTS_LAYER_A){
        const int N = MLP_Input_size;
        const int row = id / N;
        const int col = id % N;

        float value = mlp->A[row][col];
        float grad = mlp->dLoss_dA[row][col];
        float adam1 = mlp->adam_A[row][col].x;
        float adam2 = mlp->adam_A[row][col].y;

        if(isinf(grad)){
            printf("Error layer A, grad is inf %d %d\n", row, col);
            grad = 0.0f;
        }

        float rowDotrow = warpReduce(value * value, WARP_MASK);
        float rowDotGrad = warpReduce(value * grad, WARP_MASK);
        grad -= value * rowDotGrad / (rowDotrow+0.001f);


        update_mlp_coeff(perBatchData, value, grad, adam1, adam2);

        value = value * rsqrt(warpReduce(value * value, WARP_MASK));

        if(ignore_fresnel_term && col >= 26 && col < 31){
            value = adam1 = adam2 = 0.0f;
        }

        mlp->A[row][col] = value;
        mlp->A16f[row][col] = __float2half(value);
        mlp->adam_A[row][col] = make_float2(adam1, adam2);

    }else if(ABC == 1 && id < WEIGHTS_LAYER_B){
        const int N = NEURONS;
        const int row = id / N;
        const int col = id % N;

        float value = mlp->B[row][col];
        float grad = mlp->dLoss_dB[row][col];
        float adam1 = mlp->adam_B[row][col].x;
        float adam2 = mlp->adam_B[row][col].y;

        if(isinf(grad)){
            printf("Error layer B, grad is inf %d %d\n", row, col);
            grad = 0.0f;
        }

        float rowDotrow = warpReduce(value * value, WARP_MASK);
        float rowDotGrad = warpReduce(value * grad, WARP_MASK);
        grad -= value * rowDotGrad / (rowDotrow+0.001f);

        update_mlp_coeff(perBatchData, value, grad, adam1, adam2);

        value = value * rsqrt(warpReduce(value * value, WARP_MASK));

        mlp->B[row][col] = value;
        mlp->B16f[row][col] = __float2half(value);
        mlp->adam_B[row][col] = make_float2(adam1, adam2);

    }else if(ABC == 2 && id < WEIGHTS_LAYER_C){
        const int N = NEURONS;
        const int row = id / N;
        const int col = id % N;

        float value = mlp->C[row][col];
        float grad = mlp->dLoss_dC[row][col];
        float adam1 = mlp->adam_C[row][col].x;
        float adam2 = mlp->adam_C[row][col].y;

        if(isinf(grad)){
            printf("Error layer C, grad is inf %d %d\n", row, col);
            grad = 0.0f;
        }

        float rowDotrow = warpReduce(value * value, WARP_MASK);
        float rowDotGrad = warpReduce(value * grad, WARP_MASK);
        grad -= value * rowDotGrad / (rowDotrow+0.001f);

        update_mlp_coeff(perBatchData, value, grad, adam1, adam2);

        value = value * rsqrt(warpReduce(value * value, WARP_MASK));

        mlp->C[row][col] = value;
        mlp->C16f[row][col] = __float2half(value);
        mlp->adam_C[row][col] = make_float2(adam1, adam2);

    }

}

__global__ void kernel_mlp_clear_grads(const Cuda_PerBatchInputData perBatchData, const bool resetAdam){
    int id = int(threadIdx.x + blockIdx.x * blockDim.x);
    MLP_Cuda_Data* __restrict__ mlp = ((MLP_Cuda_Data*)perBatchData.mlp);

    const int S = 64;
    const int threads_A = divUp(WEIGHTS_LAYER_A, S) * S;
    const int threads_B = divUp(WEIGHTS_LAYER_B, S) * S;
    const int threads_C = divUp(WEIGHTS_LAYER_C, S) * S;

    int ABC = 0;
    if(id < threads_A){
        ABC = 0;
    }else if(id < threads_A + threads_B){
        ABC = 1;
        id -= threads_A;
    } else if(id < threads_A + threads_B + threads_C){
        ABC = 2;
        id -= threads_A + threads_B;
    }

    if(ABC == 0 && id < WEIGHTS_LAYER_A){
        const int N = MLP_Input_size;
        const int row = id / N;
        const int col = id % N;
        mlp->dLoss_dA[row][col] = 0.0f;
        if(resetAdam) mlp->adam_A[row][col] = float2{};
    }else if(ABC == 1 && id < WEIGHTS_LAYER_B){
        const int N = NEURONS;
        const int row = id / N;
        const int col = id % N;

        mlp->dLoss_dB[row][col] = 0.0f;
        if(resetAdam) mlp->adam_B[row][col] = float2{};
    }else if(ABC == 2 && id < WEIGHTS_LAYER_C){
        const int N = NEURONS;
        const int row = id / N;
        const int col = id % N;
        mlp->dLoss_dC[row][col] = 0.0f;
        if(resetAdam) mlp->adam_C[row][col] = float2{};
    }

}

__global__ void __launch_bounds__(1024) kernel_frustum_culling(const Cuda_PerBatchInputData perBatchData, const Cuda_PerCamInputData perCamData){

    const int num_tiles = perBatchData.numBlockDescriptors;
    const int tile_index = threadIdx.x + blockIdx.x * blockDim.x;

    bool visible = false;
    if(tile_index < num_tiles){
        BlockDescriptorCuda descriptor = perBatchData.blockDescriptorLevel[2].blocks[tile_index];
        if(descriptor.allocated == ALLOCATED){

            int count = 0;

//            float3 gridCoords = make_float3(descriptor.globalCoords * 4 + 2);
//            float3 worldCoords = toWorldCoord(gridCoords, perBatchData.voxel_size, perBatchData.minCorner);
//
//            float depth;
//            float2 pixelCoords = project(worldCoords, depth);
//            const int margin = 10;
//            count += bool(depth > 0 && pixelCoords.x > -margin &&
//                          pixelCoords.y > -margin &&
//                          pixelCoords.x < perCamData.imageSizeAtLOD.x + margin &&
//                          pixelCoords.y < perCamData.imageSizeAtLOD.y + margin);

            for(int i=0; i<8; i++){
                float3 gridCoords = make_float3((descriptor.globalCoords + unwind3D(i, 2)) * 4);
                float3 worldCoords = toWorldCoord(gridCoords, perBatchData.voxel_size, perBatchData.minCorner);

                float depth;
                float2 pixelCoords = project(perBatchData, perCamData, worldCoords, depth);
                const int margin = 10;
                count += bool(depth > 0 && pixelCoords.x > -margin &&
                          pixelCoords.y > -margin &&
                          pixelCoords.x < perCamData.imageSizeAtLOD.x + margin &&
                          pixelCoords.y < perCamData.imageSizeAtLOD.y + margin);
            }

            visible = count > 0;

        }
    }


    if(tile_index / 32 < divUp(num_tiles, 32)){
        perBatchData.frustumTileVisibility[tile_index / 32] = __ballot_sync(uint(-1), visible);
    }

}

__global__ void kernel_backface_culling(const Cuda_PerBatchInputData perBatchData, const Cuda_PerCamInputData perCamData) {

    const int num_tiles = perBatchData.numBlockDescriptors;
    const int voxel_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int tile_index = voxel_index / 64;

    if(tile_index >= num_tiles || (perBatchData.frustumTileVisibility[tile_index / 32] & (1<<(tile_index%32))) == 0) {
        return;
    }

    const BlockDescriptorCuda descriptor = perBatchData.blockDescriptorLevel[2].blocks[tile_index];
    if (descriptor.allocated != ALLOCATED) {
        return;
    }

    const int3 localCoords = unwind3D(threadIdx.x % 64 , 4);
    const int n = threadIdx.x % 64;
    const uint64_t mask = perBatchData.blockDescriptorLevel[2].compressedOccupancy[tile_index];
    bool ok = (mask & (1ULL << n)) != 0;

    const int3 voxel_global_coords = descriptor.globalCoords * 4 + localCoords;

    const int3 leafAtlasCoords = unwind3D(tile_index, perBatchData.blockDescriptorLevel[2].compressedOccupancyTextureSide) * 4 + localCoords;
    const float3 voxelCenter = toWorldCoord(make_float3(voxel_global_coords) + 0.5f, perBatchData.voxel_size, perBatchData.minCorner);

    const Half4 normal = read_half4_from_surface(perBatchData.normals_surf, leafAtlasCoords);
    const Half4 V = Half4(normalize(voxelCenter - perCamData.camCenter), 0);
    float NdotV = float(dot_h(normal, V));
    ok = ok && NdotV < 0.1f;

//    float tsdf = read_half_from_surface(perBatchData.convolved_tsdf, leafAtlasCoords);
//    write_half4_to_surface(perBatchData.voxels_colors_surf, Half4(tsdf, float(ok), float(!ok), 0), leafAtlasCoords);

    ok = __any_sync(WARP_MASK, ok);

    __shared__ bool warpOK[5][2];

    if(n % 32 == 0){
        warpOK[threadIdx.x / 64][n / 32] = ok;
    }

    __syncthreads();

    ok = warpOK[threadIdx.x / 64][0] || warpOK[threadIdx.x / 64][1];

    if(n == 0 && !ok){
        // clear the bit
        atomicAnd(&perBatchData.frustumTileVisibility[tile_index / 32], ~(1<<(tile_index%32)));
    }

}

void MLP_Cuda::call_forward_pass(const int SMs, bool training, bool normal_shading, bool frustum_culling, int mode, int selected_feature_band, bool fresnel_term, bool disable_surface_features){

//    checkCudaErrors(cudaDeviceSynchronize());

    const dim3 blocks = dim3(SMs, 1, 1);
    auto& t = timers[training ? CUDA_SHADING_OPS_FORWARD : CUDA_SHADING_OPS_FULLSCREEN_RENDER].push_back();
    t.start();

    if(frustum_culling){
        const int tiles = cudaUniforms.perBatchData.numBlockDescriptors;
        kernel_frustum_culling<<<dim3(divUp(tiles,64), 1, 1),
        dim3(64,1,1)>>>(cudaUniforms.perBatchData, cudaUniforms.perCamData);
//        kernel_backface_culling<<<dim3(divUp(tiles, 256/64), 1, 1),
//        dim3(256, 1, 1)>>>(cudaUniforms.perBatchData, cudaUniforms.perCamData);
    }

    if(mode > 0){
        if(mode == 1){
            selected_feature_band = clamp(selected_feature_band, 0, cudaUniforms.perBatchData.MLP_ANGULAR_FEATURE_BANDS-1);
            kernel_mlp_show_sh_features<<<dim3(cudaUniforms.perBatchData.numBlockDescriptors, 1, 1), dim3(64,1,1)>>>(
                cudaUniforms.perBatchData, cudaUniforms.perCamData, normal_shading, frustum_culling, selected_feature_band);

        }else if(mode == 2){
            selected_feature_band = clamp(selected_feature_band, 0, cudaUniforms.perBatchData.MLP_SURFACE_FEATURE_BANDS-1);
            kernel_mlp_show_surface_features<<<dim3(cudaUniforms.perBatchData.numBlockDescriptors, 1, 1), dim3(64,1,1)>>>(
                    cudaUniforms.perBatchData, cudaUniforms.perCamData, frustum_culling, selected_feature_band);
        }

    }else{
        const dim3 threads = dim3(kernel_launch_params_forward.x, 1, 1);
        if(threads.x != 1024){
            std::cout <<"kernel_mlp_forward compiled with less than 1024 threads: " <<threads.x <<std::endl;
            exit(-1);
        }
        kernel_mlp_forward<<<blocks, threads, kernel_launch_params_forward.y>>>(cudaUniforms.perBatchData, cudaUniforms.perCamData, normal_shading, frustum_culling, fresnel_term, disable_surface_features);
    }
    t.stop();

//    checkCudaErrors(cudaDeviceSynchronize());

    if(training){
        auto& t2 = timers[CUDA_SHADING_OPS_BLUR_VOXEL_COLORS].push_back();
        t2.start();
        if(cudaUniforms.perBatchData.ColorSmoothingReg > 0){
            call_kernel_blur_grid(SMs, BlurMode_Voxels_Colors, cudaUniforms);
        }
        call_kernel_clear_voxels_colors_grads(SMs, cudaUniforms);
        t2.stop();
    }

}

void MLP_Cuda::call_backward_pass(const int SMs, bool frustum_culling){

    const dim3 blocks = dim3(SMs, 1, 1);

    auto& t = timers[CUDA_SHADING_OPS_BACKWARD].push_back();
    t.start();
    const dim3 threads = dim3(kernel_launch_params_backward.x, 1, 1);
    kernel_mlp_backward<<<blocks, threads, kernel_launch_params_backward.y>>>(cudaUniforms.perBatchData, cudaUniforms.perCamData, frustum_culling);
    t.stop();
//    checkCudaErrors(cudaDeviceSynchronize());

}

void MLP_Cuda::call_update(const std::vector<int>& cam_indices, const bool firstLOD, const bool ignore_fresnel_term, const std::vector<Color_Correction::BackgroundShadowMapStruct>& bg_structs) {

    const int S = 64;
    const int threads_A = divUp(WEIGHTS_LAYER_A, S) * S;
    const int threads_B = divUp(WEIGHTS_LAYER_B, S) * S;
    const int threads_C = divUp(WEIGHTS_LAYER_C, S) * S;

    const dim3 blocks = dim3((threads_A + threads_B + threads_C) / S, 1, 1);
    const dim3 threads = dim3(S, 1, 1);

    auto& t = timers[CUDA_SHADING_OPS_UPDATE].push_back();
    t.start();
    kernel_mlp_update<<<blocks, threads>>>(cudaUniforms.perBatchData, ignore_fresnel_term);

    colorCorrection.call_update(cam_indices, firstLOD, bg_structs);
    t.stop();
}

void MLP_Cuda::call_upscale_bg_shadowmap(Color_Correction::BackgroundShadowMapStruct bg_struct0, Color_Correction::BackgroundShadowMapStruct bg_struct1){
    colorCorrection.call_upscale_bg_shadowmap(bg_struct0, bg_struct1);
}

void MLP_Cuda::call_clear_grads(const bool resetAdam, const std::vector<int>& cam_indices, const std::vector<Color_Correction::BackgroundShadowMapStruct>& bg_structs) {

    const int S = 64;
    const int threads_A = divUp(WEIGHTS_LAYER_A, S) * S;
    const int threads_B = divUp(WEIGHTS_LAYER_B, S) * S;
    const int threads_C = divUp(WEIGHTS_LAYER_C, S) * S;

    const dim3 blocks = dim3((threads_A + threads_B + threads_C) / S, 1, 1);
    const dim3 threads = dim3(S, 1, 1);

    auto& t = timers[CUDA_SHADING_OPS_CLEAR].push_back();
    t.start();
    kernel_mlp_clear_grads<<<blocks, threads>>>(cudaUniforms.perBatchData, resetAdam);
    colorCorrection.call_clear_grads(resetAdam, cam_indices, bg_structs);
    t.stop();

}

void MLP_Cuda::call_extract_vertex_colors(const int SMs, void* vertices, int num_vertices, const float* transform){
    const dim3 blocks = dim3(SMs, 1, 1);

    mat4x4 transform_mat = {};
    memcpy(&transform_mat, transform, sizeof(mat4x4));

    const bool normal_shading = true;

    auto& t = timers[CUDA_EXTRACT_VERTEX_COLORS].push_back();
    t.start();
    const dim3 threads = dim3(kernel_launch_params_forward.x, 1, 1);
    kernel_mlp_forward<<<blocks, threads, kernel_launch_params_forward.y>>>(cudaUniforms.perBatchData, cudaUniforms.perCamData, normal_shading, false, true, false);
    kernel_vertex_colors<<<dim3((num_vertices + 63) / 64,1,1), dim3(64,1,1)>>>(cudaUniforms.perBatchData, (Vertex*)vertices, num_vertices, transform_mat);
    t.stop();

}

void MLP_Cuda::call_color_mapping(const int SMs, const bool training){
    auto& t = timers[training ? CUDA_SHADING_OPS_COLOR_CORRECT : CUDA_SHADING_OPS_FULLSCREEN_COLOR_CORRECT].push_back();
    t.start();
    colorCorrection.call_forward_backward(SMs, training);
    t.stop();
}

void MLP_Cuda::call_accumulate_tsdf_grads(const int SMs){
    const dim3 grid = dim3(SMs, 1, 1);
    const dim3 block = dim3(4, 4, 4*16);

    auto& t = timers[CUDA_SHADING_OPS_ACCUMULATE_TSDF_GRADS].push_back();
    t.start();
    kernel_accumulate_tsdf_grads<<<grid, block>>>(cudaUniforms.perBatchData);
    t.stop();
}

MLP_Cuda::MLP_Cuda(CudaUniforms& cudaUniforms) : cudaUniforms(cudaUniforms), colorCorrection(cudaUniforms) {
    timers = std::vector<CudaTimerList>(CUDA_SHADING_OPS_NUM_OPS);

    int device;
    cudaGetDevice(&device);
    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, device);
    const uint max_smem = props.sharedMemPerBlockOptin;

    const auto setAttributes
        = [&](auto kernel, const uint smem_base_alloc, const uint smem_per_thread){
        cudaFuncAttributes attr;
        cudaFuncGetAttributes(&attr, kernel);
        int static_smem = attr.sharedSizeBytes;

        const uint available_smem = max_smem - (static_smem + smem_base_alloc);
        const uint max_threads = std::min((available_smem / smem_per_thread)/32*32, (uint)attr.maxThreadsPerBlock);

        const uint dynamic_smem_alloc = smem_base_alloc + max_threads * smem_per_thread;

        checkCudaErrors(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_alloc));

        return make_uint2(max_threads, dynamic_smem_alloc);
    };

    // NEURONS * (A+B+BATCH_SIZE+PADDING)
    kernel_launch_params_forward = setAttributes(kernel_mlp_forward, 32*(32*2+8)*sizeof(__half), 32*sizeof(__half));

    // NEURONS * (A+B+X+Y+Z+PADDING)
    kernel_launch_params_backward = setAttributes(kernel_mlp_backward, 32*(32*2+8)*sizeof(__half), 3*32*sizeof(__half));

    set_kernel_blur_smem();

    std::cout <<"kernel forward 32n:  max threads: " <<kernel_launch_params_forward.x <<" smem: " << kernel_launch_params_forward.y <<std::endl;
    std::cout <<"kernel backward 32n: max threads: " <<kernel_launch_params_backward.x <<" smem: " << kernel_launch_params_backward.y <<std::endl;

}

MLP_Cuda::~MLP_Cuda() {

}
