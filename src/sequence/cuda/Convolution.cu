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

#include "Convolution.cuh"

#include <cuda_runtime_api.h>
#include <device_launch_parameters.h>
#include <sm_30_intrinsics.h>
#include "Common.cuh"

#include <iostream>

struct SharedDataBase{
    int nodeAtlasCoords[3*3*3]; // one int per tile of the 8*8*8 volume
    uint32_t compressed_occupancy[16]; // one bit per voxel of the 8*8*8 volume
    uint8_t occupancy[8 * 8 * 4];
};

struct SharedData5{
    SharedDataBase b;
    __half2 volume_data_low[8*8*4];
    __half2 volume_data_high[8*8*4];
};

__device__ inline bool readNodeAtlasCoords(const Cuda_PerBatchInputData& perBatchData, int block_id, SharedDataBase& shared_data){

    const BlockDescriptorCuda blockDescriptor = perBatchData.blockDescriptorLevel[2].blocks[block_id];

    if(blockDescriptor.allocated != ALLOCATED){
        return false;
    }

    uint64_t nodeMasks = 0UL;

    const int lane_id = threadIdx.x % 32;
    if(lane_id < 27){
        const int3 node_p = blockDescriptor.globalCoords + unwind3D(lane_id, 3) - 1;

        int k = -1;
        if(isWithinVolumeBounds(node_p*4, perBatchData.voxels_per_side)){
            const int3 coarseAncestry = node_p >> 2;
            const int3 fineAncestry = node_p & 3;
            k = read_int_from_surface(perBatchData.blockDescriptorLevel[0].occupancy_surf, coarseAncestry);
            if(k >= 0){
                k = read_int_from_surface(perBatchData.blockDescriptorLevel[1].occupancy_surf, (unpackivec3(k) << 2) | fineAncestry);
                if(k >= 0){
                    const int neighbor_block_id = wind3D(unpackivec3(k), perBatchData.blockDescriptorLevel[2].compressedOccupancyTextureSide);
                    nodeMasks = perBatchData.blockDescriptorLevel[2].compressedOccupancy[neighbor_block_id];
                }
            }
        }
        shared_data.nodeAtlasCoords[lane_id] = k;
    }

    __syncwarp();

    for(int k=0; k<2; k++){
        for(int j=0; j<2; j++){
            for(int i=0; i<2; i++){

                for(int z=0; z<2; z++){
                    const int3 local_coords = make_int3(lane_id % 4, (lane_id / 4) % 4, lane_id / 16 + z * 2);
                    const int3 gridCoord = make_int3(i, j, k) * 4 + local_coords - 2; // [-2 ; 5]

                    const uint64_t mask = __shfl_sync(uint(-1), nodeMasks, wind3D((gridCoord + 4) / 4, 3));
                    const bool ok = checkCompressedOccupancy(mask, (gridCoord + 4) & 3);

                    const uint vote = __ballot_sync(uint(-1), int(ok));
                    if(lane_id == 0){
                        const int m = wind3D(make_int3(i,j,k), 2)*2+int(z);
                        shared_data.compressed_occupancy[m] = vote;
                    }
                }


            }
        }
    }

    return true;
}

__device__ inline bool isVoxelValid(
        const int3 local_coord, // in [0, 8[
        const SharedDataBase& shared_data
){
    const int k = wind3D(local_coord >> 2, 2); // in [0, 8[
    const int l = wind3D(local_coord &  3, 4); // in [0, 64[
    return (shared_data.compressed_occupancy[k*2+l/32] & (1u << (l%32))) != 0;
}

__device__ inline Half4 readVoxelFromGlobalMem(
    cudaSurfaceObject_t surf,
    const int3 local_coord,	// in [0, 8[
    bool& ok,
    const SharedDataBase& shared_data
){
    ok = isVoxelValid(local_coord, shared_data);

    if(ok){ // no need to test nodeAtlasCoord >= 0 since we already test that when writing shared_occupancy
        const int nodeAtlasCoord = shared_data.nodeAtlasCoords[wind3D((local_coord+2) / 4, 3)];
        const int3 leafAtlasCoords = (unpackivec3(nodeAtlasCoord) * 4) + ((local_coord + 2) % 4);
        return read_half4_from_surface(surf, leafAtlasCoords);
    }
    return Half4{};
}

__device__ inline Half4 kernelMultMasked5(const Half4 a[8], const bool b[8], const int n, const __half w[3], bool& ok){
    ok = b[n + 0] || b[n + 1] || b[n + 2] || b[n + 3] || b[n + 4];

    const __half zero = __float2half(0.0f);
    const __half epsilon = __float2half(1.0E-4f);
    const __half total_weight =
            (b[n + 0] ? w[2] : zero) +
            (b[n + 1] ? w[1] : zero) +
            (b[n + 2] ? w[0] : zero) +
            (b[n + 3] ? w[1] : zero) +
            (b[n + 4] ? w[2] : zero);
    Half4 mult =
            a[n + 0] * (b[n + 0] ? w[2] : zero) +
            a[n + 1] * (b[n + 1] ? w[1] : zero) +
            a[n + 2] * (b[n + 2] ? w[0] : zero) +
            a[n + 3] * (b[n + 3] ? w[1] : zero) +
            a[n + 4] * (b[n + 4] ? w[2] : zero);

    return total_weight < epsilon ? Half4{} : (mult * (__float2half(1.0f) / total_weight));
}

__device__ inline Half4 getBandFromSharedMem(const int k, bool& ok, const SharedData5& shared_data){
    ok = shared_data.b.occupancy[k] != 0u;
    return Half4(shared_data.volume_data_low[k], shared_data.volume_data_high[k]);
}
__device__ inline void storeBandToSharedMem(const int q, const Half4& v, const bool ok, SharedData5& shared_data){
    shared_data.b.occupancy[q] = uint8_t(ok);
    shared_data.volume_data_low[q] = v.xy;
    shared_data.volume_data_high[q] = v.zw;
}

/**
 * Applies a 5x5x5 gaussian kernel on the voxels.
 * Voxels outside the grid will not participate in any way.
 */
template<BlurMode mode>
__device__ void apply_gaussian_kernel_colors5x5x5(
        SharedData5& shared_data, const Cuda_PerBatchInputData& perBatchData) {

    const __half w[3] = {
            __float2half(perBatchData.gaussian_weights[0]),
            __float2half(perBatchData.gaussian_weights[1]),
            __float2half(perBatchData.gaussian_weights[2])
        };
    cudaSurfaceObject_t src, dst;

    if(mode == BlurMode_Voxels_Colors){
        src = perBatchData.voxels_colors_surf;
        dst = perBatchData.convolved_voxels_colors;
    }

    Half4 a[8];
    bool b[8];

    const int lane_id = threadIdx.x % 32;

    for(int m=0; m < 2; m++) { // Reduce along Z
        const int i = int(lane_id % 8); // in [0, 8[
        const int j = int(lane_id / 8) + 4 * m; // in [0, 8[

        const int q = wind3D(make_int3(i, j, 0), 8);

        for(int n=0; n < 8; n++)
            a[n] = readVoxelFromGlobalMem(src, make_int3(i, j, n), b[n], shared_data.b);

        for(int n=0; n < 4; n++){
            bool ok;
            Half4 v = kernelMultMasked5(a, b, n, w, ok);
            storeBandToSharedMem(q + 64 * n, v, ok, shared_data);
        }

    }

    __syncwarp();

    { // Reduce along Y
        const int i = int(lane_id % 8); // in [0, 8[
        const int j = int(lane_id / 8); // in [0, 4[

        const int q = wind3D(make_int3(i, 0, j), 8);

        for(int n=0; n < 8; n++)
            a[n] = getBandFromSharedMem(q + 8 * n, b[n], shared_data);

        for(int n=0; n < 4; n++){
            bool ok;
            Half4 v = kernelMultMasked5(a, b, n, w, ok);
            storeBandToSharedMem(q + 8 * n, v, ok, shared_data);
        }

    }

    __syncwarp();

    if(lane_id < 16){ // Reduce along X
        const int i = int(lane_id % 4); // in [0, 4[
        const int j = int(lane_id / 4); // in [0, 4[

        const int q = wind3D(make_int3(0, i, j), 8);

        for(int n=0; n < 8; n++)
            a[n] = getBandFromSharedMem(q + n, b[n], shared_data);

        for(int n=0; n < 4; n++){
            bool ok;
            Half4 v = kernelMultMasked5(a, b, n, w, ok);
            storeBandToSharedMem(q + n, v, ok, shared_data);
        }

    }

    __syncwarp();

    const int nodeAtlasCoord = shared_data.b.nodeAtlasCoords[wind3D(make_int3(1), 3)];

    for(int z=0; z<4; z+=2) {
        const int3 local_coords = make_int3(lane_id % 4, (lane_id / 4) % 4, lane_id / 16 + z);
        bool ok;
        Half4 convolved_value = getBandFromSharedMem(wind3D(local_coords, 8), ok, shared_data);
        const int3 leafAtlasCoords = (unpackivec3(nodeAtlasCoord) * 4) + local_coords;
        write_half4_to_surface(dst, convolved_value, leafAtlasCoords);
    }
    __syncwarp();
}


template<BlurMode mode>
__global__ void __launch_bounds__(1024) kernel_blur_colors5x5x5(Cuda_PerBatchInputData perBatchData) {

    const int warp_id = threadIdx.x / 32;
    const int num_warps = blockDim.x / 32;

    extern __shared__ SharedData5 shared_data[];


    for (int block_id = int(blockIdx.x) * num_warps + warp_id; block_id < perBatchData.numBlockDescriptors; block_id += int(gridDim.x) * num_warps) {

        const bool isNodeAllocated = readNodeAtlasCoords(perBatchData, block_id, shared_data[warp_id].b);

        __syncwarp();

        if(!isNodeAllocated){
            continue;
        }

        apply_gaussian_kernel_colors5x5x5<mode>(shared_data[warp_id], perBatchData);
    }

}

__global__ void __launch_bounds__(1024) kernel_clear_voxels_colors_grads(Cuda_PerBatchInputData perBatchData) {

    const int sm_count = int(gridDim.x);
    const int sm_id = int(blockIdx.x);
    const int blocks_per_sm = 16;

    const int3 local_coords = make_int3(threadIdx.x, threadIdx.y, threadIdx.z % 4);
    for (int block_id = sm_id * blocks_per_sm + int(threadIdx.z / 4); block_id < perBatchData.numBlockDescriptors; block_id += sm_count * blocks_per_sm) {
        const BlockDescriptorCuda descriptor = perBatchData.blockDescriptorLevel[2].blocks[block_id];
        if(descriptor.allocated != ALLOCATED){
            continue;
        }
        const int voxel_index = block_id * 64 + wind3D(local_coords, 4);
        ((Half4*)perBatchData.voxels_colors_grads_linear)[voxel_index] = Half4();
    }
}

void call_kernel_clear_voxels_colors_grads(const int SMs, const CudaUniforms& cudaUniforms) {
    const dim3 blocks = dim3(SMs, 1, 1);
    const dim3 threads = dim3(4, 4, 4 * 16);
    kernel_clear_voxels_colors_grads<<<blocks, threads>>>(cudaUniforms.perBatchData);
}

void call_kernel_blur_grid(const int SMs, const BlurMode mode, const CudaUniforms& cudaUniforms){
    const dim3 blocks = dim3(SMs, 1, 1);
    const dim3 threads = dim3(1024, 1, 1);
    const int dynamic_alloc = sizeof(SharedData5) * 32;

    if(mode == BlurMode_Voxels_Colors){
        kernel_blur_colors5x5x5<BlurMode_Voxels_Colors><<<blocks, threads, dynamic_alloc>>>(cudaUniforms.perBatchData);
    }

}

void  set_kernel_blur_smem(){
    const int dynamic_alloc5x5x5 = sizeof(SharedData5) * 32;
    checkCudaErrors(cudaFuncSetAttribute(kernel_blur_colors5x5x5<BlurMode_Voxels_Colors>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_alloc5x5x5));


}
