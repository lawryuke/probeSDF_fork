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

#ifndef MYPROJECT_CUDAINPUTDATA_H
#define MYPROJECT_CUDAINPUTDATA_H

#include <cuda_runtime_api.h>
#include <cstdint>
#include <list>
#include <vector>
#include "helper_cuda.h"

enum BlurMode{
    BlurMode_Voxels_Colors,
    BlurMode_Tsdf,
    BlurMode_Tsdf2,
    BlurMode_TsdfGrads,
};

enum SurfDataType{
    Surf_RGBA16F,
    Surf_RGBA32F
};

struct BlockDescriptorCuda{
    int3 globalCoords; // coordinates of the block in the global grid
    int allocated;      // 1 if allocated else -1
};

const int MLP_CUDA_MAX_SURFACE_FEATURE_BANDS = 3;
const int MLP_CUDA_MAX_ANGULAR_FEATURE_BANDS = 3;

const int CURVE_POINTS = 32; // DON'T CHANGE THIS

struct ColorCorrectionData {
    float3 curve[CURVE_POINTS];// from 0 to 1, monotonously increasing
    float3 convolved_curve[CURVE_POINTS];
    float3 curve_grads[CURVE_POINTS];
    float3 convolved_curve_grads[CURVE_POINTS];
    float3 curve_adam_g1[CURVE_POINTS];
    float3 curve_adam_g2[CURVE_POINTS];
};

struct CameraLatentCode{
    float code[64];
    float code_adam_g1[64];
    float code_adam_g2[64];
    float code_grads[64];
};

struct CudaBlockDescriptorLevel{
    uint64_t* __restrict__ compressedOccupancy;      // 1 bit per texel of the occupancy texture
    uint64_t* __restrict__ inoutFlags;               // 1 if outside, 0 else
    cudaSurfaceObject_t occupancy_surf;	    // invalid for the last one
    cudaTextureObject_t occupancy_tex;	    // invalid for the last one
    BlockDescriptorCuda* __restrict__ blocks;        // invalid for the first one
    int capacity;
    int compressedOccupancyTextureSide; // side length of the compressed occupancy texture
};

struct EnvmapBlock{
    int16_t x;
    int16_t y;
    int16_t z;
    int16_t face;
};

struct EnvmapAllocInfo{
    int x;
    int y;
    int z;
    int face;
    float3 padding;
    float tsdf;
};

struct CudaEnvmapUpscaleData{
    void* __restrict__ convolved_tsdfs;
    void* __restrict__ convolved_features;

    int packed_angular_features_half_dims;
    cudaTextureObject_t angular_features_lerp;

    int* __restrict__ coarse_occupancy[6];
    uint64_t* __restrict__ coarse_occupancy_masks[6];

    int* __restrict__ fine_occupancy;
    uint64_t* __restrict__ fine_occupancy_masks;
    uint64_t* __restrict__ voxel_masks;

    int num_voxel_tiles;
    int num_occupancy_tiles;

    int4 frustum_voxel_res[6];
    int4 frustum_fine_res[6];
    int4 frustum_coarse_res[6];
    int4 frustum_coarser_res[6];
};

struct CudaEnvmapMLP{
    float* __restrict__ coeffs;
    short* __restrict__ coeffs_16f;
    float* __restrict__ coeffs_adam_g1;
    float* __restrict__ coeffs_adam_g2;
    float* __restrict__ coeffs_grads;
};

struct CudaEnvmap{

    int* __restrict__ coarse_occupancy[6];
    uint64_t* __restrict__ coarse_occupancy_masks[6];

    int* __restrict__ fine_occupancy;
    int* __restrict__ fine_occupancy_neighbors;
    uint64_t* __restrict__ fine_occupancy_masks;

    void* __restrict__ tsdfs;
    void* __restrict__ convolved_tsdfs;
    void* __restrict__ tsdfs_adam_g1;
    void* __restrict__ tsdfs_adam_g2;
    void* __restrict__ tsdfs_grads;
    void* __restrict__ convolved_tsdfs_grads;

    void* __restrict__ features;
    void* __restrict__ convolved_features;
    void* __restrict__ features_adam_g1;
    void* __restrict__ features_adam_g2;
    void* __restrict__ features_grads;
    void* __restrict__ convolved_features_grads;

    void* __restrict__ angular_features;
    void* __restrict__ angular_features_adam_g1;
    void* __restrict__ angular_features_adam_g2;
    void* __restrict__ angular_features_grads;
    void* __restrict__ angular_features_averaged_grads;


    cudaTextureObject_t angular_features_tex;
    cudaSurfaceObject_t angular_features_surf;
    int packed_angular_features_half_dims;

    void* __restrict__ predictions;
    void* __restrict__ predictions_grads;

    int* __restrict__ visibility;

    EnvmapBlock* __restrict__ occupancy_tiles;
    EnvmapBlock* __restrict__ voxel_tiles;
    uint64_t* __restrict__ voxel_masks;
    uint64_t* __restrict__ voxel_lerp_masks;

    int* __restrict__ free_occupancy_tiles;
    int* __restrict__ free_voxel_tiles;

    int2* __restrict__ free_tiles_count;

    EnvmapAllocInfo* allocate_or_delete_stack;
    int* allocate_or_delete_current_stack_size;
    int allocate_or_delete_max_stack_size;

    int num_voxel_tiles;
    int num_occupancy_tiles;

    int SH_Order;
    float3 center;
    float3 half_extents;
    float3 far_planes;
    float3 near_planes;

    float4 frustum_proj[6];
    int4 frustum_voxel_res[6];
    int4 frustum_fine_res[6];
    int4 frustum_coarse_res[6];
    int4 frustum_coarser_res[6];

    CudaEnvmapMLP mlp;

    // hyperparameters
    float learningRate;
    float2 biasCorrections;
    float2 beta;

    float EnvmapSmoothness;
    float EnvmapEikonal;

};

struct Cuda_PerBatchInputData{
    CudaBlockDescriptorLevel blockDescriptorLevel[3];
    uint64_t* __restrict__ compressedOccupancyInterpolation;
    uint8_t* __restrict__ visibilityCounters;
    cudaSurfaceObject_t fineOccupancyNeighbors1;
    cudaSurfaceObject_t fineOccupancyNeighbors2;

    float3 minCorner;
    float3 volumeExtents;
    float min_transmittance;
    float voxel_size;
    float density;
    float allocationThreshold;
    float TSDFInverseSlope;
    int3 voxels_per_side;
    float MAX_STEP_SIZE;
    float MIN_STEP_SIZE;
    float TransmittanceStep;

    int numBlockDescriptors;
    int numCoarseBlockDescriptors;

    int MLP_SURFACE_FEATURE_BANDS;
    int MLP_ANGULAR_FEATURE_BANDS;
    float InvCamsInBatch;
    float MLPLearningRate;
    float2 MLPbeta;
    float2 MLPBiasCorrections;
    float gaussian_weights[3];

    // handles
    void* mlp;
    cudaSurfaceObject_t tsdf;
    cudaSurfaceObject_t convolved_tsdf;
    cudaSurfaceObject_t convolved_tsdf2;

    void* __restrict__ features16f[MLP_CUDA_MAX_SURFACE_FEATURE_BANDS];
    void* __restrict__ features_grads[MLP_CUDA_MAX_SURFACE_FEATURE_BANDS];

    int angular_features_sh_order;
    int angular_features_sh_coeffs;
    void* __restrict__ angular_features16f[MLP_CUDA_MAX_ANGULAR_FEATURE_BANDS];
    void* __restrict__ angular_features_grads[MLP_CUDA_MAX_ANGULAR_FEATURE_BANDS];

    float3 packed_angular_features_half_dims;
    cudaTextureObject_t packed_angular_features[MLP_CUDA_MAX_ANGULAR_FEATURE_BANDS];

    cudaSurfaceObject_t voxels_colors_surf;  // tuple (tsdf, voxel_colors)
    cudaSurfaceObject_t voxels_colors_tex;  // tuple (tsdf, voxel_colors)
    cudaSurfaceObject_t convolved_voxels_colors;
    void* __restrict__ voxels_colors_grads_linear; // Half4*
    cudaSurfaceObject_t normals_surf;
    cudaSurfaceObject_t normals_tex;
    cudaSurfaceObject_t normals_grads;
    cudaSurfaceObject_t tsdf_grads;
    cudaSurfaceObject_t convolved_tsdf_grads;

    float MaskRegularization;
    float BinarizationReg2D;
    float ColorCorrectSmoothnessReg;
    float ColorSmoothingReg;
    bool OptimizeWithinLightSpots;

    float PhotometricLossWeight;
    float PhotometricLossEpsilon;
    float MaskCarvingReg;
    bool perChannelCorrection;
    float OutsideMaskLossWeight;
    bool perCameraLatentCode;

    int iteration; // iteration within lod

    float4* camera_metrics;
    uint32_t* frustumTileVisibility;

    ColorCorrectionData* colorCorrection;
    CameraLatentCode* cameraLatentCodes;
    float4* spots;

    // envmap
    CudaEnvmap envmap;

};

struct Cuda_PerCamInputData{
    bool SparseMode;
    bool UseBackgrounds;
    int camIndex;

    int2 imageSizeAtLOD; // size of the camera at current lod
    int ImageLOD;

    bool half_prec; // rgba16f vs rgba8, only applies to surf_bgPixels && surf_gtPixels, all the rest is float16
    cudaSurfaceObject_t surf_gtPixels;
    cudaSurfaceObject_t surf_bgPixels;

    int tiles_count;
    int tile_descriptor_offset;
    int tile_buffer_offset;
    void* tileDescriptors2D;// TileDescriptor2D*
    int num_tiles_descriptors;
    void* __restrict__ gtPixels; // Half4*
    void* __restrict__ cinf_transmittance;// Half4*   result of the volume integral
    void* __restrict__ rendered_color_transmittance;// Half4*  final color after color correction
    void* __restrict__ dLoss_dCinf_transmittance;// Half4*
    cudaSurfaceObject_t surf_occupancy; // 2D occupancy texture

    int2 surfSizes; // actual dimensions of the surfaces below
    cudaSurfaceObject_t surf_Cinf_Tinf;
    cudaSurfaceObject_t surf_Lo_Tinf;
    cudaSurfaceObject_t surf_dLoss_dCinf_Tinf;

    bool use_envmap;
    cudaSurfaceObject_t envmap_surf_Cinf_Tinf;
    cudaSurfaceObject_t envmap_surf_dLoss_dCinf_Tinf;

    bool train_background_shadowmaps;
    cudaSurfaceObject_t background_shadowmap;
    float* __restrict__ background_shadowmap_grad;
    cudaSurfaceObject_t background_shadowmap_adam;

    bool RemoveDistortion;
    float4 K;
    float4 distortion1;
    float4 distortion2;

    // each column of the camera's rotation matrix
    float3 R0;
    float3 R1;
    float3 R2;
    float3 camCenter;

    int PROJECTION_MODEL;

    int2 mousePos;
    float4* dda_data;
    float4* envmap_dda_data;
    int dda_max_iterations;
    int otherRenderMode;

    int firstSpot;
    int numSpots;

    bool Visualization; // true if visualizing, false for standard pipeline
    float4 BackgroundColor;
    int renderMode;
    bool applyColorCorrection;
    bool RemoveGround;
    float GroundHeight;

    int Visualization_SH_Order;

    int4* steps_counter;
};

class CudaTimer{
public:
    CudaTimer() {
        checkCudaErrors(cudaEventCreate(&t_start));
        checkCudaErrors(cudaEventCreate(&t_stop));
    }
    virtual ~CudaTimer() {
        checkCudaErrors(cudaEventDestroy(t_start));
        checkCudaErrors(cudaEventDestroy(t_stop));
    }
    void start() {
        checkCudaErrors(cudaEventRecord(t_start));
    }
    void stop() {
        checkCudaErrors(cudaEventRecord(t_stop));
    }
    float getDeltaMS() {
        if(lastResult == 0.0f && cudaEventQuery(t_start) == cudaSuccess &&  cudaEventQuery(t_stop) == cudaSuccess){
            cudaEventElapsedTime(&lastResult, t_start, t_stop);
        }
        return lastResult;
    }
private:
    cudaEvent_t t_start, t_stop;
    float lastResult = 0.0f;
};

class CudaTimerList{
private:
    std::list<CudaTimer> timers;
    int max_size = 100;
    float lastResult = 0.0f;
    double total = 0.0;
public:
    CudaTimer& push_back(){
        if((int)timers.size() > max_size){
            float res = 0.0f;
            if(!getResultAndPopFrontIfAvailable(res)){
                timers.pop_front();
            }
        }
        timers.emplace_back();
        return *timers.rbegin();
    }

    float getNLastResults(const int N){
        std::vector<float> results;
        results.reserve(max_size);
        float res = 0;
        while(getResultAndPopFrontIfAvailable(res)){
            results.push_back(res);
        }
        res = 0;
        for(int i=0; i<std::min(N, (int)results.size()); i++){
            res += results[(int)results.size()-1-i];
        }
        if(res != 0){
            lastResult = res;
        }
        return lastResult;
    }
    bool getResultAndPopFrontIfAvailable(float& res){
        if(timers.empty()){
            return false;
        }
        if((res = timers.front().getDeltaMS()) != 0.0f){
            total += res;
            timers.pop_front();
            return true;
        }
        return false;
    }

    float getTotal(){
        return (float)total;
    }
};


#endif //MYPROJECT_CUDAINPUTDATA_H
