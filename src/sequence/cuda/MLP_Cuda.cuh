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

#ifndef MYPROJECT_MLP_CUDA_CUH
#define MYPROJECT_MLP_CUDA_CUH

#include "CudaInputData.h"
#include "CudaUniforms.cuh"
#include "Color_Correction.cuh"

enum CUDA_SHADING_OPS{
    CUDA_SHADING_OPS_FULLSCREEN_RENDER=0,
    CUDA_SHADING_OPS_FULLSCREEN_COLOR_CORRECT,
    CUDA_SHADING_OPS_FORWARD,
    CUDA_SHADING_OPS_ACCUMULATE_TSDF_GRADS,
    CUDA_SHADING_OPS_BACKWARD,
    CUDA_SHADING_OPS_COLOR_CORRECT,
    CUDA_SHADING_OPS_UPDATE,
    CUDA_SHADING_OPS_CLEAR,
    CUDA_SHADING_OPS_BLUR_VOXEL_COLORS,
    CUDA_EXTRACT_VERTEX_COLORS,
    CUDA_SHADING_OPS_NUM_OPS
};

class MLP_Cuda{
public:
    MLP_Cuda(CudaUniforms& cudaUniforms);
    virtual ~MLP_Cuda();

    void call_forward_pass(const int SMs, bool training, bool normal_shading, bool frustum_culling, int mode=0, int selected_feature_band=0, bool fresnel_term=true, bool disable_surface_features=false);
    void call_backward_pass(const int SMs, bool frustum_culling);
    void call_update(const std::vector<int>& cam_indices, const bool firstLOD, const bool ignore_fresnel_term, const std::vector<Color_Correction::BackgroundShadowMapStruct>& bg_structs);
    void call_upscale_bg_shadowmap(Color_Correction::BackgroundShadowMapStruct bg_struct0, Color_Correction::BackgroundShadowMapStruct bg_struct1);
    void call_clear_grads(const bool resetAdam, const std::vector<int>& cam_indices, const std::vector<Color_Correction::BackgroundShadowMapStruct>& bg_structs);
    void call_extract_vertex_colors(const int SMs, void* vertices, int num_vertices, const float* transform);
    void call_color_mapping(const int SMs, const bool training);
    void call_accumulate_tsdf_grads(const int SMs);

    float getTimerMS(CUDA_SHADING_OPS op, const int N, bool total){
        if(total){
            return timers[op].getTotal();
        }else{
            return timers[op].getNLastResults(N);
        }
    }

private:
    std::vector<CudaTimerList> timers;
    CudaUniforms& cudaUniforms;
    Color_Correction colorCorrection;

    uint2 kernel_launch_params_forward;
    uint2 kernel_launch_params_backward;
};

#endif //MYPROJECT_MLP_CUDA_CUH
