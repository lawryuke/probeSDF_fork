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

#ifndef MYPROJECT_COLOR_CORRECTION_CUH
#define MYPROJECT_COLOR_CORRECTION_CUH

#include "CudaInputData.h"
#include "CudaUniforms.cuh"

class Color_Correction {
public:
    Color_Correction(CudaUniforms& cudaUniforms);
    ~Color_Correction();

    struct BackgroundShadowMapStruct{
        cudaSurfaceObject_t shadowmap;
        float* shadowmap_grad;
        cudaSurfaceObject_t shadowmap_adam;
        int width;
        int height;
    };

    void call_update(const std::vector<int>& cam_indices, const bool firstLOD, const std::vector<BackgroundShadowMapStruct>& bg_structs);
    void call_upscale_bg_shadowmap(BackgroundShadowMapStruct bg_struct0, BackgroundShadowMapStruct bg_struct1);
    void call_clear_grads(const bool resetAdam, const std::vector<int>& cam_indices, const std::vector<BackgroundShadowMapStruct>& bg_structs);
    void call_forward_backward(const int SMs, const bool forward);
private:
    CudaUniforms& cudaUniforms;
};


#endif //MYPROJECT_COLOR_CORRECTION_CUH
