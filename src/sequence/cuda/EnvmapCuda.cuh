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

#ifndef MYPROJECT_ENVMAPCUDA_CUH
#define MYPROJECT_ENVMAPCUDA_CUH

#include "CudaUniforms.cuh"

class EnvmapCuda {
public:
    EnvmapCuda(CudaUniforms& cudaUniforms);
    virtual ~EnvmapCuda();

    void clearGrads();
    void forward(const int tiles_x, const int tiles_y);
    void backward(const int tiles_x, const int tiles_y);
    void trim(const bool alloc_or_delete);
    void initLerpMasks();
    void update();
    void countNextLevelOfDetailTiles(int& coarseTiles, int& fineTiles, const CudaEnvmapUpscaleData& upscaleData);
    void initFromPreviousLevel(const CudaEnvmapUpscaleData& upscaleData);
private:
    CudaUniforms& cudaUniforms;
    int SMs;
    uint2 kernel_launch_params_forward;
    uint2 kernel_launch_params_backward;
};


#endif //MYPROJECT_ENVMAPCUDA_CUH
