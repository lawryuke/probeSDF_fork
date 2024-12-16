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

#ifndef MYPROJECT_VOLUMERENDERINGCUDA_CUH
#define MYPROJECT_VOLUMERENDERINGCUDA_CUH

#include "CudaInputData.h"
#include "CudaUniforms.cuh"

enum CUDA_RENDERING_OPS{
    CUDA_RAYMARCHING_FORWARD_PASS,
    CUDA_RAYMARCHING_FORWARD_PASS_FULLSCREEN,
    CUDA_RAYMARCHING_BACKWARD_PASS,
    CUDA_RAYMARCHING_NUM_OPS
};

class VolumeRenderingCuda {
public:
    VolumeRenderingCuda(CudaUniforms& cudaUniforms);
    virtual ~VolumeRenderingCuda();

    void call_forward(const int SMs, const int tiles_x, const int tiles_y, const bool training);
    void call_backward(const int tiles_x, const int tiles_y);

    float getTimerMS(CUDA_RENDERING_OPS op, const int N, bool total){
        if(total){
            return timers[op].getTotal();
        }else{
            return timers[op].getNLastResults(N);
        }
    }

private:
    std::vector<CudaTimerList> timers;
    CudaUniforms& cudaUniforms;
};


#endif //MYPROJECT_VOLUMERENDERINGCUDA_CUH
