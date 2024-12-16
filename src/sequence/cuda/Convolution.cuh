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

#ifndef MYPROJECT_CONVOLUTION_CUH
#define MYPROJECT_CONVOLUTION_CUH

#include "CudaInputData.h"
#include "CudaUniforms.cuh"

void set_kernel_blur_smem();

void call_kernel_clear_voxels_colors_grads(const int SMs, const CudaUniforms& cudaUniforms);
void call_kernel_blur_grid(const int SMs, const BlurMode mode, const CudaUniforms& cudaUniforms);

#endif //MYPROJECT_CONVOLUTION_CUH
