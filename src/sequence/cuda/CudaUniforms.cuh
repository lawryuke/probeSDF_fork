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

#ifndef MYPROJECT_CUDAUNIFORMS_CUH
#define MYPROJECT_CUDAUNIFORMS_CUH

#include "CudaInputData.h"

struct CudaUniforms {
    Cuda_PerBatchInputData perBatchData;
    Cuda_PerCamInputData perCamData;
};

#endif //MYPROJECT_CUDAUNIFORMS_CUH
