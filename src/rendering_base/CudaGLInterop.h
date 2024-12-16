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

#ifndef MYPROJECT_CUDAGLINTEROP_H
#define MYPROJECT_CUDAGLINTEROP_H

#include <cuda_runtime_api.h>
#include <iostream>
#include "../sequence/cuda/helper_cuda.h"


namespace RenderingBase {

class CudaGLInterop {
public:
    static cudaGraphicsResource_t registerBuffer(unsigned int id);
    static cudaGraphicsResource_t registerImage(unsigned int id, unsigned int target);
    static void unregisterBuffer(cudaGraphicsResource_t* resource);
    static void unregisterImage(cudaGraphicsResource_t* resource);
};

}

#endif //MYPROJECT_CUDAGLINTEROP_H
