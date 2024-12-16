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

#include "CudaGLInterop.h"

#include "../opengl_loader/glad/glad.h"
#include <cuda_gl_interop.h>

namespace RenderingBase {

cudaGraphicsResource_t CudaGLInterop::registerBuffer(unsigned int id){
    cudaGraphicsResource_t res = nullptr;
    checkCudaErrors(cudaGraphicsGLRegisterBuffer(&res, id, cudaGraphicsRegisterFlagsNone));
    return res;
}
void CudaGLInterop::unregisterBuffer(cudaGraphicsResource_t* resource){
    checkCudaErrors(cudaGraphicsUnregisterResource(*resource));
    resource = nullptr;
}

cudaGraphicsResource_t CudaGLInterop::registerImage(unsigned int id, unsigned int target) {
    cudaGraphicsResource_t res = nullptr;
    checkCudaErrors(cudaGraphicsGLRegisterImage(&res, id, target, cudaGraphicsRegisterFlagsSurfaceLoadStore));
    return res;
}

void CudaGLInterop::unregisterImage(cudaGraphicsResource_t* resource){
    checkCudaErrors(cudaGraphicsUnregisterResource(*resource));
    resource = nullptr;
}

}
