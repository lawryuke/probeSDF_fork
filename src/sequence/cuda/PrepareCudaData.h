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

#ifndef MYPROJECT_PREPARECUDADATA_H
#define MYPROJECT_PREPARECUDADATA_H

#include <cuda_runtime_api.h>
#include "CudaInputData.h"


#include "../DataManager.h"
#include "CudaUniforms.cuh"


class PrepareCudaData {
public:
    PrepareCudaData(DataManager& dataManager);
    virtual ~PrepareCudaData();

    void mapResources();
    void unmapResources();

    void prepareBatchData(const Hyperparameters& hyperparameters);
    void prepareCamData(const CamBatch& batch, int batch_index, bool SparseMode);
    void prepareCamDataForRender(int cam_index,
                                 int ImageLOD,
                                 int color_correct_camera,
                                 bool useBackground,
                                 vec4 BackgroundColor,
                                 bool applyColorCorrection,
                                 int renderMode, // Final Color (color correct + bg) / CINF / Tinf
                                 int otherRenderMode, // color / normal / ndotv
                                 int Visualization_SH_Order,
                                 TexturePtr& dst,
                                 TexturePtr& dst_envmap,
                                 bool RemoveDistortion,
                                 bool RemoveGround,
                                 float GroundHeight,
                                 ivec2 mousePos,
                                 BindlessBuffer<vec4>& dda_buffer,
                                 BindlessBuffer<ivec4>& volume_render_steps_counter_buffer);

    CudaUniforms cudaUniforms;
private:
    DataManager& dataManager;
    BindlessBuffer<int> dummy;
};


#endif //MYPROJECT_PREPARECUDADATA_H
