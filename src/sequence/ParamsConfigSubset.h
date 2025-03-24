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

#ifndef MYPROJECT_PARAMSCONFIGSUBSET_H
#define MYPROJECT_PARAMSCONFIGSUBSET_H

#include <vector>
#include <string>
#include "../rendering_base/Parameters.h"


static const std::vector<std::string> params_config_subset = {
        "DifferentialRendering#activeCameras0",
        "DifferentialRendering#activeCameras1",
        "DifferentialRendering#activeCameras2",
        "DifferentialRendering#activeCameras3",
        "DifferentialRendering#testCameras0",
        "DifferentialRendering#testCameras1",
        "DifferentialRendering#testCameras2",
        "DifferentialRendering#testCameras3",
        "ReconstructionVolume#VolumeExtent",
        "ReconstructionVolume#VolumeMinCorner",
        "ReconstructionVolume#VoxelSize",

        "SceneReferenceFrame#SceneRotation",
        "SceneReferenceFrame#SceneScale",
        "SceneReferenceFrame#SceneTranslation",
        "SceneReferenceFrame#FrustumsLength",

        "SceneReferenceFrame#ScaleMatrixRow0",
        "SceneReferenceFrame#ScaleMatrixRow1",
        "SceneReferenceFrame#ScaleMatrixRow2",
        "SceneReferenceFrame#ScaleMatrixRow3",

        "Window#CalibrationFile",
        "Window#ExportDir",
        "Window#SequenceFile",
        "Window#ScheduleFile",
        "Window#UseBackgrounds",
        "Window#TrainBackgroundShadowMaps",
        "Window#BackgroundsDir",
        "Window#BackgroundColor",

        "Window#imagePyramidLevels",
        "Window#segmentationPyramidLevel",

        "Window#MLP_SURFACE_FEATURES",
        "Window#MLP_ANGULAR_FEATURES",
        "Window#ANGULAR_FEATURES_SH_ORDER",
        "Window#UseMasks",
        "Window#SkipVisualHull",

        "ReconstructionVolume#RemoveGround",
        "ReconstructionVolume#GroundHeight",

        "Window#RawImages",

        "DifferentialRendering#OptimizeColorCorrection",
        "DifferentialRendering#OptimizePerCamLatentCode",
        "DifferentialRendering#OptimizeWithinLightSpots",
        "DifferentialRendering#IgnoreFresnelTerm",

        "Envmap#OptimizeEnvmap",
        "Envmap#DepthVoxels",
        "Envmap#SHOrder",
        "Envmap#FarPlane",

        "Window#ExportMeshes",
        "Window#ExportVolumetricData",
        "Window#ExportRenders",

};

#endif //MYPROJECT_PARAMSCONFIGSUBSET_H
