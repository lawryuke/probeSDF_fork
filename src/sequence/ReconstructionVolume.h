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

#ifndef SRC_SEQUENCE_RECONSTRUCTIONVOLUME_H_
#define SRC_SEQUENCE_RECONSTRUCTIONVOLUME_H_

#include "../rendering_base/openglObjects.h"
#include "../rendering_base/Camera.h"
#include "../rendering_base/Parameters.h"
#include "MarchingCubes.h"
#include "CPUCommonTypes.h"
#include "../rendering_base/Texture3D.h"
#include "../rendering_base/BindlessTexture2DArray.h"
#include "../rendering_base/BindlessTexture3DArray.h"

#include "DataManager.h"

#include <vector>
#include <functional>
#include "VisualHullDepthmap.h"
#include "SparseGrid.h"
#include "cuda/PrepareCudaData.h"

class ReconstructionVolume {
public:
	enum OPS{
		MARCHING_CUBES,
		RESERVE_VOXELS,
		INIT_VOXELS,
		NUM_OPS
	};


	ReconstructionVolume(DataManager& dataManager);
	virtual ~ReconstructionVolume();

	float getTimerMs(OPS op, bool total);

	bool displayStatusMsg(SparseGrid* sparseGrid);
	void updateGUI(SparseGrid* sparseGrid, bool readOnly=false);
	void render(int selectedCameraIndex, const RenderingBase::Camera& camera, bool RenderMeshAlone, bool SideBySideViews, bool NoVolumeLines);
	void render(int selectedCameraIndex, const glm::mat4& canvas_transform, bool RemoveDistortion, bool RenderMesh, bool NoVolumeLines);
	void renderTestCamera(int selectedCameraIndex, const glm::mat4& canvas_transform,
			const std::vector<CameraInfo>& cameras, bool useColors);
	bool build(SparseGrid& sparseGrid, PrepareCudaData& prepareCudaData);

	void showPlaneCutWindow();
    void showEnvmapPlaneCutWindow();
	void extractMesh();

    bool shouldExtractVertexColors(){
        if(dataManager.sparseGridData.TotalVertices > 0 && params.getBool("RenderMesh") && params.getBool("useColors")){
            return true;
        }
        return false;
    }

	std::function<void()> exportMeshTo(const std::string& path, const std::string& format);

	ImageLOD& getCurrentImageLOD(){
		return dataManager.imageLODs[dataManager.getCurrentLOD()];
	}

    bool IsPlaneCutActive = false;
    bool IsEnvmapPlaneCutActive = false;
private:
	RenderingBase::Parameters params = RenderingBase::Parameters("ReconstructionVolume");

	DataManager& dataManager;

    RenderingBase::Shader reserveAllVoxelsShader = RenderingBase::ShaderLoader::load("reconstructionVolume/reserveAllVoxels.cp");
	RenderingBase::Shader reserveVoxelsShader = RenderingBase::ShaderLoader::load("reconstructionVolume/reserveVoxels.cp");
	RenderingBase::Shader initDepthmapsShader = RenderingBase::ShaderLoader::load("reconstructionVolume/initDepthmaps.cp");
    RenderingBase::Shader fillVoxelsShader = RenderingBase::ShaderLoader::load("reconstructionVolume/fillVoxels.cp");
    RenderingBase::Shader fillVoxelsEllipsoidShader = RenderingBase::ShaderLoader::load("reconstructionVolume/fillVoxelsEllipsoid.cp");
    RenderingBase::Shader volumeBoxShader = RenderingBase::ShaderLoader::load("reconstructionVolume/volume.vs", "reconstructionVolume/volume.gs", "reconstructionVolume/volume.fs");
	RenderingBase::Shader meshShader = RenderingBase::ShaderLoader::load("mesh/mesh.vs", "mesh/mesh.fs");

	glm::vec4 clipEquation = glm::vec4(0.0);
	glm::vec4 planeCutValueUnderMouseCursor = vec4(0.0f);
    RenderingBase::Shader planeCutShader = RenderingBase::ShaderLoader::load("planeCut/drawPlaneCut.vs", "planeCut/drawPlaneCut.fs");
    RenderingBase::Shader envmapPlaneCutShader = RenderingBase::ShaderLoader::load("planeCut/drawEnvmapPlaneCut.vs", "planeCut/drawEnvmapPlaneCut.fs");

    RenderingBase::VAO quad = RenderingBase::VAO();

	std::vector<RenderingBase::QueryBuffer> timers;

	void exportMeshToTemp();
	void reserveVoxels(SparseGrid& sparseGrid, PrepareCudaData& prepareCudaData);

	MarchingCubes marchingCubes;
};

#endif /* SRC_SEQUENCE_RECONSTRUCTIONVOLUME_H_ */
