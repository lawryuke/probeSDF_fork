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

#ifndef SRC_SEQUENCE_MARCHINGCUBES_H_
#define SRC_SEQUENCE_MARCHINGCUBES_H_

#include <memory>

#include "../rendering_base/openglObjects.h"
#include "../rendering_base/Texture3D.h"
#include "DataManager.h"

class MarchingCubes {
public:
	MarchingCubes(DataManager& dataManager);
	virtual ~MarchingCubes();

	int extractMesh(float SDF_OFFSET,
			glm::mat4 transform, bool RemoveGround, float GroundHeight);
private:
	RenderingBase::Shader marchingCubesShader = RenderingBase::ShaderLoader::load("reconstructionVolume/marchingCubes.cp");
	RenderingBase::VBO LUT = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);

	DataManager& dataManager;
};

#endif /* SRC_SEQUENCE_MARCHINGCUBES_H_ */
