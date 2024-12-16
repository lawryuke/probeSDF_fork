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

#include "MarchingCubes.h"

#include "MarchingCubesLUT.h"

MarchingCubes::MarchingCubes(DataManager& dataManager) : dataManager(dataManager) {
	marchingCubesShader.init_uniforms({"SDF_OFFSET", "transform",
                                       "RemoveGround", "GroundHeight"});

	//Make a bigger buffer whose every 16 element is the number of triangles to generate
	GLint buff[256 + 3 * 5 * 256];
	for (int i = 0; i < 256; i++) {
		int triangles = 0;
		for (int j = 0; j < 5; j++) {
			if (::EdgesLUT[i][j][0] == -1) {
				break;
			}
			triangles++;
		}

		for (int j = 0; j < 5; j++) {
			for (int k = 0; k < 3; k++) {
				buff[16 * i + 3 * j + k + 1] = ::EdgesLUT[i][j][k];
			}
		}
		buff[i * 16] = triangles;
	}


	LUT.bind();
	LUT.storeData(&buff, sizeof(buff), GL_STATIC_DRAW);
	LUT.unbind();
}

MarchingCubes::~MarchingCubes() {
}

int MarchingCubes::extractMesh(float SDF_OFFSET,
		glm::mat4 transform, bool RemoveGround, float GroundHeight) {
	marchingCubesShader.start();
	marchingCubesShader.loadFloat("SDF_OFFSET", SDF_OFFSET);
	marchingCubesShader.loadMat4("transform", transform);
    marchingCubesShader.loadInt("RemoveGround", RemoveGround);
    marchingCubesShader.loadFloat("GroundHeight", GroundHeight);

	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, LUT.getID());

	const int zero = 0;
	RenderingBase::VBO Atomics = RenderingBase::VBO(GL_ATOMIC_COUNTER_BUFFER);
	Atomics.storeData(&zero, sizeof(int), GL_STATIC_DRAW);
	glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER, 0, Atomics.getID());

	glDispatchCompute(dataManager.sparseGridData.getAllocatedVoxelBlocks(), 1, 1);

	glMemoryBarrier(GL_ALL_BARRIER_BITS);
	dataManager.checkErrors();

	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, 0);
	glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER, 0, 0);

	marchingCubesShader.stop();

	int* ptr = (int*)glMapNamedBuffer(Atomics.getID(), GL_READ_ONLY);
	int TotalVertices = ptr[0];
	glUnmapNamedBuffer(Atomics.getID());

	return TotalVertices;
}
