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

#include "DownScale.h"

#include "DataManager.h"

DownScale::DownScale() {
	downscaleBindlessShader.init_uniforms({"srcImage", "dstImage", "raw2rgb"});
	upscaleBindlessShader.init_uniforms({"srcImage", "dstImage"});
	downscaleVisualHullShader.init_uniforms({"camIndex", "dstLOD"});
	upscaleVisualHullShader.init_uniforms({"camIndex", "dstLOD"});
}

DownScale::~DownScale() {
}


void DownScale::apply(TexturePtr& src, TexturePtr& dest, bool raw2rgb) const {

	downscaleBindlessShader.start();
	const int width = dest->getWidth();
	const int height = dest->getHeight();

	glm::ivec2 groups = glm::ivec2(divUp(width, 8), divUp(height, 8));

	downscaleBindlessShader.loadHandle("srcImage", src->getTextureHandle());
	downscaleBindlessShader.loadHandle("dstImage", dest->getImageHandle());
	downscaleBindlessShader.loadInt("raw2rgb", raw2rgb);

	glDispatchCompute(groups.x, groups.y, 1);
	glMemoryBarrier(GL_ALL_BARRIER_BITS);
	downscaleBindlessShader.stop();

}

void DownScale::applyUpscale(TexturePtr& src, TexturePtr& dest) const{
	const int width = dest->getWidth();
	const int height = dest->getHeight();

	glm::ivec2 groups = glm::ivec2(divUp(width, 8), divUp(height, 8));

	upscaleBindlessShader.start();
	upscaleBindlessShader.loadHandle("srcImage", src->getTextureHandle());
	upscaleBindlessShader.loadHandle("dstImage", dest->getImageHandle());
	glDispatchCompute(groups.x, groups.y, 1);
	glMemoryBarrier(GL_ALL_BARRIER_BITS);
	upscaleBindlessShader.stop();

}

int DownScale::downscaleVisualHull(DataManager& dataManager, int dstLOD) const {
	const int nbCams = dataManager.getNbCameras();

	RenderingBase::VBO AtomicBlock = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);
	AtomicBlock.storeData(std::vector<uint32_t>(nbCams).data(), sizeof(uint32_t)*nbCams, GL_STATIC_DRAW);
	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, AtomicBlock.getID());

	auto& lod = dataManager.imageLODs[dstLOD];

	downscaleVisualHullShader.start();
	downscaleVisualHullShader.loadInt("dstLOD", dstLOD);

	for(int i=0; i<nbCams; i++){
		downscaleVisualHullShader.loadInt("camIndex", i);

		glm::ivec2 groups = glm::ivec2(
				divUp(lod.cameras[i].width, DEPTHMAP_TILE_WIDTH),
				divUp(lod.cameras[i].height, DEPTHMAP_TILE_WIDTH));

		glDispatchCompute(groups.x, groups.y, 1);
		glMemoryBarrier(GL_ALL_BARRIER_BITS);
		if(i+1<nbCams){
			glCopyNamedBufferSubData(AtomicBlock.getID(), AtomicBlock.getID(), i*4, (i+1)*4, 4);
		}

	}

	lod.depthTilesPerCameras = std::vector<int>();
	lod.depthTilesPerCameras.reserve(nbCams);

	int counter = 0;
	int* counterPtr = (int*)glMapNamedBuffer(AtomicBlock.getID(), GL_READ_ONLY);
	for(int i=0; i<(int)nbCams; i++){
		int prevValue = counter;
		counter = counterPtr[i];
		lod.depthTilesPerCameras.push_back(counter - prevValue);
	}
	glUnmapNamedBuffer(AtomicBlock.getID());

	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
	downscaleVisualHullShader.stop();

	return counter;
}

int DownScale::upscaleVisualHull(DataManager& dataManager, int dstLOD) const {
	const int nbCams = dataManager.getNbCameras();

	RenderingBase::VBO AtomicBlock = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);
	AtomicBlock.storeData(std::vector<uint32_t>(nbCams).data(), sizeof(uint32_t)*nbCams, GL_STATIC_DRAW);
	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, AtomicBlock.getID());

	auto& lod = dataManager.imageLODs[dstLOD];

	upscaleVisualHullShader.start();
	upscaleVisualHullShader.loadInt("dstLOD", dstLOD);

	for(int i=0; i<nbCams; i++){
		upscaleVisualHullShader.loadInt("camIndex", i);

		glm::ivec2 groups = glm::ivec2(
						divUp(lod.cameras[i].width, DEPTHMAP_TILE_WIDTH),
						divUp(lod.cameras[i].height, DEPTHMAP_TILE_WIDTH));

		glDispatchCompute(groups.x, groups.y, 1);
		glMemoryBarrier(GL_ALL_BARRIER_BITS);
		if(i+1<nbCams){
			glCopyNamedBufferSubData(AtomicBlock.getID(), AtomicBlock.getID(), i*4, (i+1)*4, 4);
		}
	}
	lod.depthTilesPerCameras = std::vector<int>();
	lod.depthTilesPerCameras.reserve(nbCams);
	int counter = 0;
	int* counterPtr = (int*)glMapNamedBuffer(AtomicBlock.getID(), GL_READ_ONLY);
	for(int i=0; i<(int)nbCams; i++){
		int prevValue = counter;
		counter = counterPtr[i];
		lod.depthTilesPerCameras.push_back(counter - prevValue);
	}
	glUnmapNamedBuffer(AtomicBlock.getID());

	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
	upscaleVisualHullShader.stop();

	return counter;
}
