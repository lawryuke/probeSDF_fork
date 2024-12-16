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

#include <vector>

#include "../glm/vec4.hpp"
#include "../glm/gtx/norm.hpp"
#include "../glm/gtx/string_cast.hpp"
#include "../glm/mat4x4.hpp"

#include <numbers>
#include <algorithm>
#include <numeric>

#include "SceneReferenceFrame.h"
#include "VisualHull.h"

VisualHull::VisualHull(DataManager& dataManager) : dataManager(dataManager){

	shader.init_uniforms({"projectionView", "transform", "PROJECTION_TYPE",
		"canvas_transform", "selectedCamIndex", "RemoveDistortion", "PixelOffset",
		"frustumsLength", "LOD"});
	borderShader.init_uniforms({"canvas_transform", "RemoveDistortion", "selectedCamIndex", "viewpoint", "LOD"});
	bvhShader.init_uniforms({"canvas_transform", "RemoveDistortion", "selectedCamIndex", "viewpoint", "LOD", "selectedLevel"});
	raytracingShader.init_uniforms({"ViewCount", "MaxIterations", "PixelOffset", "reconstructionVolumeMinCorner", "reconstructionVolumeMaxCorner", "LOD"});
	writeVisualHullMaskShader.init_uniforms({"camIndex", "LOD"});

	const int N = 3;
	timers.reserve(N);
	for(int i=0; i<N; i++){
		timers.emplace_back(GL_TIME_ELAPSED);
	}
}

VisualHull::~VisualHull() {
}


bool VisualHull::displayStatusMsg(){

	if(ImGui::TreeNode("VisualHull status")){
		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Raytracing on borders: %.3f ms", timers.at(0).getLastResult(true)*1.0E-6);
		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Build occupancy textures: %.3f ms", timers.at(1).getLastResult(true)*1.0E-6);
		ImGui::TreePop();
	}

	return false;
}

void VisualHull::updateGUI(const RenderingBase::Camera &camera, Backgrounds& backgrounds, VisualHullDepthMaps& depthmaps,
		const DownScale& downscale, int selectedCameraIndex) {

	ImVec2 buttonSize =  ImVec2(ImGui::GetContentRegionAvailWidth(), ImGui::GetTextLineHeight()*1.5f);

	//ImGui::Checkbox("Use shader emulator", &params.getBool("UseShaderEmulator"));
	ImGui::Checkbox("Render Points", &params.getBool("RenderPoints"));
	ImGui::SliderInt("Depthmap Selection", &params.getInt("DepthmapSelection"), -1, depthmaps.getNbCameras()-1);
	ImGui::SliderInt("BVH level", &params.getInt("BVH_level"), -1, 30);
	ImGui::SliderInt("MaxIterations", &params.getInt("MaxIterations"), 0, 15);


	const int viewpoint = params.getInt("DepthmapSelection");

	if(ImGui::Button("Raytracing on borders", buttonSize)){
		backgrounds.applySegmentation(depthmaps, -1);
		bool overflow = raytracingOnBorders(depthmaps);
		if(!overflow){
			build2DOccupancyTextures(depthmaps, downscale);
		}
	}


	if(viewpoint != -1){
		std::stringstream ss;
		const auto& depthmap = depthmaps.depthmaps.at(viewpoint);
		ss <<"Foreground pixels tiles: " <<depthmap.pixelData.ForegroundPixels / DEPTHMAP_TILE_SIZE <<std::endl;
		ss <<"Border pixels: " <<depthmap.borderData.BorderPixels <<std::endl;
		std::string statusMsg = ss.str();
		ImGui::TextColored(ImVec4(1, 0, 1, 1), statusMsg.c_str(), "");
	}


	if(ImGui::TreeNode("Enable/Disable cameras for visual hull computation")){
		const int nCams = depthmaps.getNbCameras();
        glm::ivec4* activeCameras[4] = {
                &params.getiVec4("DifferentialRendering#activeCameras0"),
                &params.getiVec4("DifferentialRendering#activeCameras1"),
                &params.getiVec4("DifferentialRendering#activeCameras2"),
                &params.getiVec4("DifferentialRendering#activeCameras3")
        };

        static std::array<bool, MAX_CAMERAS> states = {};
        for(int i=0; i<nCams; i++){
            states[i] = isCameraActive(*activeCameras[i / 128], i % 128);
        }

		ImVec2 halfButtonSize =  ImVec2(ImGui::GetContentRegionAvailWidth() / 2, ImGui::GetTextLineHeight()*1.5f);

		if(ImGui::Button("Select all", halfButtonSize)){
			for(int i=0; i<nCams; i++){
				states[i] = true;
			}
		}
		ImGui::SameLine();
		if(ImGui::Button("De-select all", halfButtonSize)){
			for(int i=0; i<nCams; i++){
				states[i] = false;
			}
		}

		const int COLUMNS_COUNT = 5;
		if (ImGui::BeginTable("table_activeCameras", COLUMNS_COUNT, ImGuiTableFlags_Borders))
		{

		int i = 0;
		for (int row = 0; row < (nCams + COLUMNS_COUNT-1) / COLUMNS_COUNT; row++)
		{
			ImGui::TableNextRow();
			for (int column = 0; column < COLUMNS_COUNT; column++)
			{
				ImGui::TableSetColumnIndex(column);
				if(i < nCams){
					char buf[32];
					sprintf(buf, "Cam %d   ", i);
					ImGui::Checkbox(buf, &states[i]);
				}
				i++;
			}
		}
		ImGui::EndTable();
		}
        for(int i=0; i<nCams; i++){
            setCameraActive(*activeCameras[i / 128], i % 128, states[i]);
        }

		ImGui::TreePop();
	}


	displayStatusMsg();

}

void VisualHull::render(const RenderingBase::Camera &camera, const VisualHullDepthMaps& depthmaps) {

	dataManager.prepareDebugBlock();

	glm::mat4 transform = glm::mat4(1.0);

	if(params.getBool("RenderPoints")){
		shader.start();
		shader.loadMat4("projectionView", camera.getProjectionViewMatrix());
		shader.loadMat4("transform", transform);
		shader.loadInt("PROJECTION_TYPE", RENDER_PROJECTION_TYPE::PROJECT_ON_3D_CANVAS);
		shader.loadFloat("frustumsLength", SceneReferenceFrame::getFrustumsLength());
		shader.loadInt("LOD", dataManager.segmentationPyramidLevel);

		glPointSize(3.0f);

		for(int i=0; i<(int)depthmaps.depthmaps.size(); i++){
			if(params.getInt("DepthmapSelection") >= 0 && params.getInt("DepthmapSelection") != i){
				continue;
			}
			const auto& depthmap = depthmaps.depthmaps.at(i);
			const auto& pixelData = depthmap.pixelData;
			if(pixelData.ForegroundPixels <= 0){
				continue;
			}
			shader.loadInt("PixelOffset", pixelData.ForegroundPixelsOffset);
			depthmap.foregroundPixelsVAO.bind();
			depthmap.foregroundPixelsVAO.bindAttributes({0});
			glDrawArrays(GL_POINTS, 0, pixelData.ForegroundPixels);
			depthmap.foregroundPixelsVAO.unbindAttributes({0});
			depthmap.foregroundPixelsVAO.unbind();

		}

		shader.stop();
	}

	dataManager.checkErrors();

}

void VisualHull::render(int selectedCameraIndex, const glm::mat4& canvas_transform,
		const VisualHullDepthMaps& depthmaps, bool RemoveDistortion, bool DrawBorder, bool DrawBorderBVH){

	glPointSize(3.0f);
	glLineWidth(4.0f);

	if(params.getBool("RenderPoints")){
		shader.start();
		shader.loadInt("PROJECTION_TYPE", RENDER_PROJECTION_TYPE::PROJECT_ON_2D_CANVAS);
		shader.loadMat4("canvas_transform", canvas_transform);
		shader.loadInt("selectedCamIndex", selectedCameraIndex);
		shader.loadInt("RemoveDistortion", RemoveDistortion);
		shader.loadFloat("frustumsLength", SceneReferenceFrame::getFrustumsLength());
		shader.loadInt("LOD", dataManager.segmentationPyramidLevel);

		for(int i=0; i<(int)depthmaps.depthmaps.size(); i++){
			if(params.getInt("DepthmapSelection") >= 0 && params.getInt("DepthmapSelection") != i){
				continue;
			}
			const auto& depthmap = depthmaps.depthmaps.at(i);
			const auto& pixelData = depthmap.pixelData;
			if(pixelData.ForegroundPixels <= 0){
				continue;
			}
			shader.loadInt("PixelOffset", pixelData.ForegroundPixelsOffset);
			depthmap.foregroundPixelsVAO.bind();
			depthmap.foregroundPixelsVAO.bindAttributes({0});
			glDrawArrays(GL_POINTS, 0, pixelData.ForegroundPixels);
			depthmap.foregroundPixelsVAO.unbindAttributes({0});
			depthmap.foregroundPixelsVAO.unbind();

		}

		shader.stop();
	}

	const auto& depthmap = depthmaps.depthmaps.at(selectedCameraIndex);
	if(depthmap.finished_bvh){
		if(DrawBorder && depthmap.borderData.SegmentCount > 0){
			borderShader.start();
			borderShader.loadMat4("canvas_transform", canvas_transform);
			borderShader.loadInt("selectedCamIndex", selectedCameraIndex);
			borderShader.loadInt("RemoveDistortion", RemoveDistortion);
			borderShader.loadInt("viewpoint", selectedCameraIndex);
			borderShader.loadInt("LOD", dataManager.segmentationPyramidLevel);
			depthmap.borderSegmentsVAO.bind();
			depthmap.borderSegmentsVAO.bindAttributes({0});
			glDrawArrays(GL_POINTS, 0, depthmap.borderData.SegmentCount);
			depthmap.borderSegmentsVAO.unbindAttributes({0});
			depthmap.borderSegmentsVAO.unbind();
			borderShader.stop();
		}

		if(DrawBorderBVH && depthmap.borderData.NodeCount > 0){
			bvhShader.start();
			bvhShader.loadMat4("canvas_transform", canvas_transform);
			bvhShader.loadInt("selectedCamIndex", selectedCameraIndex);
			bvhShader.loadInt("RemoveDistortion", RemoveDistortion);
			bvhShader.loadInt("viewpoint", selectedCameraIndex);
			bvhShader.loadInt("selectedLevel", params.getInt("BVH_level"));
			bvhShader.loadInt("LOD", dataManager.segmentationPyramidLevel);

			depthmap.bvhNodesVAO.bind();
			depthmap.bvhNodesVAO.bindAttributes({0, 1, 2});
			glLineWidth(1.0f);
			glDrawArrays(GL_POINTS, 0, depthmap.borderData.NodeCount);
			depthmap.bvhNodesVAO.unbindAttributes({0, 1, 2});
			depthmap.bvhNodesVAO.unbind();

			bvhShader.stop();
		}
	}

}


float computeUndistortedRadius(const CameraInfo& camData, glm::vec2 uv) {
	float cx = camData.K[2][0];
	float cy = camData.K[2][1];
	float fx = camData.K[0][0];
	float fy = camData.K[1][1];
	// we assume p1 = p2 = 0
	float k1 = camData.distortion.at(0);
	float k2 = camData.distortion.at(1);
	float k3 = camData.distortion.at(4);

	uv.x = (uv.x - cx) / fx;
	uv.y = (uv.y - cy) / fy;

	float rDist = glm::length(uv);

	float r = rDist;
	for(int i=0; i<10; i++){//Newton's method
		float r2 = r*r;
		float f = r * ( 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))  ) - rDist;
		float fprime = 1.0 + r2 * (3.0 * k1 + r2 * (5.0 * k2 + r2 * 7.0 * k3));
		r -= f / fprime;
	}
	return r;
};

std::vector<VisualHull::UniformData> VisualHull::buildUniformsData(const std::vector<CameraInfo> &cameras, const VisualHullDepthMaps& depthmaps, int i) {
	const glm::vec3 camCenter_i = cameras.at(i).center();
	std::vector<UniformData> uniformsData;
	uniformsData.reserve(cameras.size());
	for(int j=0; j<(int)cameras.size(); j++){
		const auto& camData_j = cameras.at(j);

		glm::vec3 center_proj_j = camData_j.R * camCenter_i + camData_j.T;

		if(j==i){
			continue;
		}

        glm::ivec4* activeCameras[4] = {
                &params.getiVec4("DifferentialRendering#activeCameras0"),
                &params.getiVec4("DifferentialRendering#activeCameras1"),
                &params.getiVec4("DifferentialRendering#activeCameras2"),
                &params.getiVec4("DifferentialRendering#activeCameras3")
        };

		if(!isCameraActive(*activeCameras[j / 128], j % 128)){
			continue;
		}

		center_proj_j.x /= center_proj_j.z;
		center_proj_j.y /= center_proj_j.z;

		float w = camData_j.width;
		float h = camData_j.height;
		std::vector<glm::vec2> corners = {glm::vec2(0, 0), glm::vec2(w, 0), glm::vec2(0, h), glm::vec2(w, h)};
		float rMax = 0.0f;
		for(const glm::vec2& c : corners){
			float r = computeUndistortedRadius(camData_j, c);
			rMax = std::max(rMax, r);
		}

		float centerLength = std::hypot(center_proj_j.x, center_proj_j.y);
		float d = centerLength / rMax;

		const auto& borderData = depthmaps.depthmaps.at(j).borderData;
		uniformsData.emplace_back(UniformData{j, d, borderData.NodeOffset, borderData.SegmentOffset});
	}

	//sort the views by increasing radius
	std::sort(uniformsData.begin(), uniformsData.end(), [](const UniformData& a, const UniformData& b){
		return a.centerProjDist < b.centerProjDist;
	});

//	for(const UniformData& p : uniformsData){
//		std::cout <<p.viewIndex <<std::endl;
//	}

	return uniformsData;
}


template<typename T>
void reallocOrClear(TexturePtr& tex, int width, int height, GLenum internalFormat, GLenum format, GLenum dataType, T value){
	if(!tex || tex->getWidth() != width || tex->getHeight() != height || tex->getData().internalFormat != internalFormat){
		tex = std::make_unique<RenderingBase::Texture2D>("", (void*)&value, width, height, internalFormat, format, dataType, true, true);
		tex->makeBindless();
		tex->makeTextureHandleResident(true);
		tex->makeImageHandleResident(true, GL_READ_WRITE);
	}else{
		glClearTexImage(tex->getID(), 0, format, dataType, (void*)&value);
	}
}

/**
 * Computes the visual hull with 2D raytracing.
 * Each foreground pixel will have its own depth value afterwards (or zero if it is not part of the visual hull).
 *
 *
 */
bool VisualHull::raytracingOnBorders(const VisualHullDepthMaps& depthmaps) {

	const int viewpoint = params.getInt("DepthmapSelection");

	auto& q0 = timers.at(0).push_back();
	q0.begin();

	dataManager.prepareSceneUniforms();

	raytracingShader.start();
	raytracingShader.loadInt("MaxIterations", params.getInt("MaxIterations"));
	raytracingShader.loadVec3("reconstructionVolumeMinCorner", dataManager.getReconstructionVolumeMinCorner());
	raytracingShader.loadVec3("reconstructionVolumeMaxCorner", dataManager.getReconstructionVolumeMaxCorner());
	raytracingShader.loadInt("LOD", dataManager.segmentationPyramidLevel);

	dataManager.prepareDebugBlock();
	if(viewpoint != -1){
		raytracingOnBorders(depthmaps, viewpoint);
	}else{
		for(int i=0; i<dataManager.getNbCameras(); i++){
			raytracingOnBorders(depthmaps, i);
		}
	}
	dataManager.checkErrors();

	raytracingShader.stop();

	glMemoryBarrier(GL_ALL_BARRIER_BITS);

	const int negative_one = -1;

	auto& lod = dataManager.imageLODs.at(dataManager.segmentationPyramidLevel);

	lod.TotalDepthTiles = (int)(1.1f * depthmaps.TotalForegroundPixelTiles);
	bool overflow = false;
	do{
		for(int k=0; k <dataManager.getNbCameras(); k++){
			auto& occupancy = lod.cameras[k].occupancy;

			int width = divUp(lod.cameras[k].width, DEPTHMAP_TILE_WIDTH);
			int height = divUp(lod.cameras[k].height, DEPTHMAP_TILE_WIDTH);

			reallocOrClear(occupancy, width, height, GL_R32I, GL_RED_INTEGER, GL_INT, negative_one);
		}
		lod.tileDescriptors2D.storeData(nullptr, lod.TotalDepthTiles, GL_MAP_READ_BIT, true);
		lod.tiles2D.storeData(nullptr, lod.TotalDepthTiles * DEPTHMAP_TILE_SIZE, GL_MAP_READ_BIT, true);
        dataManager.prepareUniformImageHandles();
		dataManager.prepareSceneUniforms();

		const int nbCams = dataManager.getNbCameras();

		RenderingBase::VBO AtomicBlock = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);
		AtomicBlock.storeData(std::vector<uint32_t>(nbCams).data(), sizeof(uint32_t)*nbCams, GL_STATIC_DRAW);
		glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, AtomicBlock.getID());

		writeVisualHullMaskShader.start();
		writeVisualHullMaskShader.loadInt("LOD", dataManager.segmentationPyramidLevel);

		dataManager.prepareDebugBlock();
		for(int i=0; i<nbCams; i++){
			writeVisualHullMaskShader.loadInt("camIndex", i);

			glDispatchCompute(
					divUp(lod.cameras[i].width, DEPTHMAP_TILE_WIDTH),
					divUp(lod.cameras[i].height, DEPTHMAP_TILE_WIDTH), 1);
			glMemoryBarrier(GL_ALL_BARRIER_BITS);
			if(i+1<nbCams){
				glCopyNamedBufferSubData(AtomicBlock.getID(), AtomicBlock.getID(), i*4, (i+1)*4, 4);
			}
		}
		dataManager.checkErrors();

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
		writeVisualHullMaskShader.stop();

		overflow = lod.TotalDepthTiles < counter;
		if(overflow){
			std::cout <<"Overflow: " <<lod.TotalDepthTiles <<" allocated 2D tiles vs " << counter <<" needed. Retrying with bigger buffer." <<std::endl;
		}
		lod.TotalDepthTiles = counter;

		lod.cumulatedDepthTilesPerCameras = std::vector<int>(lod.getNBCameras());
		std::exclusive_scan(lod.depthTilesPerCameras.begin(), lod.depthTilesPerCameras.end(), lod.cumulatedDepthTilesPerCameras.begin(), 0);
		lod.cumulatedDepthTilesPerCameras.push_back(lod.TotalDepthTiles);

	} while(overflow);

	q0.end();

	return lod.TotalDepthTiles == 0;
}

void VisualHull::raytracingOnBorders(const VisualHullDepthMaps& depthmaps, int i) {

	const int GROUP_SIZE = DEPTHMAP_TILE_SIZE;

//	std::cout <<"Raytracing depthmap " <<i <<" onto borders " <<std::endl;

	std::vector<UniformData> uniformsData = buildUniformsData(dataManager.imageLODs.at(dataManager.segmentationPyramidLevel).cameras, depthmaps, i);


//	if(uniformsData.empty()){
//		return;
//	}

	RenderingBase::VBO UniformDataBlock = RenderingBase::VBO(GL_UNIFORM_BUFFER);
	UniformDataBlock.storeData(uniformsData.data(), uniformsData.size()*sizeof(glm::vec4), GL_STATIC_DRAW);

	const auto& pixelData = depthmaps.depthmaps.at(i).pixelData;
	const int pixels = pixelData.ForegroundPixels;
	assert(pixels % GROUP_SIZE == 0);
	const int groups = pixels / GROUP_SIZE;

	raytracingShader.loadInt("ViewCount", (int)uniformsData.size());
	raytracingShader.loadInt("PixelOffset", pixelData.ForegroundPixelsOffset);

	glBindBufferBase(GL_UNIFORM_BUFFER, 1, UniformDataBlock.getID());
	glDispatchCompute(groups, 1, 1);
	glBindBufferBase(GL_UNIFORM_BUFFER, 1, 0);

}

/**
 * Downscale and upscale the visual hull as necessary to establish robust occupancy accross the views.
 * After this, the depthmaps are no longer useful.
 *
 */
bool VisualHull::build2DOccupancyTextures(const VisualHullDepthMaps& depthmaps, const DownScale& downscale){

	auto& q1 = timers.at(1).push_back();
	q1.begin();


	const int negative_one = -1;

	for(int i=dataManager.segmentationPyramidLevel+1; i<dataManager.imagePyramidLevels; i++){
		auto& lod = dataManager.imageLODs.at(i);
		auto& lod_prev = dataManager.imageLODs.at(i-1);
		//Downscale

		for(int k=0; k <dataManager.getNbCameras(); k++){
			auto& occupancy = lod.cameras[k].occupancy;

			int width = divUp(lod.cameras[k].width, DEPTHMAP_TILE_WIDTH);
			int height = divUp(lod.cameras[k].height, DEPTHMAP_TILE_WIDTH);

			reallocOrClear(occupancy, width, height, GL_R32I, GL_RED_INTEGER, GL_INT, negative_one);
		}

        dataManager.prepareUniformImageHandles();

		lod.TotalDepthTiles = (int)(1.5f * lod_prev.TotalDepthTiles / 4);
		bool overflow = false;
		do{
			lod.tileDescriptors2D.storeData(nullptr, lod.TotalDepthTiles, GL_MAP_READ_BIT, true);
			lod.tiles2D.storeData(nullptr, lod.TotalDepthTiles * DEPTHMAP_TILE_SIZE, GL_MAP_READ_BIT, true);
			dataManager.prepareSceneUniforms();

			int n = downscale.downscaleVisualHull(dataManager, i);
			dataManager.checkErrors();

			overflow = lod.TotalDepthTiles < n;

			if(overflow){
				std::cout <<"Overflow: " <<lod.TotalDepthTiles <<" allocated 2D tiles vs " << n <<" needed. Retrying with bigger buffer." <<std::endl;
			}

			lod.TotalDepthTiles = n;
			lod.cumulatedDepthTilesPerCameras = std::vector<int>(lod.getNBCameras());
			std::exclusive_scan(lod.depthTilesPerCameras.begin(), lod.depthTilesPerCameras.end(), lod.cumulatedDepthTilesPerCameras.begin(), 0);
			lod.cumulatedDepthTilesPerCameras.push_back(lod.TotalDepthTiles);

		}while(overflow);

	}

	for(int i=dataManager.segmentationPyramidLevel-1; i>=0; i--){
		auto& lod = dataManager.imageLODs.at(i);
		//Upscale

		for(int k=0; k <dataManager.getNbCameras(); k++){
			auto& occupancy = lod.cameras[k].occupancy;

			int width = divUp(lod.cameras[k].width, DEPTHMAP_TILE_WIDTH);
			int height = divUp(lod.cameras[k].height, DEPTHMAP_TILE_WIDTH);

			reallocOrClear(occupancy, width, height, GL_R32I, GL_RED_INTEGER, GL_INT, negative_one);
		}

		int expectedTiles = 4 * dataManager.imageLODs.at(i+1).TotalDepthTiles;
		lod.tileDescriptors2D.storeData(nullptr, expectedTiles, GL_MAP_READ_BIT, true);
		lod.tiles2D.storeData(nullptr, expectedTiles * DEPTHMAP_TILE_SIZE, GL_MAP_READ_BIT, true);

        dataManager.prepareUniformImageHandles();
		dataManager.prepareSceneUniforms();

		lod.TotalDepthTiles = downscale.upscaleVisualHull(dataManager, i);
		dataManager.checkErrors();

		lod.cumulatedDepthTilesPerCameras = std::vector<int>(lod.getNBCameras());
		std::exclusive_scan(lod.depthTilesPerCameras.begin(), lod.depthTilesPerCameras.end(), lod.cumulatedDepthTilesPerCameras.begin(), 0);
		lod.cumulatedDepthTilesPerCameras.push_back(lod.TotalDepthTiles);
	}

	q1.end();

	return false;
}


