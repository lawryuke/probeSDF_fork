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

#include "Sequence.h"

#include <sstream>
#include <iostream>
#include <numbers>
#include <string>
#include <filesystem>
#include <chrono>
#include <iomanip>

#include "../imgui/imgui.h"
#include "../rendering_base/ModelLoader.h"

#include "../glm/gtc/matrix_transform.hpp"
#include "../glm/gtc/matrix_inverse.hpp"
#include "../glm/gtx/string_cast.hpp"
#include "../glm/gtx/matrix_operation.hpp"

#define GLT_IMPORTS
#include "../GLText/gltext.h"

#include "../IconFontCppHeaders/IconsFontAwesome5.h"
#include "../imgui/progress_bar.h"
#include "SceneReferenceFrame.h"
#include "../stb/stb_image_write.h"
#include "./FileButton.h"
#include "../glm/gtx/euler_angles.hpp"
#include "VolumetricDataLoader.h"
#include <assimp/postprocess.h>

using namespace RenderingBase;

enum ImageDisplayModes {
	NONE = 0,
	ORIGINAL_IMAGE,
	BACKGROUND,
	SEGMENTED_IMAGE,
	DONT_CARE_MASK_EDITION,
    Final_Color,
    Cinf,
    Tinf,
    DLoss_DCinf,
    DLoss_DTinf,
    Envmap_Cinf,
    Envmap_Tinf,
    Envmap_DLoss_DCinf,
    Envmap_DLoss_DTinf,
    Envmap_TotalWeight,
    Envmap_AverageDepth,
    Envmap_DepthVariance,
    Envmap_NormalMap,
    Geometry,
    Background_ShadowMap,
    Background_ShadowMap_Grads,
};


Sequence::Sequence(SequenceInfo sequenceInfo, SharedContext& sharedContext) :
		sequenceInfo(sequenceInfo),
		sharedContext(sharedContext)

{
    dataManager.encodingData.PROJECTION_MODEL = sequenceInfo.projection_model;
	dataManager.imageLODs.at(0).cameras = sequenceInfo.cameras;
    dataManager.schedule.read(sequenceInfo.schedule_file);

	for(int imagePyramidLevel=1; imagePyramidLevel < dataManager.imagePyramidLevels; imagePyramidLevel++){
		//Copy the cameras
		dataManager.imageLODs.at(imagePyramidLevel).cameras = dataManager.imageLODs.at(imagePyramidLevel-1).cameras;
		//Divide the sizes by two
		for(CameraInfo& camInfo : dataManager.imageLODs.at(imagePyramidLevel).cameras){
			const int width = camInfo.width / 2;
			const int height = camInfo.height / 2;
			const float sx = float(width) / camInfo.width;
			const float sy = float(height) / camInfo.height;
			camInfo.K_backup[0][0] *= sx;
			camInfo.K_backup[2][0] *= sx;
			camInfo.K_backup[1][1] *= sy;
			camInfo.K_backup[2][1] *= sy;

			if(camInfo.projection_model == PROJECTION_FOURDVIEW){
				camInfo.distortion_backup[0] *= (float)pow(sx, -2.0);//k1
				camInfo.distortion_backup[1] *= (float)pow(sy, -4.0);//k2
				camInfo.distortion_backup[2] *= sx;//cx_dist
				camInfo.distortion_backup[3] *= sy;//cy_dist
			}

			camInfo.width = width;
			camInfo.height = height;
		}
	}

//	ModelLoader::load(gridFloor, "plane_16.obj", 0, true);

	simpleShader.init_uniforms( { "transform" });
	cameraFrustumsShader.init_uniforms( { "projectionView", "transform",
			"selectedCamera", "SelectedDepthMap", "PROJECTION_TYPE",
			"canvas_transform", "RemoveDistortion", "activeCameras0", "activeCameras1", "activeCameras2", "activeCameras3" });
	quadShader.init_uniforms( { "transform",
			"displayMode", "viewpoint", "CursorNDCPos", "BrushRadius",
			"RemoveDistortion",
			"doNotUseOriginalImage", "mousePos",
			"tile_descriptor_offset", "tile_buffer_offset",
            "SparseMode", "handle_I0", "handle_I1", "handle_I2", "handle_I3", "handle_I4", "handle_I5",
            "handle_bg_shadowmap"
			});

    gt_mesh_shader.init_uniforms({"PROJECTION_TYPE", "projection", "view", "transform", "mousePos",
                                  "canvas_transform", "selectedCamIndex", "RemoveDistortion", "camPos"});

	quad.bind();
	float positions[] = { -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f };
	quad.createFloatAttribute(0, positions, 8, 2, 0, GL_STATIC_DRAW);
	quad.unbind();

	std::vector<glm::vec3> imageBorder;
	imageBorder.push_back(glm::vec3(-1, -1, 0));
	imageBorder.push_back(glm::vec3(-1, 1, 0));
	imageBorder.push_back(glm::vec3(1, 1, 0));
	imageBorder.push_back(glm::vec3(1, -1, 0));

	std::vector<unsigned int> imageBorder_indices = { 0, 1, 1, 2, 2, 3, 3, 0 };

	imageBorderVAO.bind();
	imageBorderVAO.createIndexBuffer(imageBorder_indices.data(),
                                     (int)imageBorder_indices.size());
	imageBorderVAO.createFloatAttribute(0, &imageBorder[0].x,
                                        (int)imageBorder.size() * 3, 3, 0, GL_STATIC_DRAW);
	imageBorderVAO.unbind();

	if(!params.getBool("Window#EXRImages") && !params.getBool("Window#RawImages")){
		IMG_INTERNAL_FORMAT = GL_RGBA8;
		IMG_FORMAT = GL_RGBA;
		IMG_TYPE = GL_UNSIGNED_BYTE;
	}else{
		IMG_INTERNAL_FORMAT = GL_RGBA16F;
		IMG_FORMAT = GL_RGBA;
		IMG_TYPE = GL_HALF_FLOAT;
	}

    if(dataManager.useBackgrounds() || dataManager.useVisualHull()){
        backgrounds = std::make_unique<Backgrounds>(dataManager);
        backgrounds->setNbCameras(sequenceInfo.nbCameras, sequenceInfo.hasSilhouettes);
        if(params.getBool("Window#AutoLoadBackgrounds") && dataManager.useBackgrounds()){
            loadBackgrounds(backgrounds->getBackgroundsDir());
        }
    }

	depthmaps.init();

	params.getInt("SelectedLOD") = 0;
	params.getBool("doNotUseOriginalImage") = false;

	prepareCameras();

	const vec3 minCorner = dataManager.getReconstructionVolumeMinCorner();
	const vec3 maxCorner = dataManager.getReconstructionVolumeMaxCorner();
	const float voxelSize = dataManager.getReconstructionVoxelSize();
	grid.init(minCorner, maxCorner - minCorner, voxelSize*0.001f);

	vec4 zero = vec4(0);
	cursor_buffer.storeData(&zero, sizeof(vec4), GL_STATIC_DRAW);

    glFinish();

    dataManager.prepareUniformImageHandles();

    if(sequenceInfo.numSpots > 0){
        dataManager.SpotsBuffer = std::make_unique<BindlessBuffer<vec4>>();
        std::vector<vec4> spots;
        spots.reserve(sequenceInfo.numSpots);
        for(int i=0; i<dataManager.getNbCameras(); i++){
            spots.insert(spots.end(), sequenceInfo.cameras[i].spots.begin(), sequenceInfo.cameras[i].spots.end());
        }
        dataManager.SpotsBuffer->storeData(spots.data(), sequenceInfo.numSpots, GL_MAP_READ_BIT, true);
    }
}

Sequence::~Sequence() {
	params.getBool("FullAuto") = false;
}

void Sequence::buildImagePyramid(){

	const bool raw = params.getBool("Window#RawImages");

	const auto downscale_all = [this, raw](const auto& img_getter){
		for(int i=0; i<dataManager.getNbCameras(); i++){
			TexturePtr& base = img_getter(dataManager.imageLODs.at(0).cameras.at(i));
			if(!base){
				continue;
			}

			GLenum IMG_INTERNAL_FORMAT = base->getData().internalFormat;
			GLenum IMG_FORMAT = base->getData().format;
			GLenum IMG_TYPE = base->getData().type;

			for(int imagePyramidLevel=1; imagePyramidLevel < dataManager.imagePyramidLevels; imagePyramidLevel++){
				TexturePtr& img = img_getter(dataManager.imageLODs.at(imagePyramidLevel-1).cameras.at(i));
				TexturePtr& next = img_getter(dataManager.imageLODs.at(imagePyramidLevel).cameras.at(i));
				next = std::make_unique<RenderingBase::Texture2D>("", nullptr,
						img->getWidth()/2, img->getHeight()/2,
						IMG_INTERNAL_FORMAT, IMG_FORMAT, IMG_TYPE, false, true);
				next->setFilter(GL_LINEAR, GL_LINEAR);
				next->makeBindless();
				next->makeTextureHandleResident(true);
				next->makeImageHandleResident(true, GL_READ_WRITE);
				downscale.apply(img, next, raw && imagePyramidLevel==1);
			}
		}
	};

	downscale_all([](CameraInfo& c) -> TexturePtr& {return c.texture;});

    dataManager.prepareUniformImageHandles();
}

void Sequence::prepareVolume(){
	int selectedCameraIndex = params.getInt("SelectedCamera");
	int selectedTimeStamp = params.getInt("SelectedTimestamp");

	if(params.getBool("Window#SpareVRAM") || !dataManager.imageLODs.at(0).cameras.at(0).texture){
        bool allocatedTexture = false;
		asyncTexLoader.syncReloadFrame(selectedTimeStamp, allocatedTexture);
        if(allocatedTexture) dataManager.prepareUniformImageHandles();
	}

	auto begin = std::chrono::steady_clock::now();

	differentialRendering.reset();
    differentialRendering.startTimer();

	dataManager.resetCurrentLOD();
	params.getInt("Sequence#SelectedLOD") = dataManager.getCurrentLOD();

	buildImagePyramid();

    dataManager.camera_metrics.storeData(nullptr, dataManager.getNbCameras(), GL_MAP_READ_BIT, true, true);

	bool overflow = false;

    if(dataManager.useVisualHull()){
        if(!overflow)
            overflow |= backgrounds->applySegmentation(depthmaps, -1);

        if(!overflow)
            overflow |= visualHull.raytracingOnBorders(depthmaps);

        if(!overflow)
            overflow |= visualHull.build2DOccupancyTextures(depthmaps, downscale);

    }

	if(!overflow)
		overflow |= reconstructionVolume.build(grid, differentialRendering.getPrepareCudaData());

    if(params.getBool("Window#SpareVRAM")){
        // delete the background images ?

        // delete the training images
        for(int i=0; i<dataManager.imagePyramidLevels; i++){
            for(int j=0; j<dataManager.getNbCameras(); j++){
                auto& tex = dataManager.imageLODs.at(i).cameras.at(j).texture;
                tex->makeTextureHandleResident(false);
                tex->makeImageHandleResident(false, 0);
                tex.reset(nullptr);
            }
        }
    }

	if(!overflow){
		differentialRendering.DisplayedGridLevel = grid.DisplayedGridLevel;
        differentialRendering.convolve_grid(true);
        differentialRendering.prepareNormals();
        bool DynamicVoxelAllocation=false;
        differentialRendering.updateSparseGrid(true, DynamicVoxelAllocation);
        dataManager.sparseGridData.readSparseGridInfo();// Read the number of remaining leaves in the octree
        if(dataManager.useEnvmap()){
            differentialRendering.initEnvmapLerpMasks();
            dataManager.envmapData->readSparseGridInfo();
        }
		reconstructionVolume.extractMesh();

        if(dataManager.useBackgrounds() && dataManager.trainBackgroundShadowMaps()){
            differentialRendering.allocateBackgroundShadowMaps(true);
        }
	}
	differentialRendering.setFinished(false);

	if(!overflow)
		overflow |= differentialRendering.initBuffers();

	glFlush();
	glFinish();
	auto end = std::chrono::steady_clock::now();
	volumePreparationTime = (float)std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();
	differentialRendering.resetElapsedTime();
}

void Sequence::exportData(){
	int selectedTimeStamp = params.getInt("SelectedTimestamp");

    const auto folder = std::filesystem::path(params.getString("Window#SceneConfigFile")).parent_path();

    std::string exportDir = params.getString("Window#ExportDir");
    if(std::filesystem::path(exportDir).is_relative()){
        exportDir = folder.string() + "/" + exportDir;
    }

	std::stringstream path;
	path <<exportDir;
	path <<"/LOD" <<std::to_string(dataManager.getCurrentLOD());

	std::filesystem::create_directories(path.str());
    std::string meshPath = path.str() + "/mesh_" + std::to_string(selectedTimeStamp);

    if(params.getBool("Window#ExportMeshes")){
        std::function<void()> f = reconstructionVolume.exportMeshTo(meshPath, exportFileFormat);
        imageLoader.exec(std::move(f));
    }
	if(params.getBool("Window#ExportVolumetricData")){
		std::string binPath = path.str() + "/vol_" + std::to_string(selectedTimeStamp) + ".zip";
        VolumetricDataLoader::exportVolumetricData(imageLoader, dataManager,
				grid, binPath, sequenceInfo.beginId, sequenceInfo.endId, selectedTimeStamp);
	}
    if(params.getBool("Window#ExportRenders")){
        differentialRendering.renderAllViewpoints(imageLoader, path.str(), selectedTimeStamp);
        differentialRendering.exportColorCorrection(path.str() + "/color_correction.txt");
    }
}


void Sequence::updateUI(RenderingBase::Camera &camera) {

    const auto& shortcut = [&camera](int key, auto action){
        static std::unordered_map<int, int> prev_state;
        int new_state = glfwGetKey(camera.getWindow(), key);
        if(new_state == GLFW_PRESS && prev_state[key] == GLFW_RELEASE){
            action();
        }
        prev_state[key] = new_state;
    };


	int &selectedTimeStamp = params.getInt("SelectedTimestamp");
	int &selectedCameraIndex = params.getInt("SelectedCamera");

	// Arrow buttons with Repeater
	const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;
	ImGui::PushButtonRepeat(true);
	if (ImGui::ArrowButton("##timestampleft", ImGuiDir_Left)) {
		selectedTimeStamp--;
	}
	ImGui::SameLine(0.0f, spacing);
	if (ImGui::ArrowButton("##timestampright", ImGuiDir_Right)) {
		selectedTimeStamp++;
	}
	ImGui::PopButtonRepeat();
	ImGui::SameLine();
	ImGui::SliderInt("Selected timestamp", &selectedTimeStamp, sequenceInfo.beginId, sequenceInfo.endId);

	if (selectedTimeStamp > sequenceInfo.endId) {
		selectedTimeStamp = sequenceInfo.beginId;
	}
	if (selectedTimeStamp < sequenceInfo.beginId) {
		selectedTimeStamp = sequenceInfo.endId;
	}

	ImGui::PushButtonRepeat(true);
	if (ImGui::ArrowButton("##selected_camera_left", ImGuiDir_Left)) {
		selectedCameraIndex--;
	}
	ImGui::SameLine(0.0f, spacing);
	if (ImGui::ArrowButton("##selected_camera_right", ImGuiDir_Right)) {
		selectedCameraIndex++;
	}
	ImGui::PopButtonRepeat();
	ImGui::SameLine();
	ImGui::SliderInt("Selected camera", &selectedCameraIndex, 0, sequenceInfo.nbCameras - 1);

	if (glfwGetKey(camera.getWindow(), GLFW_KEY_LEFT) == GLFW_RELEASE) {
		selectedCameraIndex--;
	}
	if (glfwGetKey(camera.getWindow(), GLFW_KEY_RIGHT) == GLFW_RELEASE) {
		selectedCameraIndex++;
	}

	if (selectedCameraIndex > sequenceInfo.nbCameras - 1) {
		selectedCameraIndex = 0;
	}
	if (selectedCameraIndex < 0) {
		selectedCameraIndex = sequenceInfo.nbCameras - 1;
	}

	ImGui::SliderInt("Image level of detail", &params.getInt("SelectedLOD"), 0, dataManager.imagePyramidLevels-1, "%d", ImGuiSliderFlags_AlwaysClamp);
	if(params.getInt("SelectedLOD") < 0){
		params.getInt("SelectedLOD") = 0;
	}
	if(params.getInt("SelectedLOD") > dataManager.imagePyramidLevels-1){
		params.getInt("SelectedLOD") = dataManager.imagePyramidLevels-1;
	}


	ImGui::Checkbox("Take selected camera viewpoint",
			&params.getBool("TakeSelectedCameraVewpoint"));
	ImGui::Checkbox("Remove distortion",
			&params.getBool("RemoveDistortion"));

//	ImGui::Checkbox("doNotUseOriginalImages", &params.getBool("doNotUseOriginalImage"));

	if (params.getBool("TakeSelectedCameraVewpoint")) {
		ImGui::Checkbox("Draw border", &params.getBool("DrawBorder"));
		ImGui::Checkbox("Draw border BVH", &params.getBool("DrawBorderBVH"));
	}
	const char *modes[] = {
			"None",
			"Original image",
			"Background",
			"Segmented image",
			"Don't care mask edition",
			"Final_Color",
			"Cinf",
			"Tinf",
            "DLoss_DCinf",
            "DLoss_DTinf",
            "Envmap_Cinf",
            "Envmap_Tinf",
            "Envmap_DLoss_DCinf",
            "Envmap_DLoss_DTinf",
            "Envmap_TotalWeight",
            "Envmap_AverageDepth",
            "Envmap_DepthVariance",
            "Envmap_NormalMap",
			"Geometry",
            "Background Shadowmap",
            "Background Shadowmap Grads",
		};
	const int L = sizeof(modes)/sizeof(modes[0]);
	ImGui::Combo("Display Mode", &params.getInt("ImageDisplayMode"), modes, L, L);

    if(!camera.IsWindowHovered()){
        if (glfwGetKey(camera.getWindow(), GLFW_KEY_1) == GLFW_PRESS) {
            params.getInt("ImageDisplayMode") = ImageDisplayModes::NONE;
        }
        if (glfwGetKey(camera.getWindow(), GLFW_KEY_2) == GLFW_PRESS) {
            params.getInt("ImageDisplayMode") = ImageDisplayModes::ORIGINAL_IMAGE;
        }
        if (glfwGetKey(camera.getWindow(), GLFW_KEY_3) == GLFW_PRESS) {
            params.getInt("ImageDisplayMode") = ImageDisplayModes::BACKGROUND;
        }
        if (glfwGetKey(camera.getWindow(), GLFW_KEY_4) == GLFW_PRESS) {
            params.getInt("ImageDisplayMode") = ImageDisplayModes::SEGMENTED_IMAGE;
        }
        if (glfwGetKey(camera.getWindow(), GLFW_KEY_5) == GLFW_PRESS) {
            params.getInt("ImageDisplayMode") = ImageDisplayModes::Final_Color;
        }
        if (glfwGetKey(camera.getWindow(), GLFW_KEY_6) == GLFW_PRESS) {
            params.getInt("ImageDisplayMode") = ImageDisplayModes::Cinf;
        }
        if (glfwGetKey(camera.getWindow(), GLFW_KEY_7) == GLFW_PRESS) {
            params.getInt("ImageDisplayMode") = ImageDisplayModes::Tinf;
        }
        if (glfwGetKey(camera.getWindow(), GLFW_KEY_8) == GLFW_PRESS) {
            params.getInt("ImageDisplayMode") = ImageDisplayModes::DLoss_DCinf;
        }
        if (glfwGetKey(camera.getWindow(), GLFW_KEY_9) == GLFW_PRESS) {
            params.getInt("ImageDisplayMode") = ImageDisplayModes::DLoss_DTinf;
        }
        if (glfwGetKey(camera.getWindow(), GLFW_KEY_0) == GLFW_PRESS) {
            params.getInt("ImageDisplayMode") = ImageDisplayModes::Geometry;
        }

    }

	if (params.getInt("ImageDisplayMode") == ImageDisplayModes::DONT_CARE_MASK_EDITION) {
		ImGui::SliderFloat("BrushRadius", &params.getFloat("BrushRadius"), 0.0f,
				1.0f, "%.3f");
	}

	ImVec2 buttonSize = ImVec2(ImGui::GetContentRegionAvailWidth(),
			ImGui::GetTextLineHeight() * 1.5f);

	bool& FullAuto = params.getBool("FullAuto");
	static bool preloadingNextFrame = false;

	//camera.setVsync(!started);
	if(!FullAuto){
		preloadingNextFrame = false;
	}

	ImGui::Separator();
	ImGuiTabBarFlags tab_bar_flags = ImGuiTabBarFlags_None;
	static bool overflow;
	overflow = false;
	if (ImGui::BeginTabBar("MyTabBar", tab_bar_flags)) {
		if (ImGui::BeginTabItem("General")) {
			bool readyToCompute = (!backgrounds || backgrounds->Loaded()) && asyncTexLoader.isFrameComplete(selectedTimeStamp);
			if(overflow){
				started = false;
			}

			if(ImGui::Checkbox("Fully automatic mode", &FullAuto)){
				if(!FullAuto){
					started = false;
				}
				glfwSwapInterval(!FullAuto);
			}

			ImGui::Checkbox("Render mesh alone", &params.getBool("RenderMeshAlone"));
            ImGui::SameLine();

			if(params.getBool("RenderMeshAlone")){
				ImGui::SameLine();
				ImGui::Checkbox("Side by side views", &params.getBool("SideBySideViews"));
			}

			ImGui::Checkbox("No Interface", &NoInterface);
			ImGui::SameLine();
			ImGui::Checkbox("No Frustum Lines", &NoFrustumLines);
            ImGui::SameLine();
            ImGui::Checkbox("No Camera IDs", &NoCameraIDs);


            ImGui::Checkbox("Export meshes", &params.getBool("Window#ExportMeshes"));
            ImGui::SameLine();
            ImGui::Checkbox("Export Volumetric Data", &params.getBool("Window#ExportVolumetricData"));
            ImGui::SameLine();
            ImGui::Checkbox("Export Renders", &params.getBool("Window#ExportRenders"));



            if(!FullAuto){

				const bool frameComplete = asyncTexLoader.isFrameComplete(selectedTimeStamp);
				ImGui::BeginDisabled(!frameComplete);
				if(ImGui::Button("Prepare volume", buttonSize)) {
					prepareVolume();
				}

				if(!started && ImGui::Button("Optimize", buttonSize)){
					glfwSwapInterval(0);
					started = true;
                    differentialRendering.startTimer();
				}
				ImGui::EndDisabled();
				if(started && ImGui::Button("Stop", buttonSize)){
                    differentialRendering.stopTimer();
					glfwSwapInterval(1);
					started = false;
				}

			}else if(readyToCompute && !started){
				prepareVolume();
				preloadingNextFrame = true;
				started = true;
			}

			if(dataManager.getTotalIterations() > 0){
				ImGui::ProgressBar(getProgress(), buttonSize, 0);
			}

			if(started){
				if(dataManager.sparseGridData.getAllocatedVoxelBlocks() > 0){
                    // only extract the mesh if it is visible
                    bool marchingCubes = params.getBool("ReconstructionVolume#RenderMesh");
					differentialRendering.step(&camera, grid, reconstructionVolume, true, [this](){
                        exportData();
					}, marchingCubes);
				}

				if(dataManager.sparseGridData.getAllocatedVoxelBlocks() == 0 || differentialRendering.hasFinished()){
					started = false;
					if(FullAuto){
						if(params.getBool("Window#AutoQuit")){
							params.getBool("Window#ShouldQuit") = true;
						}

						preloadingNextFrame = false;
						selectedTimeStamp++;
						if(selectedTimeStamp > sequenceInfo.endId){
							selectedTimeStamp = sequenceInfo.beginId;
							FullAuto = false;
							glfwSwapInterval(1);
						}
					}else{
						glfwSwapInterval(1);
					}
				}
			}

			ImGui::Separator();

			if(backgrounds){
				overflow |= backgrounds->displayStatusMsg();
			}
			overflow |= visualHull.displayStatusMsg();
			overflow |= reconstructionVolume.displayStatusMsg(&grid);
			overflow |= differentialRendering.displayStatusMsg(grid, reconstructionVolume);
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "Volume preparation time: %.3f s, Optimization time: %.2f s",
					volumePreparationTime*1.0E-3f, differentialRendering.getElapsedTime());

            ground_truth_mesh_gui(camera);

			ImGui::EndTabItem();
		}
		if (backgrounds && ImGui::BeginTabItem("Segmentation")) {
			bool generateBackgrounds, loadBackgrounds;
			bool updateRequired = backgrounds->updateGUI(camera, generateBackgrounds, loadBackgrounds);

			if (generateBackgrounds)
				this->generateBackgrounds(backgrounds->getBackgroundsDir());
			if (loadBackgrounds)
				this->loadBackgrounds(backgrounds->getBackgroundsDir());
			if (updateRequired) {
				buildImagePyramid();
				backgrounds->applySegmentation(depthmaps, -1);
			}
			ImGui::EndTabItem();
		}
		if (backgrounds && ImGui::BeginTabItem("Visual hull")) {
			visualHull.updateGUI(camera, *backgrounds, depthmaps, downscale, selectedCameraIndex);
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Reconstruction volume")) {
			reconstructionVolume.updateGUI(&grid);
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Sparse Grid")) {
			grid.updateGUI();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Differential Rendering")) {
			differentialRendering.updateGUI(camera, grid, reconstructionVolume, sharedContext);
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Inspect data")) {
			inspection.updateGUI(dataManager);
			ImGui::EndTabItem();
		}
        if(ImGui::BeginTabItem("HyperParameters")){
            dataManager.schedule.updateUI();
            ImGui::EndTabItem();
        }
//		if (ImGui::BeginTabItem("MeshSequence")) {
//			meshSequence.updateGUI([this](std::function<void()>&& f){
//				imageLoader.exec(std::move(f));
//			}, sequenceInfo.beginId, sequenceInfo.endId);
//			ImGui::EndTabItem();
//		}
//		if(ImGui::BeginTabItem("Evaluate")){
//			eval.updateGUIs(camera, backgrounds, sparseGrid, differentialRendering, imageLoader);
//			ImGui::EndTabItem();
//		}

		ImGui::EndTabBar();
	}

	reconstructionVolume.showPlaneCutWindow();
    reconstructionVolume.showEnvmapPlaneCutWindow();
	differentialRendering.renderVolumeGUI();

	std::vector<int> timestamps;
	timestamps.reserve(multiViewPrefetchCount);
	for (int i = -1; i <= multiViewPrefetchCount; i++) {
		int t = selectedTimeStamp + i;
		if(t > sequenceInfo.endId || t < sequenceInfo.beginId){
			continue;
		}
		timestamps.push_back(t);
	}

	if(preloadingNextFrame && selectedTimeStamp < sequenceInfo.endId){
		const bool allocatedTexture = asyncTexLoader.update(timestamps, selectedTimeStamp + 1,
				sequenceInfo.nbCameras, sequenceInfo.sequenceDir,
				sequenceInfo.silhouettesDir, sequenceInfo.hasSilhouettes, sequenceInfo.hasMasks, dataManager.getBaseBackgroundColor());
		params.getBool("doNotUseOriginalImage") = true;
        if(allocatedTexture) dataManager.prepareUniformImageHandles();
	}else{
        const bool allocatedTexture = asyncTexLoader.update(timestamps, selectedTimeStamp,
				sequenceInfo.nbCameras, sequenceInfo.sequenceDir,
				sequenceInfo.silhouettesDir, sequenceInfo.hasSilhouettes, sequenceInfo.hasMasks, dataManager.getBaseBackgroundColor());
//		params.getBool("doNotUseOriginalImage") = false;
        if(allocatedTexture) dataManager.prepareUniformImageHandles();
	}


    if(!camera.IsWindowHovered()){
        //color control
        shortcut(GLFW_KEY_C, [this](){
            params.getBool("ReconstructionVolume#useColors") = !params.getBool("ReconstructionVolume#useColors");
        });

        //volumetric rendering control
        shortcut(GLFW_KEY_V, [this](){
            differentialRendering.DebugVolumeRendering = !differentialRendering.DebugVolumeRendering;
        });

        //plane cut control
        shortcut(GLFW_KEY_P, [this](){
            reconstructionVolume.IsPlaneCutActive = !reconstructionVolume.IsPlaneCutActive;
        });

        //envmap plane cut control
        shortcut(GLFW_KEY_M, [this](){
            reconstructionVolume.IsEnvmapPlaneCutActive = !reconstructionVolume.IsEnvmapPlaneCutActive;
        });

        //rotation control
        shortcut(GLFW_KEY_R, [&camera](){
            camera.setRotateCam(!camera.isRotateCam());
        });

        // cone movement control
        shortcut(GLFW_KEY_E, [&camera](){
            camera.setConeMovement(!camera.isConeMovement());
        });

        //start optimization
        shortcut(GLFW_KEY_O, [this](){
            started = !started;
            glfwSwapInterval(!started);
        });

        //window control
        shortcut(GLFW_KEY_H, [this](){
            float visible = params.getBool("GUIs#MainWindowOpened") = !params.getBool("GUIs#MainWindowOpened");
            NoInterface = !visible;
            NoFrustumLines = !visible;
            NoCameraIDs = !visible;
        });
    }

}

void Sequence::ground_truth_mesh_gui(RenderingBase::Camera &camera) {
    const int selectedCameraIndex = params.getInt("SelectedCamera");

    if(ImGui::TreeNode("ground truth mesh")){
        if(FileButton::fileButton(params, " Ground truth mesh", "ChooseGTMesh", ".txt", "GTMesh")){
            std::cout <<"Selected Mesh:" <<params.getString("GTMesh") <<std::endl;
        }
        if(!gt_mesh && ImGui::Button("Load Mesh")){
            gt_mesh = std::make_unique<RenderingBase::VAO>();
            ModelLoader::load(*gt_mesh, params.getString("GTMesh"), aiProcess_GenNormals,
                              false, "", nullptr);
        }
        if(gt_mesh && ImGui::Button("Delete Mesh")){
            gt_mesh.reset(nullptr);
        }
        ImGui::Checkbox("Hide mesh", &hideGTMesh);

        ImGui::Text("Press SPACE to add 2D keypoint");

        static int currentKeyPoint = 0;
        static std::vector<vec3> keypoints(9);
        static int key_state = 0;

        int new_key_state = glfwGetKey(camera.getWindow(), GLFW_KEY_SPACE);

        ImGui::SliderInt("Current Keypoint", &currentKeyPoint, 0, 8);

        for(int i=0; i<9; i++){
            const auto col = i == currentKeyPoint ? ImVec4(1, 0, 1, 1) : ImVec4(1, 1, 1, 1);
            if(i % 3 == 0){
                ImGui::TextColored(col, "3d keypoint n°%d, x = %.3f y = %.3f z = %.3f", i/3, keypoints[i].x, keypoints[i].y, keypoints[i].z);
            }else{
                ImGui::TextColored(col, "2d keypoint n°%d, Cam = %d, x = %.1f y = %.1f ", i % 3, int(keypoints[i].z), keypoints[i].x, keypoints[i].y);
            }
        }

        ImGui::Text("gt_mesh_cursor3d: x = %.3f y = %.3f z = %.3f w = %.3f", gt_mesh_cursor3d.x, gt_mesh_cursor3d.y, gt_mesh_cursor3d.z, gt_mesh_cursor3d.w);

        if(!new_key_state && key_state){
            if(currentKeyPoint % 3 == 0){
                // 3d keypoint
                keypoints[currentKeyPoint] = gt_mesh_cursor3d;
            }else{
                // 2d keypoint
                keypoints[currentKeyPoint] = vec3(selectedPixelf, selectedCameraIndex);
            }
            currentKeyPoint = (currentKeyPoint + 1) % 9;
        }
        key_state = new_key_state;

        if(ImGui::Button("Compute Transform")){
            computeGTMeshTransform(keypoints);
        }
        ImGui::SameLine();
        if(ImGui::Button("Reset Transform")){
            gt_mesh_rotation = mat3(1.0f);
            gt_mesh_translation = vec3(0.0f);
            gt_mesh_scale = 1.0f;
        }

        ImGui::TreePop();
    }
}

void Sequence::generateBackgrounds(const std::string &backgroundsDir) {
	backgrounds->computeFromSequence(backgroundsDir, sequenceInfo.sequenceDir,
			imageLoader, downscale);
}

void Sequence::loadBackgrounds(const std::string &backgroundsDir) {
	backgrounds->loadFromFile(backgroundsDir, imageLoader, downscale);
}

void Sequence::render(Camera &camera) {
	glEnable(GL_DEPTH_TEST);
	bool &takeSelectedCameraViewpoint = params.getBool(
			"TakeSelectedCameraVewpoint");
	int& selectedCameraIndex = params.getInt("SelectedCamera");
	const int selectedLOD = params.getInt("SelectedLOD");

	dataManager.prepareSceneUniforms();
	dataManager.prepareDebugBlock();

	prepareCameras();

	camera.setMovementsEnabled(!takeSelectedCameraViewpoint);

	if (!takeSelectedCameraViewpoint) {
//		renderGridFloor(camera);

        if(gt_mesh){
            renderGTMesh(PROJECT_ON_3D_CANVAS, camera, mat4(1.0f), selectedCameraIndex, params.getBool("RemoveDistortion"));
        }

        if(reconstructionVolume.shouldExtractVertexColors()){
            differentialRendering.extractMeshVertexColors();
        }

        reconstructionVolume.render(
                selectedCameraIndex,
                camera,
                params.getBool("RenderMeshAlone"),
                params.getBool("SideBySideViews"),
                NoInterface);

        grid.drawBoxes(camera);

        differentialRendering.renderDDA(camera);

		if(!params.getBool("RenderMeshAlone")){
			visualHull.render(camera, depthmaps);

			if(!NoFrustumLines){
				renderCameraFrustums(camera);
			}

			const auto &make_transform = [&](const CameraInfo &camData) {
				glm::mat4 transform = glm::mat4(1.0f);

				const auto &K = camData.K;
				const auto &R = camData.R;
				const auto &T = camData.T;

				glm::mat3 KRinv = glm::inverse(K * R);

				glm::vec3 t = KRinv
						* (glm::vec3(0, 0, SceneReferenceFrame::getFrustumsLength()) - K * T);
				transform = glm::mat4(KRinv * SceneReferenceFrame::getFrustumsLength());
				transform[3] = glm::vec4(t, 1.0f);

				glm::mat4 toPixelCoords = glm::mat4(1.0f);
				toPixelCoords[0][0] = camData.width * 0.5f;
				toPixelCoords[1][1] = -camData.height * 0.5f;
				toPixelCoords[3][0] = camData.width * 0.5f;
				toPixelCoords[3][1] = camData.height * 0.5f;
				transform *= toPixelCoords;
				return camera.getProjectionViewMatrix() * transform;
			};


			std::vector<glm::mat4> transforms;
			transforms.reserve(sequenceInfo.nbCameras);
			for (int i = 0; i < sequenceInfo.nbCameras; i++) {
				const auto &camData = dataManager.imageLODs.at(0).cameras.at(i);
				glm::mat4 transform = make_transform(camData);
				transforms.push_back(transform);
			}
			drawImages(transforms, -1, camera.getMouseCoords());

			if(!NoCameraIDs){
				drawCameraIDs(camera);
			}

		}

        int closestCam = -1;
        float bestCamDot = -1;
        for(int i=0; i<dataManager.getNbCameras(); i++){
            float d = dot(dataManager.imageLODs[0].cameras[i].getCamRay(), camera.getCameraDir());
            if(d > bestCamDot){
                closestCam = i;
                bestCamDot = d;
            }
        }
        selectedCameraIndex = closestCam;
        differentialRendering.renderVolume(camera, closestCam);

	} else {
		static float zoom = 1.0f;
		static glm::vec2 translation = glm::vec2(0, 0);

		float width = camera.getWindowSize().x;
		float height = camera.getWindowSize().y;

		if (!camera.is_ctrl_pressed()) {
			zoom = std::min(
					std::max(zoom * (1.0f + 0.15f * camera.getScroll()), 0.25f),
					400.0f);
			if (camera.is_rmb_pressed() && !camera.isGUIHovered()) {
				glm::vec2 T = (camera.getMouseNDC() - camera.getMouseNDCPrev())
						/ zoom;

				translation += T;
			}
		}
		const auto &camData = dataManager.imageLODs.at(0).cameras.at(selectedCameraIndex);
		const auto &images_size = glm::vec2(camData.width, camData.height);

		float r0 = images_size.y / images_size.x;
		float r1 = height / width;
		float x = r0 / r1;

		glm::mat4 canvas_transform = glm::mat4(1.0);
		canvas_transform = glm::translate(canvas_transform,
				glm::vec3(translation.x * zoom, translation.y * zoom, 0));
		canvas_transform = glm::scale(canvas_transform,
				glm::vec3(std::min(1.0f, 1.0f / x) * zoom,
						std::min(1.0f, x) * zoom, 1.0));

		glm::mat4 canvas_inverse = glm::inverse(canvas_transform);

		glm::vec2 &CursorNDCPos = params.getVec2("CursorNDCPos");
		CursorNDCPos.x = canvas_inverse[0][0] * camera.getMouseNDC().x
				+ canvas_inverse[3][0];
		CursorNDCPos.y = canvas_inverse[1][1] * camera.getMouseNDC().y
				+ canvas_inverse[3][1];

		drawImages( { canvas_transform }, selectedCameraIndex, camera.getMouseCoords());
		glDisable(GL_DEPTH_TEST);

		differentialRendering.renderVolume(selectedCameraIndex, canvas_transform, params.getBool("RemoveDistortion"), camera.getMouseNDC());
		grid.drawBoxes(selectedCameraIndex, canvas_transform, params.getBool("RemoveDistortion"));

		glDisable(GL_DEPTH_TEST);

		drawImageBorder(canvas_transform);

		glDisable(GL_DEPTH_TEST);

        if(reconstructionVolume.shouldExtractVertexColors()){
            differentialRendering.extractMeshVertexColors();
        }


        if(gt_mesh){
            renderGTMesh(PROJECT_ON_2D_CANVAS, camera, canvas_transform, selectedCameraIndex, params.getBool("RemoveDistortion"));
        }

		reconstructionVolume.render(selectedCameraIndex,
				canvas_transform,
				params.getBool("RemoveDistortion"),
				params.getInt("ImageDisplayMode") == ImageDisplayModes::Geometry,
				params.getBool("RenderMeshAlone") || NoInterface);

		visualHull.render(selectedCameraIndex, canvas_transform,
				depthmaps, params.getBool("RemoveDistortion"), params.getBool("DrawBorder"), params.getBool("DrawBorderBVH"));



		if(!params.getBool("RenderMeshAlone")){
			if(!NoFrustumLines){
				renderCameraFrustums2D(canvas_transform);
			}
            if(!NoCameraIDs){
                drawCameraIDs2D(camera, canvas_transform, selectedCameraIndex);
            }
            drawMousePixelCoords(camera, canvas_transform);
		}

		glEnable(GL_DEPTH_TEST);

		const int mode = params.getInt("ImageDisplayMode");
		if (backgrounds && mode == ImageDisplayModes::DONT_CARE_MASK_EDITION) {
			float &brushRadius = params.getFloat("BrushRadius");
			if (camera.is_ctrl_pressed()) {
				brushRadius = std::min(
						std::max(
								brushRadius
										* (1.0f + 0.15f * camera.getScroll()),
								0.001f), 1.0f);
				if (camera.is_lmb_pressed()) {
					backgrounds->editMask(selectedCameraIndex, CursorNDCPos,
							brushRadius, camera.is_shift_pressed());
				}
			}
		}
	}

	if(!NoInterface){
		drawCornerText(camera);
	}

	inspection.render(dataManager, camera, selectedCameraIndex);

	if(glfwGetKey(camera.getWindow(), GLFW_KEY_F2) == GLFW_PRESS){
		//take a screenshot
		auto time = std::time(nullptr);
		std::stringstream ss;
		ss << std::put_time(std::localtime(&time), "%Y-%m-%d_%H-%M-%S"); // ISO 8601 without timezone information.
		auto s = ss.str();
		std::replace(s.begin(), s.end(), ':', '-');

		std::string path = "/tmp/" + ss.str() + ".png";
		screenShot(camera, path);
	}
}

void Sequence::renderGridFloor(Camera &camera) {

	simpleShader.start();
	simpleShader.loadMat4("transform", camera.getProjectionViewMatrix());

	gridFloor.bind();
	gridFloor.bindAttribute(0);

	glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
	glDrawElements(GL_TRIANGLES, gridFloor.getIndexCount(), GL_UNSIGNED_INT, 0);
	glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

	gridFloor.unbindAttribute(0);
	gridFloor.unbind();

	simpleShader.stop();
}

void Sequence::renderCameraFrustums(Camera &camera) {
	cameraFrustumsShader.start();
	cameraFrustumsShader.loadMat4("projectionView",
			camera.getProjectionViewMatrix());
	cameraFrustumsShader.loadMat4("transform", glm::mat4(1.0));
	cameraFrustumsShader.loadInt("selectedCamera", params.getInt("SelectedCamera"));
	int DepthMapSelection = params.getInt("PointCloud#DepthmapSelection");
	cameraFrustumsShader.loadInt("SelectedDepthMap", DepthMapSelection);
	cameraFrustumsShader.loadInt("PROJECTION_TYPE", 1); //PROJECTION_TYPE == PROJECT_ON_3D_CANVAS
    cameraFrustumsShader.loadiVec4("activeCameras0", differentialRendering.getActiveCameras(0));
    cameraFrustumsShader.loadiVec4("activeCameras1", differentialRendering.getActiveCameras(1));
    cameraFrustumsShader.loadiVec4("activeCameras2", differentialRendering.getActiveCameras(2));
    cameraFrustumsShader.loadiVec4("activeCameras3", differentialRendering.getActiveCameras(3));

	cameraFrustumsVAO->bind();
	cameraFrustumsVAO->bindAttributes( { 0, 1 });

	glLineWidth(2.0f);
	glDrawElements(GL_LINES, cameraFrustumsVAO->getIndexCount(), GL_UNSIGNED_INT,
			0);

	cameraFrustumsVAO->unbindAttributes( { 0, 1 });
	cameraFrustumsVAO->unbind();

	cameraFrustumsShader.stop();
}

void Sequence::renderCameraFrustums2D(glm::mat4 canvas_transform) {
	glm::mat4 transform = glm::mat4(1.0);

	cameraFrustumsShader.start();
	cameraFrustumsShader.loadMat4("transform", transform);
	cameraFrustumsShader.loadMat4("canvas_transform", canvas_transform);
	cameraFrustumsShader.loadInt("selectedCamera", params.getInt("SelectedCamera"));
	int DepthMapSelection = params.getInt("PointCloud#DepthmapSelection");
	cameraFrustumsShader.loadInt("SelectedDepthMap", DepthMapSelection);
	cameraFrustumsShader.loadInt("PROJECTION_TYPE", 0); //PROJECTION_TYPE == PROJECT_ON_3D_CANVAS
    cameraFrustumsShader.loadiVec4("activeCameras0", differentialRendering.getActiveCameras(0));
    cameraFrustumsShader.loadiVec4("activeCameras1", differentialRendering.getActiveCameras(1));
    cameraFrustumsShader.loadiVec4("activeCameras2", differentialRendering.getActiveCameras(2));
    cameraFrustumsShader.loadiVec4("activeCameras3", differentialRendering.getActiveCameras(3));
	cameraFrustumsShader.loadInt("RemoveDistortion", params.getBool("RemoveDistortion"));

	cameraFrustumsVAO->bind();
	cameraFrustumsVAO->bindAttributes( { 0, 1 });

	glLineWidth(0.5f);
	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	glDrawElements(GL_LINES, cameraFrustumsVAO->getIndexCount(), GL_UNSIGNED_INT,
			0);
	glDisable(GL_BLEND);
	glBindBufferBase(GL_UNIFORM_BUFFER, 0, 0);

	cameraFrustumsVAO->unbindAttributes( { 0, 1 });
	cameraFrustumsVAO->unbind();

	cameraFrustumsShader.stop();
}

void Sequence::drawMousePixelCoords(Camera &camera,
		glm::mat4 canvas_transform) {
	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

	int width = (int) camera.getWindowSize().x;
	int height = (int) camera.getWindowSize().y;
	gltViewport(0, 0, width, height);
	GLTtext *text = gltCreateText();
	gltBeginDraw();

	glm::mat4 canvas_inverse = glm::inverse(canvas_transform);

	float x = camera.getMouseNDC().x;
	float y = camera.getMouseNDC().y;

	// in [-1, 1]
	float u = canvas_inverse[0][0] * x + canvas_inverse[3][0];
	float v = canvas_inverse[1][1] * y + canvas_inverse[3][1];

	const auto &camData = dataManager.imageLODs.at(0).cameras.at(params.getInt("SelectedCamera"));
	const auto &images_size = glm::ivec2(camData.width, camData.height);

	// to [0, 2048]
	u = (u * 0.5f + 0.5f) * images_size.x;
	v = (v * -0.5f + 0.5f) * images_size.y;

	float true_u = u / (1 << dataManager.getSelectedLOD());
	float true_v = v / (1 << dataManager.getSelectedLOD());

	if(params.getBool("RemoveDistortion")){
		float fx = camData.K[0][0];
		float fy = camData.K[1][1];
		float cx = camData.K[2][0];
		float cy = camData.K[2][1];

		u = (u - cx) / fx;
		v = (v - cy) / fy;

		glm::vec2 distortedPixels = camData.toPixels(glm::vec2(u, v));
		u = distortedPixels.x;
		v = distortedPixels.y;

	}

	x = (x * 0.5f + 0.5f) * width + 10.0f;
	y = (y * -0.5f + 0.5f) * height + 10.0f;

    selectedPixelf = vec2(true_u, true_v);
	selectedPixel = glm::ivec2(floor(glm::vec2(u, v))) >> dataManager.getSelectedLOD();
	selectedDepthTile = glm::ivec2(floor(glm::vec2(selectedPixel) / (float)DEPTHMAP_TILE_WIDTH));

	cursor_data = *(glm::vec4*)glMapNamedBuffer(cursor_buffer.getID(), GL_READ_ONLY);
	glUnmapNamedBuffer(cursor_buffer.getID());
	ImGui::TextColored(ImVec4(0, 1, 0, 1), "Cursor Value: %f %f %f", cursor_data.x, cursor_data.y, cursor_data.z);


	std::stringstream ss;
	ss <<"px: " <<selectedPixel.x <<" " <<selectedPixel.y <<std::endl;
	ss <<"true px: " <<true_u <<" " <<true_v <<std::endl;
	ss <<"2D tile: " <<selectedDepthTile.x <<" "<<selectedDepthTile.y <<std::endl;
	ss <<"Value: " <<cursor_data.x <<" " <<cursor_data.y <<" " <<cursor_data.z;
	gltSetText(text, ss.str().c_str());
	gltColor(1.0f, 1.0f, 1.0f, 1.0f);

	gltDrawText2D(text, x, y, 1.0f);

	gltEndDraw();
	gltDeleteText(text);

	glDisable(GL_BLEND);
}

void Sequence::drawCameraIDs(Camera &camera) {
    glDepthMask(false);
	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

	int width = (int) camera.getWindowSize().x;
	int height = (int) camera.getWindowSize().y;
	gltViewport(0, 0, width, height);
	GLTtext *text = gltCreateText();
	gltBeginDraw();

	for (int i = 0; i < sequenceInfo.nbCameras; i++) {
		glm::vec4 camCenter = camera.getProjectionViewMatrix()
				* glm::vec4(camera_frustum_points.at(5 * i + 4), 1.0);
		if (camCenter.w < 0.0f) {
			continue;
		}
		camCenter /= camCenter.w;
		glm::vec2 NDC = glm::vec2(camCenter.x, camCenter.y);

		float x = (NDC.x * 0.5f + 0.5f) * width + 10;
		float y = (NDC.y * -0.5f + 0.5f) * height + 10;
		//int ID = camData.ID;
		int ID = i;
		std::string s = std::to_string(ID);
		gltSetText(text, s.c_str());
		gltColor(1.0f, 1.0f, 1.0f, 1.0f);
		gltDrawText2D(text, x, y, 1.0f);
	}

	gltEndDraw();
	gltDeleteText(text);

	glDisable(GL_BLEND);
    glDepthMask(true);
}

void Sequence::drawCornerText(RenderingBase::Camera &camera){
	std::stringstream ss;
    auto& grid = dataManager.sparseGridData;
	ss <<"Volume preparation: " <<(volumePreparationTime*1.0E-3f) <<" s\n";
	ss <<"Optimization: " <<differentialRendering.getElapsedTime() <<" s\n";
//	ss <<"Params per voxel: " <<dataManager.getParamsPerVoxel() <<"\n";

	ss <<"Active Voxels: " <<prettyPrintQuantity(grid.getActiveVoxels()) <<" / " <<prettyPrintQuantity(grid.getAllocatedVoxels()) <<"\n";
	ss <<"Active Voxels blocks: " <<prettyPrintQuantity(grid.getActiveVoxelBlocks()) <<" / " <<prettyPrintQuantity(grid.getAllocatedVoxelBlocks()) <<"\n";
	ss <<"Active Occupancy blocks: " <<prettyPrintQuantity(grid.getActiveOccupancyBlocks()) <<" / " <<prettyPrintQuantity(grid.getAllocatedOccupancyBlocks()) <<"\n";
    if(dataManager.useEnvmap() && dataManager.envmapData){
        const ivec2 free_tiles_count_cpu = dataManager.envmapData->free_tiles_count_cpu;
        const int num_voxel_tiles = dataManager.envmapData->num_voxel_tiles;
        const int num_occupancy_tiles = dataManager.envmapData->num_occupancy_tiles;
        ss <<"Envmap Voxels blocks: " <<prettyPrintQuantity(num_voxel_tiles - free_tiles_count_cpu.y) <<" / " <<prettyPrintQuantity(num_voxel_tiles) <<"\n";
        ss <<"Envmap Occupancy blocks: " <<prettyPrintQuantity(num_occupancy_tiles - free_tiles_count_cpu.x) <<" / " <<prettyPrintQuantity(num_occupancy_tiles) <<"\n";
    }
	ss <<"Triangles: " <<prettyPrintQuantity(grid.TotalVertices/3) <<"\n";
//	ss <<"Batch PSNR: " <<differentialRendering.getPSNR() <<"\n";
//	ss <<"Batch RMSE: " <<differentialRendering.getRMSE() <<"\n";
	ss <<"Average PSNR: " <<differentialRendering.getAveragePSNR() <<"\n";

	cursor_data = *(glm::vec4*)glMapNamedBuffer(cursor_buffer.getID(), GL_READ_ONLY);
	glUnmapNamedBuffer(cursor_buffer.getID());
	ss <<"Cursor Value: \n" << std::fixed << std::setw(6) << std::setprecision(4) << std::setfill('0')
				  << cursor_data.x <<" " << cursor_data.y <<" " << cursor_data.z;


	if(ImGui::Begin("Stats", nullptr, ImGuiWindowFlags_NoBackground)){
		ImVec2 winSize = ImGui::GetWindowSize();
		ImGui::SetWindowPos(ImVec2(camera.getWindowSize().x - winSize.x, camera.getMenubarSize().y), ImGuiCond_Always);
		ImGui::TextColored(ImVec4(1, 1, 1, 1), "%s", ss.str().c_str());
	}
	ImGui::End();

//	glEnable(GL_BLEND);
//	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
//
//	int width = (int) camera.getWindowSize().x;
//	int height = (int) camera.getWindowSize().y;
//	gltViewport(0, 0, width, height);
//	GLTtext *text = gltCreateText();
//	gltBeginDraw();
//
//
//	gltSetText(text, ss.str().c_str());
//	gltColor(1.0f, 1.0f, 1.0f, 1.0f);
//	gltDrawText2D(text, width - 400, 25, 1.5f);
//	gltEndDraw();
//	gltDeleteText(text);
//
//	glDisable(GL_BLEND);
}

void Sequence::drawCameraIDs2D(RenderingBase::Camera &camera,
		glm::mat4 canvas_transform, int selectedCameraIndex) {
	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

	int width = (int) camera.getWindowSize().x;
	int height = (int) camera.getWindowSize().y;
	gltViewport(0, 0, width, height);
	GLTtext *text = gltCreateText();
	gltBeginDraw();

	for (int i = 0; i < sequenceInfo.nbCameras; i++) {
		const auto &camData = dataManager.imageLODs.at(params.getInt("SelectedLOD")).cameras.at(selectedCameraIndex);
		glm::vec3 camCenter = camera_frustum_points.at(5 * i + 4);
		glm::vec3 camCenterProj = camData.R * camCenter + camData.T;

		if(camCenterProj.z < 0.0f){
			continue;
		}

		camCenterProj /= camCenterProj.z;
		camCenterProj = camData.K * camCenterProj;

		glm::vec2 NDC = glm::vec2(camCenterProj.x, camCenterProj.y)
				/ glm::vec2(camData.size());
		NDC = glm::vec2(NDC.x * 2.0f - 1.0f, 1.0f - NDC.y * 2.0f);
		glm::vec4 glPos = canvas_transform * glm::vec4(NDC, 0.0f, 1.0f);

		float x = (glPos.x * 0.5f + 0.5f) * width + 10.0f;
		float y = (glPos.y * -0.5f + 0.5f) * height + 10.0f;
		//int ID = camData.ID;
		int ID = i;
		std::string s = std::to_string(ID);
		gltSetText(text, s.c_str());
		gltColor(1.0f, 1.0f, 1.0f, 1.0f);
		gltDrawText2D(text, x, y, 1.0f);
	}

	gltEndDraw();
	gltDeleteText(text);

	glDisable(GL_BLEND);
}

void Sequence::drawImageBorder(glm::mat4 canvas_transform) {
	simpleShader.start();
	simpleShader.loadMat4("transform", canvas_transform);
	imageBorderVAO.bind();
	imageBorderVAO.bindAttribute(0);

	glPointSize(2);
	glLineWidth(1.0f);
	glDisable(GL_DEPTH_TEST);
	glDisable(GL_CULL_FACE);
	glDrawArrays(GL_POINTS, 0, 4);
	glDrawElements(GL_LINES, imageBorderVAO.getIndexCount(),
	GL_UNSIGNED_INT, 0);
	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);

	imageBorderVAO.unbindAttribute(0);
	imageBorderVAO.unbind();
	simpleShader.stop();
}

void Sequence::drawImages(const std::vector<glm::mat4> &transforms,
		int viewpoint, glm::vec2 mousePos) {

	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, cursor_buffer.getID());

	quad.bind();
	quad.bindAttribute(0);
	quadShader.start();
	const int mode = params.getInt("ImageDisplayMode");
	quadShader.loadInt("displayMode", mode - 1);
	quadShader.loadVec2("CursorNDCPos", params.getVec2("CursorNDCPos"));
	quadShader.loadFloat("BrushRadius", params.getFloat("BrushRadius"));
	quadShader.loadInt("RemoveDistortion", params.getBool("RemoveDistortion"));
	quadShader.loadInt("doNotUseOriginalImage", params.getBool("doNotUseOriginalImage"));
	quadShader.loadInt("doNotUseOriginalImage", params.getBool("doNotUseOriginalImage"));
	quadShader.loadiVec2("mousePos", ivec2(mousePos));


	const int selectedLOD = params.getInt("SelectedLOD");
    const bool SparseMode = dataManager.useVisualHull();
    quadShader.loadInt("SparseMode", SparseMode);

	const auto &render = [&](int i, const glm::mat4 &transform) {
        auto& camInfo = dataManager.imageLODs.at(selectedLOD).cameras.at(i);
		bool show = false;
		switch (mode) {
		case ImageDisplayModes::ORIGINAL_IMAGE:
			if (camInfo.texture)
				show = true;
			break;
		case ImageDisplayModes::BACKGROUND:
			if (backgrounds && backgrounds->getImages(selectedLOD).at(i))
				show = true;
			break;
		case ImageDisplayModes::SEGMENTED_IMAGE:
			if (camInfo.occupancy)
				show = true;
			break;
		case ImageDisplayModes::DONT_CARE_MASK_EDITION:
			if (backgrounds && backgrounds->getImages(selectedLOD).at(i))
				show = true;
			break;
		case ImageDisplayModes::Final_Color:
		case ImageDisplayModes::Cinf:
		case ImageDisplayModes::Tinf:
		case ImageDisplayModes::DLoss_DCinf:
        case ImageDisplayModes::DLoss_DTinf:
        case ImageDisplayModes::Envmap_Cinf:
        case ImageDisplayModes::Envmap_Tinf:
        case ImageDisplayModes::Envmap_DLoss_DCinf:
        case ImageDisplayModes::Envmap_DLoss_DTinf:
        case ImageDisplayModes::Envmap_TotalWeight:
        case ImageDisplayModes::Envmap_AverageDepth:
        case ImageDisplayModes::Envmap_DepthVariance:
        case ImageDisplayModes::Envmap_NormalMap:
			if(dataManager.epoch.batches.size() > 0){
				const CamBatch& batch = dataManager.epoch.getCurrentBatch();
				if(batch.camera_set.contains(i)){
					int index = batch.camera_set.find(i)->second;
                    if(SparseMode){
                        quadShader.loadInt("tile_descriptor_offset", batch.tile_descriptor_offsets[index]);
                        quadShader.loadInt("tile_buffer_offset", batch.tile_buffer_offsets[index]);
                        show = true;
                    }else if(dataManager.getCurrentLOD() == selectedLOD){
                        const auto& imgLod = dataManager.getCurrentImageLOD();
                        if(!imgLod.dense_cinf_transmittance.empty()){
                            quadShader.loadHandle("handle_I0", imgLod.dense_cinf_transmittance[index]->getImageHandle());
                            quadShader.loadHandle("handle_I1", imgLod.dense_rendered_color_transmittance[index]->getImageHandle());
                            quadShader.loadHandle("handle_I2", imgLod.dense_dLoss_dCinf_transmittance[index]->getImageHandle());
                            if(dataManager.useEnvmap() && dataManager.envmapData){
                                quadShader.loadHandle("handle_I3", imgLod.dense_envmap_cinf_transmittance[index]->getImageHandle());
                                quadShader.loadHandle("handle_I4", imgLod.dense_envmap_dLoss_dCinf_transmittance[index]->getImageHandle());
                            }
                            show = true;
                        }
                    }
				}
			}
			break;
		case ImageDisplayModes::Geometry:
			break;
        case ImageDisplayModes::Background_ShadowMap:
            if (camInfo.background_shadowmap){
                quadShader.loadHandle("handle_bg_shadowmap", camInfo.background_shadowmap->getImageHandle());
                show = true;
            }
            break;
        case ImageDisplayModes::Background_ShadowMap_Grads:
            if (camInfo.background_shadowmap_grad.getGPUptr() != 0){
                quadShader.loadHandle("handle_bg_shadowmap", camInfo.background_shadowmap_grad.getGPUptr());
                show = true;
            }
            break;
		default:
			break;
		}

		if (show) {
			quadShader.loadInt("viewpoint", i);
			quadShader.loadMat4("transform", transform);
			glDisable(GL_CULL_FACE);
			glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
			glEnable(GL_CULL_FACE);
		}

	};

	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

	dataManager.prepareDebugBlock();

	if (viewpoint != -1) {
		assert((int )transforms.size() == 1);
		const auto &transform = transforms.at(0);
		render(viewpoint, transform);
	} else {
		assert((int )transforms.size() == sequenceInfo.nbCameras);
		for (int i = 0; i < sequenceInfo.nbCameras; i++) {
			const auto &transform = transforms.at(i);
			render(i, transform);
		}
	}

	glDisable(GL_BLEND);

	quadShader.stop();

	quad.unbindAttribute(0);
	quad.unbind();

	dataManager.checkErrors();

	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
//	glMemoryBarrier(GL_ALL_BARRIER_BITS);
}

void Sequence::memUsage(bool showGui) {

	size_t total = 0;
	if(backgrounds){
		total += backgrounds->memUsage(showGui);
	}
	total += depthmaps.memUsage(showGui);
	static size_t imageLODs_total = 0;

	bool details = false;
	if(showGui){
		details = ImGui::TreeNode("Image LODs", "Image LODs: (%d cameras, %d levels, %s)",
				sequenceInfo.nbCameras, dataManager.imagePyramidLevels, prettyPrintMem(imageLODs_total).c_str());
	}

	imageLODs_total = 0;
	for(int i=0; i<(int)dataManager.imageLODs.size(); i++){
		auto& imageLOD = dataManager.imageLODs.at(i);

		size_t s1=0, s2=0;
		for(int k=0; k<dataManager.getNbCameras(); k++){
			s1 += imageLOD.cameras.at(k).texture ? imageLOD.cameras.at(k).texture->memUsage() : 0;
			s2 += imageLOD.cameras.at(k).occupancy ? imageLOD.cameras.at(k).occupancy->memUsage() : 0;
		}
		size_t s3  = imageLOD.tileDescriptors2D.getDataSize();
		size_t s4  = imageLOD.tiles2D.getDataSize();

		size_t s5 = 0;
		s5 += imageLOD.rendered_color_transmittance.getDataSize();
		s5 += imageLOD.cinf_transmittance.getDataSize();
		s5 += imageLOD.dLoss_dCinf_transmittance.getDataSize();

		size_t s = s1 + s2 + s3 + s4 + s5;
		if(details && ImGui::TreeNode(("LOD" + std::to_string(i)).c_str(), "LOD %d (%d x %d, %s)", i,
				(int)imageLOD.cameras.at(0).getImageSize().x, (int)imageLOD.cameras.at(0).getImageSize().y, prettyPrintMem(s).c_str())){
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "Images: %s", prettyPrintMem(s1).c_str());
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "Occupancy: %s", prettyPrintMem(s2).c_str());
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "Descriptors: %s", prettyPrintMem(s3).c_str());
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "2D Tiles: %s", prettyPrintMem(s4).c_str());
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "Render & Loss buffers: %s", prettyPrintMem(s5).c_str());
			ImGui::TreePop();
		}
		imageLODs_total += s;
	}

	if(details){
		ImGui::TreePop();
	}
	total += imageLODs_total;

	if(showGui){
		ImGui::TextColored(ImVec4(0, 1, 1, 1), "Total: %s", prettyPrintMem(total).c_str());
	}

	params.getFloat("VRAMUsage") = (float)(total / 1.0E9);

}

void Sequence::prepareCameras() {

	cameraFrustumsVAO = std::make_unique<RenderingBase::VAO>();
	cameraFrustumsVAO->bind();
	std::vector<unsigned int> camera_base_indices = { 0, 1, 1, 2, 2, 3, 3, 0, 4,
			0, 4, 1, 4, 2, 4, 3 };

	std::vector<unsigned int> camera_indices;
	std::vector<int> camera_ids;
	camera_indices.reserve(sequenceInfo.nbCameras * (int) camera_base_indices.size());
	camera_frustum_points.clear();
	camera_frustum_points.reserve(sequenceInfo.nbCameras * 5);
	camera_ids.reserve(sequenceInfo.nbCameras * 5);
	for (int i = 0; i < sequenceInfo.nbCameras; i++) {
		//we invert the coordinates of the corners of the image to directly obtain 3D points
		std::vector<glm::vec3> uvs;
		const auto &camData = dataManager.imageLODs.at(0).cameras[i];
		const auto &K = camData.K;
		const auto &R = camData.R;
		const auto &T = camData.T;
		const auto &images_size = glm::ivec2(camData.width, camData.height);

		uvs.push_back(glm::vec3(0, 0, 1));
		uvs.push_back(glm::vec3(images_size.x, 0, 1));
		uvs.push_back(glm::vec3(images_size.x, images_size.y, 1));
		uvs.push_back(glm::vec3(0, images_size.y, 1));
		uvs.push_back(glm::vec3(0, 0, 0));

		for (int index : camera_base_indices) {
			camera_indices.push_back(
					index + (int) camera_frustum_points.size());
		}
		for (const glm::vec3 &p : uvs) {
			// p = K (RX  + T)

			glm::vec3 X = glm::inverse(K * R) * (p * SceneReferenceFrame::getFrustumsLength() - K * T);


			camera_frustum_points.push_back(X);
			camera_ids.push_back(i);
		}

	}

	cameraFrustumsVAO->createIndexBuffer(camera_indices.data(),
                                         (int)camera_indices.size());
	cameraFrustumsVAO->createFloatAttribute(0, &camera_frustum_points[0].x,
                                            (int)camera_frustum_points.size() * 3, 3, 0, GL_STATIC_DRAW);
	cameraFrustumsVAO->createIntAttribute(1, camera_ids.data(),
                                          (int)camera_ids.size(), 1, 0, GL_STATIC_DRAW);
	cameraFrustumsVAO->unbind();


}

void Sequence::screenShot(const RenderingBase::Camera& cam, const std::string& exportPath) {
	int width = (int)cam.getWindowSize().x;
	int height = (int)cam.getWindowSize().y;

	char* pixels = new char[width * height * 4];
	glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
	stbi_flip_vertically_on_write(true);
	std::cout <<"Writing screenshot at " <<exportPath <<std::endl;
	stbi_write_png(exportPath.c_str(), width, height, 4, pixels, 0);
	delete[] pixels;
}

void Sequence::setTimestamp(int t) {
	int &selectedTimeStamp = params.getInt("SelectedTimestamp");

	selectedTimeStamp = t;
	if(selectedTimeStamp < sequenceInfo.beginId || selectedTimeStamp > sequenceInfo.endId){
		throw "Incorrect timestamp";
	}
}

void Sequence::loadImages() {
	int &selectedTimeStamp = params.getInt("SelectedTimestamp");
	int prefetchCount = 2;

	std::vector<int> timestamps;
	for (int i = 0; i <= prefetchCount; i++) {
		int t = selectedTimeStamp + i;
		if(t <= sequenceInfo.endId){
			timestamps.push_back(t);
		}
	}

	if(asyncTexLoader.update(timestamps, selectedTimeStamp,
			sequenceInfo.nbCameras, sequenceInfo.sequenceDir,
			sequenceInfo.silhouettesDir, sequenceInfo.hasSilhouettes, sequenceInfo.hasMasks, dataManager.getBaseBackgroundColor())) {
        dataManager.prepareUniformImageHandles();
    }
}

bool Sequence::areImagesLoaded() {
	int &selectedTimeStamp = params.getInt("SelectedTimestamp");

	return asyncTexLoader.isFrameComplete(selectedTimeStamp);
}

bool Sequence::optimize() {

	if(dataManager.sparseGridData.getAllocatedVoxelBlocks() > 0){
		differentialRendering.step(nullptr, grid, reconstructionVolume, true, [this](){
			exportData();
		}, false);
	}

	if(dataManager.sparseGridData.getAllocatedVoxelBlocks() == 0 || differentialRendering.hasFinished()){
		return false;
	}

	return true;
}

int Sequence::getCurrentLOD() {
	return dataManager.getCurrentLOD();
}

float Sequence::getProgress() {
	if(dataManager.getTotalIterations() > 0){
		int iterations = dataManager.getIterationsAtCurrentLOD();
		int maxIterations = dataManager.getMaxIterationsPerLOD();
		return (float)iterations / maxIterations;
	}
	return 0;
}

void Sequence::renderGTMesh(int PROJECTION_TYPE, RenderingBase::Camera& camera, glm::mat4 canvas_transform, int selectedCamIndex, int RemoveDistortion){
    if(!gt_mesh || hideGTMesh){
        return;
    }

    mat4 M = mat4(gt_mesh_rotation * gt_mesh_scale);
    M[3] = glm::vec4(gt_mesh_translation, 1.0);

    mat4 gt_mesh_transform = glm::inverse(SceneReferenceFrame::getSceneTransform()) * M;
    mat4 scaleMat = glm::inverse(SceneReferenceFrame::getScaleMatrix());

    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glEnable(GL_BLEND);

    struct CursorData{
        vec4 cursor3d[100] = {vec4(std::numeric_limits<float>::infinity())};
        int count = 0;
    } cursorData;
    BindlessBuffer<CursorData> atomics;
    atomics.storeData(&cursorData, 1, GL_MAP_READ_BIT);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, atomics.getID());

    const glm::ivec2 mousePos = glm::ivec2(camera.getMouseCoords().x, camera.getMouseCoords().y);

    gt_mesh_shader.start();
    gt_mesh_shader.loadMat4("transform", gt_mesh_transform * scaleMat);
    gt_mesh_shader.loadInt("PROJECTION_TYPE", PROJECTION_TYPE);
    gt_mesh_shader.loadiVec2("mousePos", mousePos);
    if(PROJECTION_TYPE == PROJECT_ON_3D_CANVAS){
        gt_mesh_shader.loadMat4("projection", camera.getProjectionMatrix());
        gt_mesh_shader.loadMat4("view", camera.getViewMatrix());
        gt_mesh_shader.loadVec3("camPos", camera.getCameraPos());
    }else{
        gt_mesh_shader.loadVec3("camPos", dataManager.imageLODs[dataManager.getSelectedLOD()].cameras.at(selectedCamIndex).center());
        gt_mesh_shader.loadMat4("canvas_transform", canvas_transform);
        gt_mesh_shader.loadInt("selectedCamIndex", selectedCamIndex);
        gt_mesh_shader.loadInt("RemoveDistortion", RemoveDistortion);
    }
    gt_mesh->bind();
    gt_mesh->bindAttributes({0, 1});
    glDrawElements(GL_TRIANGLES, gt_mesh->getIndexCount(), GL_UNSIGNED_INT, 0);
    gt_mesh->unbindAttributes({0, 1});
    gt_mesh->unbind();
    gt_mesh_shader.stop();

    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
    cursorData = *(CursorData*)glMapNamedBuffer(atomics.getID(), GL_READ_ONLY);
    glUnmapNamedBuffer(atomics.getID());

    gt_mesh_cursor3d = vec4(std::numeric_limits<float>::infinity());
    for(int i=0; i<cursorData.count; i++){
        if(gt_mesh_cursor3d.w > cursorData.cursor3d[i].w){
            gt_mesh_cursor3d = cursorData.cursor3d[i];
        }
    }
}


void Sequence::computeGTMeshTransform(const std::vector<vec3>& keypoints){

    auto& lod = dataManager.imageLODs[0];

    dvec3 scan_p3D[3];
    dvec3 scene_p3D[3];

    for(int  i = 0; i<3; i++){
        scan_p3D[i] = keypoints[i * 3 + 0];
        int c0 = int(keypoints[i * 3 + 1].z);
        int c1 = int(keypoints[i * 3 + 2].z);
        vec3 uv0 = vec3(vec2(keypoints[i * 3 + 1]), 1.0f);
        vec3 uv1 = vec3(vec2(keypoints[i * 3 + 2]), 1.0f);

        auto& K0 = lod.cameras.at(c0).K_backup;
        auto& R0 = lod.cameras.at(c0).R_backup;
        auto& T0 = lod.cameras.at(c0).T_backup;

        auto& K1 = lod.cameras.at(c1).K_backup;
        auto& R1 = lod.cameras.at(c1).R_backup;
        auto& T1 = lod.cameras.at(c1).T_backup;

        dvec3 P0 = -transpose(R0) * T0;
        dvec3 V0 = normalize(transpose(R0) * inverse(K0) * uv0);

        dvec3 P1 = -transpose(R1) * T1;
        dvec3 V1 = normalize(transpose(R1) * inverse(K1) * uv1);

        dvec3 t012 = inverse(dmat3(V0, -V1, cross(V0, V1))) * (P1-P0);

        dvec3 x0 = P0 + t012.x * V0;
        dvec3 x1 = P1 + t012.y * V1;

        vec3 x = scene_p3D[i] = 0.5 * (x0 + x1);

        vec3 s0 = K0 * (R0 * x + T0);
        s0 /= s0.z;

        vec3 s1 = K1 * (R1 * x + T1);
        s1 /= s1.z;

        float e0 = length(uv0 - s0);
        float e1 = length(uv1 - s1);
        std::cout <<"Reproj error: " <<e0 <<"px | " <<e1 <<"px, 3d distance = " <<length(x1-x0) <<std::endl;

    }

    dvec3 x0 = scan_p3D[0], x1 = scan_p3D[1], x2 = scan_p3D[2];
    dvec3 y0 = scene_p3D[0], y1 = scene_p3D[1], y2 = scene_p3D[2];

    dvec3 e1_x = x1 - x0;
    dvec3 e2_x = x2 - x0;
    dvec3 nx = cross(e1_x, e2_x);

    dvec3 e1_y = y1 - y0;
    dvec3 e2_y = y2 - y0;
    dvec3 ny = cross(e1_y, e2_y);
    
    double S = 1.0; // length(ny) / length(nx);

    nx = normalize(nx);
    ny = normalize(ny);

    dvec3 tx = normalize(e1_x);
    dvec3 bx = cross(nx, tx);
    dmat3 Rx = mat3(nx, tx, bx);

    dvec3 ty = normalize(e1_y);
    dvec3 by = cross(ny, ty);
    dmat3 Ry = mat3(ny, ty, by);

    dmat3 R = Ry * transpose(Rx);

    dvec3 T = 1.0 / 3.0 * (
            y0 - S * R * x0 +
            y1 - S * R * x1 +
            y2 - S * R * x2);

    double e0 = distance(y0, S * R * x0 + T);
    double e1 = distance(y1, S * R * x1 + T);
    double e2 = distance(y2, S * R * x2 + T);

    std::cout <<"3d errors: " <<e0 <<" " <<e1 <<" " <<e2 <<std::endl;

    std::cout <<"\"S\" : " <<S <<"," <<std::endl;
    std::cout <<"\"R\" : " <<glm::to_string(R) <<"," <<std::endl;
    std::cout <<"\"T\" : " <<glm::to_string(T) <<std::endl;

    gt_mesh_rotation = R;
    gt_mesh_translation = T;
    gt_mesh_scale = (float)S;
}