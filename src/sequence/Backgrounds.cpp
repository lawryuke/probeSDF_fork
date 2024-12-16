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

#include "Backgrounds.h"

#include <iostream>

#include "../rendering_base/Introspection.h"
#include "../imgui/imgui.h"

#include "../ImGuiFileDialog/ImGuiFileDialog.h"
#include "../glm/gtx/string_cast.hpp"

#include "../IconFontCppHeaders/IconsFontAwesome5.h"

using namespace RenderingBase;

Backgrounds::Backgrounds(DataManager& dataManager) : dataManager(dataManager){
	backgroundEditShader.init_uniforms({"CursorNDCPos", "BrushRadius", "value", "Image"});
	backgroundApplyShader.init_uniforms({"thresholds", "UseBackgroundColors", "ColorsPaletteCount", "srcImage", "backgroundImage",
	"ColorPalette[0]", "ColorPalette[1]", "ColorPalette[2]","ColorPalette[3]", "ColorPalette[4]",
	"ColorPalette[5]", "ColorPalette[6]", "ColorPalette[7]","ColorPalette[8]", "ColorPalette[9]"});

	backgroundCopyShader.init_uniforms({"camIndex", "DecisionBoundary", "srcImage", "dstImage", "UseSrcAlphaChannelAsDecision"});

	writeOccupancyShader.init_uniforms({"NumTiles"});

	recombineSilhouettesShader.init_uniforms({"Background", "Silhouette", "Tex", "Img"});

	const int N = 3;
	timers.reserve(N);
	for(int i=0; i<N; i++){
		timers.emplace_back(GL_TIME_ELAPSED);
	}

}

Backgrounds::~Backgrounds() {

	bool shouldSave = false;
	for(int i=0; i<nbCameras; i++){
		bool moddified = moddifiedImages.at(i);
		if(moddified){
			shouldSave = true;
			break;
		}
	}

	if(shouldSave){
		AsyncLoader imageLoader;
		std::vector<std::function<void()>> tasks;
		for(int i=0; i<nbCameras; i++){
			bool moddified = moddifiedImages.at(i);
			if(moddified){
				TexturePtr& img = background_images.at(0).at(i);
				std::cout <<"Saving changes on " <<img->getPath() <<" ..." <<std::endl;
				tasks.push_back(img->saveToDiskLater(img->getPath(), 4));
			}
		}
		imageLoader.execAll(tasks);
	}

	for(int i=0; i<dataManager.imagePyramidLevels; i++){
		for(int k=0; k < nbCameras; k++){
			auto& img = background_images.at(i).at(k);
			if(img){
				img->makeTextureHandleResident(false);
				img->makeImageHandleResident(false, GL_READ_WRITE);
				dataManager.imageLODs[i].cameras[k].background = nullptr;
			}
		}
	}
	background_images.clear();
}

void Backgrounds::loadFromFile(const std::string &backgroundsDir, AsyncLoader& imageLoader, const DownScale& downscale) {
	loaded = true;

	if(params.getBool("Window#EXRImages")){
		BG_INTERNAL_FORMAT = GL_RGBA16F;
		BG_FORMAT = GL_RGBA;
		BG_TYPE = GL_HALF_FLOAT;
	}else{
		BG_INTERNAL_FORMAT = GL_RGBA8;
		BG_FORMAT = GL_RGBA;
		BG_TYPE = GL_UNSIGNED_INT;
	}

	ThreadSafeQueue<ImageLoadingTask> imagesData = ThreadSafeQueue<ImageLoadingTask>();

	std::vector<std::function<void()>> tasks;
	tasks.reserve(nbCameras);
	const bool exr = params.getBool("Window#EXRImages");
	for(int i=0; i<nbCameras; i++){
		std::string path = backgroundsDir + "/cam-" + std::to_string(dataManager.imageLODs.at(0).cameras.at(i).ID);
		if(exr){
			path += ".exr";
		}else{
			path += ".png";
		}
		if(!std::filesystem::exists(path)){
            throw std::runtime_error("Cannot load background: " + path);
		}else{
			tasks.push_back([&, i, path](){
				imagesData.push(ImageLoadingTask{i, 0, Texture2D::readTextureData(path, false)});
			});
		}
	}

	std::chrono::milliseconds time = imageLoader.execAll(tasks);

	std::cout <<imagesData.size() <<" images loaded" <<std::endl;
	std::cout <<"Loaded background images in " <<time.count() <<"ms." <<std::endl;

	auto t0 = std::chrono::system_clock::now();
	for(const auto& imageData : imagesData.getContainer()){
		background_images.at(0)[imageData.camIndex] = std::make_unique<RenderingBase::Texture2D>(imageData.result, false, 1, true);

		for(int imagePyramidLevel=1; imagePyramidLevel < dataManager.imagePyramidLevels; imagePyramidLevel++){
			TexturePtr& img = background_images.at(imagePyramidLevel-1).at(imageData.camIndex);
			TexturePtr& next = background_images.at(imagePyramidLevel).at(imageData.camIndex);
			next = std::make_unique<RenderingBase::Texture2D>("", nullptr, img->getWidth()/2, img->getHeight()/2, BG_INTERNAL_FORMAT,
					BG_FORMAT, BG_TYPE, false, true);
		}
	}

	makeBindless();

	const bool raw = params.getBool("Window#RawImages");
	for(int i=0; i<nbCameras; i++){
		for(int imagePyramidLevel=1; imagePyramidLevel < dataManager.imagePyramidLevels; imagePyramidLevel++){
			TexturePtr& img = background_images.at(imagePyramidLevel-1).at(i);
			TexturePtr& next = background_images.at(imagePyramidLevel).at(i);
			downscale.apply(img, next, raw && imagePyramidLevel==1);
		}
	}


	auto t1 = std::chrono::system_clock::now();
	time = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0);


	std::cout <<"Uploaded background images in " <<time.count() <<"ms." <<std::endl;

	this->downscale = &downscale;

}

void Backgrounds::computeFromSequence(const std::string& saveDir, const std::string& sequenceDir, AsyncLoader& imageLoader, const DownScale& downscale) {
	const int IMAGE_COUNT = 15;
	const int local_size_x = 8, local_size_y = 8;

	auto t0 = std::chrono::system_clock::now();

	Shader computeBgShader = ShaderLoader::load("background/compute_background.cp");
	computeBgShader.init_uniforms({"imagesArray", "filterImage"});
	computeBgShader.start();
	computeBgShader.loadInt("imagesArray", 0);
	computeBgShader.loadInt("filterImage", 0);
	computeBgShader.stop();

	for(int i=0; i<nbCameras; i++){
		const auto& camData = dataManager.imageLODs.at(0).cameras.at(i);

		ThreadSafeQueue<ImageLoadingTask> images;
		std::vector<std::function<void()>> tasks;
		int stride = IMAGE_COUNT==1 ? 1 : (int)std::max(1.0f, (float)(camData.endId - camData.beginId) / (float)(IMAGE_COUNT-1));
		int imageIndex = 0;
		for(int t=camData.beginId; t<=camData.endId; t+=stride){
			tasks.push_back([&camData, &sequenceDir, &images, imageIndex, t](){
				std::string path = camData.pathOfNthImage(sequenceDir, (int)t, false, false);
				ImageLoadingTask imageData = ImageLoadingTask{imageIndex, (int)t, Texture2D::readTextureData(path, false)};
				images.push(std::move(imageData));
			});
			imageIndex++;

			if(tasks.size() == IMAGE_COUNT){
				break;
			}
		}
		assert(tasks.size() == IMAGE_COUNT);

		GLuint textureArrayID = 0;

		GLsizei width = camData.width;
		GLsizei height = camData.height;
		GLsizei mipLevelCount = 1;

		std::cout <<"Loading images..." <<std::endl;
		imageLoader.execAll(tasks);

		glGenTextures(1,&textureArrayID);
		RenderingBase::Introspection::addTexture(textureArrayID);
		glBindTexture(GL_TEXTURE_2D_ARRAY, textureArrayID);
		// Allocate the storage.
		glTexStorage3D(GL_TEXTURE_2D_ARRAY, mipLevelCount, BG_INTERNAL_FORMAT, width, height, IMAGE_COUNT);
		// Upload pixel data.

		for(int j=0; j<(int)tasks.size(); j++){
			ImageLoadingTask imageData;
			bool success = true;
			images.get(imageData, std::chrono::milliseconds(100), success);
			const auto& texData =  imageData.result;
			glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, imageData.camIndex, camData.width, camData.height, 1, texData.format, texData.type, texData.data.get());
		}

		glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER,GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER,GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

		std::cout <<"Creating background texture " <<i <<std::endl;
		std::string savePath = saveDir + "/cam-" + std::to_string(i+1) + ".png";
		auto texData = RenderingBase::Texture2D::TextureData{savePath, width, height, BG_INTERNAL_FORMAT, BG_FORMAT, BG_TYPE, nullptr};

		background_images.at(0).at(i) = std::make_unique<RenderingBase::Texture2D>(texData, true);

		computeBgShader.start();
		glActiveTexture(GL_TEXTURE0 + 0);
		glBindTexture(GL_TEXTURE_2D_ARRAY, textureArrayID);
		glBindImageTexture(0, background_images.at(0).at(i)->getID(), 0, GL_FALSE, 0, GL_WRITE_ONLY, BG_INTERNAL_FORMAT);

		glm::ivec2 groups = glm::ivec2((width + local_size_x-1) / local_size_x, (height + local_size_y-1) / local_size_y);
		glDispatchCompute(groups.x, groups.y, 1);

		RenderingBase::Introspection::removeTexture(textureArrayID);
		glDeleteTextures(1, &textureArrayID);
		computeBgShader.stop();


		glMemoryBarrier(GL_ALL_BARRIER_BITS);
		auto& img = background_images.at(0).at(i);
		imageLoader.exec(
			img->saveToDiskLater(img->getPath(), 4)
		);
	}

	glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
	glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_WRITE_ONLY, BG_INTERNAL_FORMAT);

	auto t1 = std::chrono::system_clock::now();

	auto delta = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0);
	std::cout <<"Done in " <<delta.count() <<"ms." <<std::endl;

	loaded = true;
	this->downscale = &downscale;

	for(int i=0; i<nbCameras; i++){
		for(int imagePyramidLevel=1; imagePyramidLevel < dataManager.imagePyramidLevels; imagePyramidLevel++){
			TexturePtr& img = background_images.at(imagePyramidLevel-1).at(i);
			TexturePtr& next = background_images.at(imagePyramidLevel).at(i);
			next = std::make_unique<RenderingBase::Texture2D>("", nullptr, img->getWidth()/2, img->getHeight()/2,
					BG_INTERNAL_FORMAT, BG_FORMAT, BG_TYPE, false);
		}
	}

	makeBindless();

	for(int i=0; i<nbCameras; i++){
		for(int imagePyramidLevel=1; imagePyramidLevel < dataManager.imagePyramidLevels; imagePyramidLevel++){
			TexturePtr& img = background_images.at(imagePyramidLevel-1).at(i);
			TexturePtr& next = background_images.at(imagePyramidLevel).at(i);
			downscale.apply(img, next);
		}
	}

}


bool Backgrounds::displayStatusMsg(){
	static bool overflow = false;
	overflow = params.getInt("TotalForegroundPixelTiles") > params.getFloat("ExpectedForegroundPixelBlocks")*1000.0f;

	if(overflow)ImGui::SetNextItemOpen(true, ImGuiCond_Always);
	if(ImGui::TreeNode("Segmentation status")){

		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Segmentation Time: %.3f ms", timers.at(0).getLastResult(true) * 1.0E-6);
		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Reordering tiles & writing occupancy texture: %.3f ms", timers.at(1).getLastResult(true) * 1.0E-6);
		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Building BVHs: %.3f ms", timers.at(2).getLastResult(true) * 1.0E-6);

		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Total foreground pixels tiles: %5.3f K", params.getInt("TotalForegroundPixelTiles") / 1000.0f);
		if(overflow){
			ImGui::SameLine(0.0f, -1.0f);
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "Overflow!");
		}

		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Total border pixels: %5.3f K", params.getInt("TotalBorderPixels") / 1000.0f);
		if(params.getInt("TotalBorderPixels") > params.getFloat("ExpectedBorderPixels")*1000.0f){
			ImGui::SameLine(0.0f, -1.0f);
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "Overflow!");
		}

		ImGui::TreePop();
	}
	return overflow;
}

void Backgrounds::openDialog() {
	if (ImGuiFileDialog::Instance()->Display("ChooseBackgroundFoldersDlgKey")) {
		if (ImGuiFileDialog::Instance()->IsOk()) {
			std::string filePathName =
					ImGuiFileDialog::Instance()->GetFilePathName();
			std::string filePath =
					ImGuiFileDialog::Instance()->GetCurrentPath();
			params.getString("Window#BackgroundsDir") = filePathName;
			params.getString("Window#FileSearchDir") = filePath;
		}

		ImGuiFileDialog::Instance()->Close();
	}
}

bool Backgrounds::updateGUI(const RenderingBase::Camera& camera, bool& generateBackgrounds, bool& loadBackgrounds) {

	openDialog();

	ImGui::Checkbox("Use colors from backgrounds", &params.getBool("UseBackgroundColors"));

	std::stringstream ss;
	ss <<"The alpha component of the backgrounds is still used to cull unwanted regions," <<std::endl;
	ss <<"regardless of the colors in the palette." <<std::endl;
	ss <<"The alpha component can be edited manually by changing the display mode of the images to" <<std::endl;
	ss <<"\"Don't care mask edition\" and by taking the view point of the cameras." <<std::endl;
	ss <<"Hold ctrl to paint. ctrl + shift to clear, ctrl + scroll to change the brush size." <<std::endl;
	HelpMarker(ss.str().c_str());

	if(!params.getBool("UseBackgroundColors")){
		ImGui::SliderInt("Colors count", &params.getInt("ColorsPaletteCount"), 1, 10);
		for(int i=0; i<params.getInt("ColorsPaletteCount"); i++){
			std::string name = "ColorPalette[" + std::to_string(i) + "]";
			if(i > 0){
				ImGui::SameLine();
			}
			ImGui::PushID(i);
			ImGui::ColorEdit3("", &params.getVec4(name).x, ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel);
			ImGui::PopID();
		}


		ImGui::SameLine();
		HelpMarker("Pick a color on the screen with ctrl + alt + lmb");

		if(camera.is_lmb_pressed() && camera.is_alt_pressed() && camera.is_lmb_pressed()){
			std::string name = "ColorPalette[" + std::to_string(params.getInt("ColorsPaletteCount")-1) + "]";

			glm::ivec2 c = glm::ivec2(camera.getMouseCoords());
			std::cout <<c.x <<" " <<c.y <<std::endl;

			glReadPixels(c.x, (int)camera.getWindowSize().y - c.y, 1, 1, GL_RGBA, GL_FLOAT, &params.getVec4(name).x);
		}
	}

	if (ImGui::Button(ICON_FA_FOLDER_OPEN " Background images")) {
		ImGuiFileDialog::Instance()->OpenDialog(
				"ChooseBackgroundFoldersDlgKey",
				ICON_FA_FOLDER_OPEN " Choose background folder", nullptr,
				params.getString("Window#FileSearchDir", ".").c_str(), "");
	}
	ImGui::SameLine();
	if(getBackgroundsDir() == ""){
		ImGui::TextColored(ImVec4(1, 0, 0, 1), "Undefined");
	}else{
		ImGui::TextColored(ImVec4(1, 0, 1, 1), "%s",
				getBackgroundsDir().c_str());
	}

	ImVec2 buttonSize =  ImVec2(ImGui::GetContentRegionAvailWidth(), ImGui::GetTextLineHeight()*1.5f);
	generateBackgrounds = false;
	if(ImGui::Button("Generate backgrounds", buttonSize)){
		ImGui::OpenPopup("Continue?");
	}


	// Always center this window when appearing
	ImVec2 center = ImGui::GetMainViewport()->GetCenter();
	ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));

	if (ImGui::BeginPopupModal("Continue?", NULL, ImGuiWindowFlags_AlwaysAutoResize))
	{
		ImGui::Text("All existing masks will be overwritten.\nDo you really want to procceed?\nGenerating the masks can take a few minutes.\n");
		ImGui::Separator();

		if (ImGui::Button("Yes", ImVec2(120, 0))) {
			generateBackgrounds = true;
			ImGui::CloseCurrentPopup();
		}
		ImGui::SetItemDefaultFocus();
		ImGui::SameLine();
		if (ImGui::Button("Cancel", ImVec2(120, 0))) {
			ImGui::CloseCurrentPopup();
		}
		ImGui::EndPopup();
	}


	loadBackgrounds = ImGui::Button("Load backgrounds", buttonSize);

	if(silhouettes.size() > 0){
		if(ImGui::Button("Recombine Silhouettes", buttonSize)){
			recombineSilhouettes(dataManager.imageLODs.at(0));
		}
	}


	ImGui::Separator();

	bool moddif = false;
	moddif |= ImGui::SliderInt("Filter Downscale", &params.getInt("FilterDownscale"), 0, 5);
	moddif |= ImGui::Checkbox("Filter Smooth after Apply", &params.getBool("FilterSmoothApply"));
	moddif |= ImGui::Checkbox("Filter Smooth after Downscale", &params.getBool("FilterSmoothDownscale"));
	moddif |= ImGui::Checkbox("Filter Smooth after Upscale", &params.getBool("FilterSmoothUpscale"));
	moddif |= ImGui::SliderFloat("Threshold 1", &params.getVec4("FilterThresholds").x, 0.0f, 2.0f, "%.3f");
	moddif |= ImGui::SliderFloat("Threshold 2", &params.getVec4("FilterThresholds").y, 0.0f, 2.0f, "%.3f");
	moddif |= ImGui::SliderFloat("Threshold 3", &params.getVec4("FilterThresholds").z, 0.0f, 2.0f, "%.3f");
	moddif |= ImGui::SliderFloat("Threshold 4", &params.getVec4("FilterThresholds").w, -1.0f, 1.0f, "%.3f");

	ImGui::Separator();

	moddif |= ImGui::SliderFloat("Inside Boundary", &params.getFloat("DecisionBoundary"), 0.0f, 1.0f, "%.3f");

	ImGui::Separator();

	ImGui::SliderFloat("Expected Foreground pixels tiles", &params.getFloat("ExpectedForegroundPixelBlocks", 1), 1.0f, 500.0f, "%.0fK");
	ImGui::SliderFloat("Expected Border pixels", &params.getFloat("ExpectedBorderPixels", 1), 0.0f, 1000.0f, "%.0fK");

	ImGui::Separator();

	displayStatusMsg();

	ImGui::Separator();
	ImGui::PushButtonRepeat(true);
	moddif |= ImGui::Button("Compute Segmentation", buttonSize);
	ImGui::PopButtonRepeat();

	return moddif;
}


void Backgrounds::allocSegmentationCascade(int width, int height, int count){

	if((int)cascade.size() == count+1 && cascade[0]->getWidth() == width && cascade[0]->getHeight() == height){
		return;
	}

	cascade = TextureVector();
	smooth_cascade = TextureVector();

	const GLenum FORMAT = GL_R16F;
	cascade.resize(count+1);
	smooth_cascade.resize(count+1);
	for (int k = 0; k < count+1; k++) {
		int s = 1 << k;
		float zero = 0.0f;
		cascade.at(k) = std::make_unique<Texture2D>("", &zero, width / s, height / s,
				FORMAT, GL_RED, GL_FLOAT, true);
		smooth_cascade.at(k) = std::make_unique<Texture2D>("", &zero, width / s, height / s,
				FORMAT, GL_RED, GL_FLOAT, true);
	}
}

bool Backgrounds::applySegmentation(VisualHullDepthMaps& depthmaps, int viewpoint) {
	bool overflow = false;
	const int local_size_x = DEPTHMAP_TILE_WIDTH, local_size_y = DEPTHMAP_TILE_WIDTH;

	const GLenum FORMAT = GL_R16F;
	const int cascade_count = params.getInt("FilterDownscale");

	const auto& segment = [&](CameraInfo& camData, glm::ivec2 groups, const TexturePtr& destTex){
		backgroundApplyShader.start();
		if(!params.getBool("UseBackgroundColors")){
			backgroundApplyShader.loadInt("UseBackgroundColors", false);
			backgroundApplyShader.loadInt("ColorsPaletteCount", params.getInt("ColorsPaletteCount"));
			for(int i=0; i<params.getInt("ColorsPaletteCount"); i++){
				std::string name = "ColorPalette[" + std::to_string(i) + "]";
				backgroundApplyShader.loadVec4(name, params.getVec4(name));
			}
		}else{
			backgroundApplyShader.loadInt("UseBackgroundColors", true);
		}
		backgroundApplyShader.loadVec4("thresholds", params.getVec4("FilterThresholds"));
		backgroundApplyShader.loadHandle("srcImage", camData.texture->getTextureHandle());
		backgroundApplyShader.loadHandle("backgroundImage", camData.background->getTextureHandle());
		glBindImageTexture(0, destTex->getID(), 0, GL_FALSE, 0, GL_WRITE_ONLY, FORMAT);
		glDispatchCompute(groups.x, groups.y, 1);
		glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
		glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_WRITE_ONLY, FORMAT);
		backgroundApplyShader.stop();
	};


	const auto& downscale = [&](glm::ivec2 groups, const TexturePtr& srcTex, const TexturePtr& destTex){
		backgroundDownscaleShader.start();
		srcTex->bindToTextureUnit(0);
		glBindImageTexture(0, destTex->getID(), 0, GL_FALSE, 0, GL_WRITE_ONLY, FORMAT);
		glDispatchCompute(groups.x, groups.y, 1);
		glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
		backgroundDownscaleShader.stop();
	};

	const auto& smooth = [&](glm::ivec2 groups, TexturePtr& srcTex, TexturePtr& destTex){
		backgroundSmoothShader.start();
		srcTex->bindToTextureUnit(0);
		glBindImageTexture(0, destTex->getID(), 0, GL_FALSE, 0, GL_WRITE_ONLY, FORMAT);
		glDispatchCompute(groups.x, groups.y, 1);
		glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
		backgroundSmoothShader.stop();
		std::swap(srcTex, destTex);
	};

	const auto& upscale = [&](glm::ivec2 groups, TexturePtr& srcTex, TexturePtr& destTex){
		backgroundUpscaleShader.start();
		destTex->bindToTextureUnit(0);
		srcTex->bindToTextureUnit(1);
		glBindImageTexture(0, destTex->getID(), 0, GL_FALSE, 0, GL_WRITE_ONLY, FORMAT);
		glDispatchCompute(groups.x, groups.y, 1);
		glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
		backgroundUpscaleShader.stop();
	};

	processedImages = 0;
	const auto& apply = [&](int i){
		CameraInfo& camData = dataManager.imageLODs[dataManager.segmentationPyramidLevel].cameras.at(i);

		if(!camData.texture){
			return;
		}
		processedImages++;
		int width = camData.width;
		int height = camData.height;
		allocSegmentationCascade(width, height, cascade_count);

		glm::ivec2 groups = glm::ivec2(width + local_size_x-1, height + local_size_y-1) / glm::ivec2(local_size_x, local_size_y);

        int max_pixels = 1;
        if(camData.background){
             // compute the segmentation based on a threshold

            segment(camData, groups, cascade.at(0));
            if(params.getBool("FilterSmoothApply")){
                smooth(groups, cascade.at(0), smooth_cascade.at(0));
            }

            for(int p=0; p<cascade_count; p++){
                int s = 1 << (p+1);
                max_pixels += s*s;
                groups = glm::ivec2(width/s + local_size_x-1, height/s + local_size_y-1) / glm::ivec2(local_size_x, local_size_y);

                downscale(groups, cascade.at(p), cascade.at(p+1));

                if(params.getBool("FilterSmoothDownscale")){
                    smooth(groups, cascade.at(p+1), smooth_cascade.at(p+1));
                }
            }
            for(int p=cascade_count-1; p >= 0; p--){
                int s = 1 << p;

                groups = glm::ivec2(width/s + local_size_x-1, height/s + local_size_y-1) / glm::ivec2(local_size_x, local_size_y);

                upscale(groups, cascade.at(p+1), cascade.at(p));
                if(params.getBool("FilterSmoothUpscale")){
                    smooth(groups, cascade.at(p), smooth_cascade.at(p));
                }
            }
        }else{
            // trust the provided alpha channel of the input images to take the decision
        }

		groups = glm::ivec2(width + local_size_x-1, height + local_size_y-1) / glm::ivec2(local_size_x, local_size_y);

		backgroundCopyShader.start();
		backgroundCopyShader.loadInt("camIndex", i);
        backgroundCopyShader.loadInt("UseSrcAlphaChannelAsDecision", int(camData.background == nullptr));
		backgroundCopyShader.loadFloat("DecisionBoundary", params.getFloat("DecisionBoundary") * max_pixels);

		backgroundCopyShader.loadHandle("srcImage", camData.texture->getTextureHandle());
		cascade.at(0)->bindToTextureUnit(1);
		backgroundCopyShader.loadHandle("dstImage", camData.texture->getImageHandle());

		glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, depthmaps.AtomicBlock.getID());
		glDispatchCompute(groups.x, groups.y, 1);

		glMemoryBarrier(GL_ALL_BARRIER_BITS);

		cascade.at(0)->unbindFromTextureUnit(1);
		backgroundCopyShader.stop();

		glCopyNamedBufferSubData(depthmaps.AtomicBlock.getID(), depthmaps.AtomicBlock.getID(), 0, (i+1)*8, 8);
		glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);

	};


	depthmaps.allocSpace(params.getFloat("ExpectedBorderPixels")*1000, params.getFloat("ExpectedForegroundPixelBlocks")*1000);
    dataManager.prepareUniformImageHandles();
	dataManager.prepareSceneUniforms();

	params.getInt("TotalForegroundPixels") = 0;
	params.getInt("TotalBorderPixels") = 0;


	Query& q1 = timers.at(0).push_back();
	q1.begin();
	if(viewpoint == -1){
		for(int i=0; i<nbCameras; i++){
			apply(i);
		}
	}else{
		apply(viewpoint);
	}
	q1.end();

	dataManager.prepareDebugBlock();

	Query& q2 = timers.at(1).push_back();
	q2.begin();
	const int* ptr = (const int*)glMapNamedBuffer(depthmaps.AtomicBlock.getID(), GL_READ_ONLY);
	int TotalForegroundPixels = ptr[0];
	int totalTiles = (TotalForegroundPixels + DEPTHMAP_TILE_SIZE-1) / DEPTHMAP_TILE_SIZE;
	glUnmapNamedBuffer(depthmaps.AtomicBlock.getID());


	if(totalTiles > dataManager.visualHullBuffers.tileDescriptors2D.getSize()){
		std::cout <<"Overflow detected: user must increase number of expected depth tiles. Needed: "
				<<totalTiles <<" / "
				<<  dataManager.visualHullBuffers.tileDescriptors2D.getSize()
				<<std::endl;
		overflow = true;
	}

	if(totalTiles > 0){
		if(SortDepthTilesByMortonOrder){
			//Reorder the 2D tiles in morton order
			TileDescriptor2D* descPtr = (TileDescriptor2D*)glMapNamedBuffer(dataManager.visualHullBuffers.tileDescriptors2D.getID(), GL_READ_WRITE);
			const int N = std::min(params.getInt("ExpectedForegroundPixelBlocks")*1000, totalTiles);
			std::vector<TileDescriptor2D> vec = std::vector<TileDescriptor2D>(descPtr, descPtr + N);
			std::sort(std::begin(vec), std::end(vec), [](const TileDescriptor2D& a, const TileDescriptor2D& b){
				if(a.camIndex != b.camIndex){
					return a.camIndex < b.camIndex;
				}
				int morton_a = m2D_e_magicbits<int32_t, int32_t>(a.tileCoords.x, a.tileCoords.y);
				int morton_b = m2D_e_magicbits<int32_t, int32_t>(b.tileCoords.x, b.tileCoords.y);
				return morton_a < morton_b;
			});
			std::copy_n(vec.begin(), N, descPtr);
			glUnmapNamedBuffer(dataManager.visualHullBuffers.tileDescriptors2D.getID());
		}

		writeOccupancyShader.start();
		writeOccupancyShader.loadInt("NumTiles", totalTiles);
		glDispatchCompute((totalTiles + 32 - 1) / 32, 1, 1);
		writeOccupancyShader.stop();

	}
	q2.end();

	dataManager.checkErrors();

	Query& q3 = timers.at(2).push_back();
	q3.begin();
	depthmaps.buildVAOs();
	q3.end();

	params.getInt("TotalForegroundPixelTiles") = depthmaps.TotalForegroundPixelTiles;
	params.getInt("TotalBorderPixels") = depthmaps.TotalBorderPixels;

	return overflow;
}

void Backgrounds::editMask(int viewpoint, glm::vec2 cursorNDCPos, float brushRadius, bool remove) {

	moddifiedImages.at(viewpoint) = true;

	TexturePtr& img = background_images.at(0).at(viewpoint);

	backgroundEditShader.start();
	backgroundEditShader.loadVec2("CursorNDCPos", cursorNDCPos);
	backgroundEditShader.loadFloat("BrushRadius", brushRadius);
	backgroundEditShader.loadFloat("value", remove ? 1.0f: 0.0f);
	backgroundEditShader.loadHandle("Image", img->getImageHandle());

	const int pixel_width = brushRadius * background_images.at(0).at(viewpoint)->getWidth();
	const int GROUP_WIDTH = 16;
	const int groups = (pixel_width + GROUP_WIDTH-1) / GROUP_WIDTH;

	glDispatchCompute(groups, groups, 1);
	glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);

	backgroundEditShader.stop();

	for(int imagePyramidLevel=1; imagePyramidLevel < dataManager.imagePyramidLevels; imagePyramidLevel++){
		downscale->apply(
			background_images.at(imagePyramidLevel-1).at(viewpoint),
			background_images.at(imagePyramidLevel).at(viewpoint));
	}

}

size_t Backgrounds::memUsage(bool showGui) {

	size_t s1 = 0;
	for(int k=0; k<dataManager.imagePyramidLevels; k++){
		for(int i=0; i<nbCameras; i++){
			s1 += background_images[k][i] ? background_images[k][i]->memUsage() : 0;
		}
	}
	size_t s2 = 0;
	for(int i=0; i<(int)silhouettes.size(); i++){
		s2 += silhouettes[i] ? silhouettes[i]->memUsage() : 0;
	}
	size_t s = s1 + s2;
	if(showGui && ImGui::TreeNode("Backgrounds", "Backgrounds (%s)", prettyPrintMem(s).c_str())){
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Background images: %s", prettyPrintMem(s1).c_str());
		if(silhouettes.size() > 0){
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "Silhouettes: %s", prettyPrintMem(s2).c_str());
		}
		ImGui::TreePop();
	}

	return s;
}

void Backgrounds::recombineSilhouettes(ImageLOD& imageLOD) {
	recombineSilhouettesShader.start();

	for(int i=0; i<nbCameras; i++){
		if(!background_images.at(0).at(i))continue;
		auto& tex = imageLOD.cameras.at(i).texture;
		recombineSilhouettesShader.loadHandle("Background", background_images.at(0).at(i)->getTextureHandle());
		recombineSilhouettesShader.loadHandle("Silhouette", silhouettes.at(i)->getTextureHandle());
		recombineSilhouettesShader.loadHandle("Tex", tex->getTextureHandle());
		recombineSilhouettesShader.loadHandle("Img", tex->getImageHandle());
		glm::ivec2 groups = glm::ivec2((tex->getWidth()+7) / 8, (tex->getHeight()+7) / 8);
		glDispatchCompute(groups.x, groups.y, 1);

	}

	recombineSilhouettesShader.stop();
}

void Backgrounds::makeBindless() {

	for(int i=0; i<dataManager.imagePyramidLevels; i++){
		for(int k=0; k < nbCameras; k++){
			auto& img = background_images.at(i).at(k);
			if(!img){
				std::cout <<"img " <<i <<" " <<k <<" is null " <<std::endl;
			}else{
				img->makeBindless();
				img->makeTextureHandleResident(true);
				img->makeImageHandleResident(true, GL_READ_WRITE);
				dataManager.imageLODs[i].cameras[k].background = img.get();
			}
		}
	}

}

