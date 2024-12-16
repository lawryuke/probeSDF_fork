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

#ifndef SEQUENCE_BACKGROUNDS_H_
#define SEQUENCE_BACKGROUNDS_H_

#include <functional>

#include "../rendering_base/openglObjects.h"
#include "../rendering_base/Parameters.h"
#include "../rendering_base/Camera.h"
#include "CPUCommonTypes.h"

#include "../rendering_base/AsyncLoader.h"
#include "../rendering_base/Texture2DArray.h"
#include "DownScale.h"

#include "DataManager.h"
#include "VisualHullDepthmap.h"

class Backgrounds {
public:
	GLenum BG_INTERNAL_FORMAT = GL_RGBA16F;
	GLenum BG_FORMAT = GL_RGBA;
	GLenum BG_TYPE = GL_HALF_FLOAT;

	Backgrounds(DataManager& imageLODs);
	virtual ~Backgrounds();

	bool updateGUI(const RenderingBase::Camera& camera, bool& generateBackgrounds, bool& loadBackgrounds);
	bool displayStatusMsg();

	void loadFromFile(const std::string& backgroundsDir, AsyncLoader& imageLoader, const DownScale& downscale);
	void computeFromSequence(const std::string& saveDir, const std::string& sequenceDir, AsyncLoader& imageLoader, const DownScale& downscale);

	bool applySegmentation(VisualHullDepthMaps& depthmaps, int viewpoint);

	void recombineSilhouettes(ImageLOD& imageLOD);

	void editMask(int viewpoint, glm::vec2 cursorNDCPos, float brushRadius, bool remove);

	const std::vector<std::unique_ptr<RenderingBase::Texture2D>>& getImages(int imagePyramidLevel) const {
		return background_images.at(imagePyramidLevel);
	}
	
	std::vector<std::unique_ptr<RenderingBase::Texture2D>>& getSilhouettes() {
		return silhouettes;
	}

	std::string getBackgroundsDir() const{
		const auto folder = std::filesystem::path(params.getString("Window#SceneConfigFile")).parent_path();
		std::string BackgroundsDir = params.getString("Window#BackgroundsDir");
		if(std::filesystem::path(BackgroundsDir).is_absolute()){
			return BackgroundsDir;
		}else{
			return folder.string() + "/" + params.getString("Window#BackgroundsDir");
		}
	}

	/**
	 * Initilizes the texture storage
	 */
	void setNbCameras(int nbCameras, bool hasSilhouettes) {
		this->nbCameras = nbCameras;

		background_images = std::vector<std::vector<std::unique_ptr<RenderingBase::Texture2D>>>(dataManager.imagePyramidLevels);

		for(int imagePyramidLevel=0; imagePyramidLevel < dataManager.imagePyramidLevels; imagePyramidLevel++){
			background_images[imagePyramidLevel] = std::vector<std::unique_ptr<RenderingBase::Texture2D>>(nbCameras);
		}

		if(hasSilhouettes){
			silhouettes = std::vector<std::unique_ptr<RenderingBase::Texture2D>>(nbCameras);
		}else{
			silhouettes = std::vector<std::unique_ptr<RenderingBase::Texture2D>>();
		}

		moddifiedImages = std::vector<bool>(nbCameras, false);
	}

	bool Loaded() const{
		return loaded;
	}

	int getNumCameras() const{
		return nbCameras;
	}

	size_t memUsage(bool showGui);

private:
	Backgrounds(const Backgrounds&) = delete;
	Backgrounds(Backgrounds&&) = delete;
	Backgrounds& operator=(const Backgrounds&) = delete;
	Backgrounds& operator=(Backgrounds&&) = delete;

	void openDialog();
	void makeBindless();

	TextureVector cascade = TextureVector();
	TextureVector smooth_cascade = TextureVector();
	void allocSegmentationCascade(int width, int height, int count);

	DataManager& dataManager;
	RenderingBase::Parameters params = RenderingBase::Parameters("BackgroundFilter");

	int processedImages = 0;
	int nbCameras = 0;
	std::vector<std::vector<std::unique_ptr<RenderingBase::Texture2D>>> background_images;
	std::vector<std::unique_ptr<RenderingBase::Texture2D>> silhouettes;
	std::vector<RenderingBase::QueryBuffer> timers;
	bool loaded = false;

	RenderingBase::Shader backgroundEditShader = RenderingBase::ShaderLoader::load("background/edit.cp");
	std::vector<bool> moddifiedImages;

	RenderingBase::Shader backgroundApplyShader = RenderingBase::ShaderLoader::load("background/apply.cp");
	RenderingBase::Shader backgroundSmoothShader = RenderingBase::ShaderLoader::load("background/smooth.cp");
	RenderingBase::Shader backgroundDownscaleShader = RenderingBase::ShaderLoader::load("background/downscale.cp");
	RenderingBase::Shader backgroundUpscaleShader = RenderingBase::ShaderLoader::load("background/upscale.cp");
	RenderingBase::Shader backgroundCopyShader = RenderingBase::ShaderLoader::load("background/copy.cp");
	RenderingBase::Shader writeOccupancyShader = RenderingBase::ShaderLoader::load("background/write2DOccupancyTexture.cp");

	RenderingBase::Shader recombineSilhouettesShader = RenderingBase::ShaderLoader::load("background/recombineSilhouettes.cp");

	const DownScale* downscale = nullptr;
};

#endif /* SEQUENCE_BACKGROUNDS_H_ */
