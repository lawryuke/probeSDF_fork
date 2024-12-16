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

#ifndef SEQUENCE_SEQUENCE_H_
#define SEQUENCE_SEQUENCE_H_

#include <string>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>

#include "../rendering_base/AsyncLoader.h"

#include "../glm/vec3.hpp"
#include "../glm/mat3x3.hpp"
#include "../glm/mat4x4.hpp"
#include "../glm/gtc/matrix_transform.hpp"

#include "../rendering_base/openglObjects.h"
#include "../rendering_base/Parameters.h"
#include "../rendering_base/Camera.h"
#include "../rendering_base/SharedContext.h"
#include "../rendering_base/Texture2D.h"
#include "SequenceLoader.h"
#include "AsyncTextureLoader.h"
#include "Backgrounds.h"
#include "CPUCommonTypes.h"
#include "DataManager.h"
#include "../rendering_base/Texture2DArray.h"
#include "DifferentialRendering.h"
#include "DownScale.h"
#include "VisualHull.h"
#include "Inspection.h"
#include "ReconstructionVolume.h"
#include "SparseGrid.h"
#include "VisualHullDepthmap.h"

class Sequence {
public:
	GLenum IMG_INTERNAL_FORMAT = GL_RGBA16F;
	GLenum IMG_FORMAT = GL_RGBA;
	GLenum IMG_TYPE = GL_HALF_FLOAT;


	Sequence(SequenceInfo sequenceInfo, SharedContext& sharedContext);
	virtual ~Sequence();

	void buildImagePyramid();
	void prepareVolume();
	void exportData();
	void updateUI(RenderingBase::Camera &camera);
    void ground_truth_mesh_gui(RenderingBase::Camera &camera);
	void render(RenderingBase::Camera &camera);
	void generateBackgrounds(const std::string &backgroundsDir);
	void loadBackgrounds(const std::string &backgroundsDir);
	void memUsage(bool showGui);

	void setTimestamp(int t);
	void loadImages();
	bool areImagesLoaded();
	bool optimize();
	int getCurrentLOD();
	float getProgress();

private:
	RenderingBase::Parameters params = RenderingBase::Parameters("Sequence");
	SequenceInfo sequenceInfo;

	void addCustomReplacements(std::unordered_map<std::string, std::string>& m){
        // Nothing to do
	}

	DataManager dataManager;
	bool dummy = SequenceLoader::loadHeaders([this](auto& m){
		addCustomReplacements(m);
	});

	RenderingBase::VAO gridFloor = RenderingBase::VAO();
	RenderingBase::Shader simpleShader = RenderingBase::ShaderLoader::load(
			"simple/simple.vs", "simple/simple.fs");

	std::vector<glm::vec3> camera_frustum_points;
	std::unique_ptr<RenderingBase::VAO> cameraFrustumsVAO = nullptr;
	RenderingBase::Shader cameraFrustumsShader = RenderingBase::ShaderLoader::load(
			"cameraFrustums/cameraFrustums.vs",
			"cameraFrustums/cameraFrustums.fs");

	RenderingBase::VAO imageBorderVAO = RenderingBase::VAO();
	RenderingBase::VAO quad = RenderingBase::VAO();
	RenderingBase::Shader quadShader = RenderingBase::ShaderLoader::load("quad/drawQuad.vs",
			"quad/drawQuad.fs");

	DownScale downscale = DownScale();

	std::unique_ptr<Backgrounds> backgrounds;

	AsyncLoader imageLoader = AsyncLoader();
	SharedContext& sharedContext;

	VisualHull visualHull = VisualHull(dataManager);
	ReconstructionVolume reconstructionVolume = ReconstructionVolume(dataManager);
	VisualHullDepthMaps depthmaps = VisualHullDepthMaps(dataManager, imageLoader);
	SparseGrid grid = SparseGrid(dataManager);
	DifferentialRendering differentialRendering = DifferentialRendering(dataManager, reconstructionVolume, &downscale);

	const int multiViewPrefetchCount = 0;
	AsyncTextureLoader asyncTexLoader = AsyncTextureLoader(dataManager.imageLODs, imageLoader, sharedContext, backgrounds);

	float volumePreparationTime = 0;

	bool NoInterface = false;//disable drawing interface elements
    bool NoFrustumLines = false;//disable drawing frustum lines
    bool NoCameraIDs = false;//disable drawing camera ids

	glm::ivec2 selectedPixel = glm::ivec2();
    glm::vec2 selectedPixelf = glm::vec2();
	glm::ivec2 selectedDepthTile = glm::ivec2();

	//data under mouse cursor
	glm::vec4 cursor_data = glm::vec4(0);
	RenderingBase::VBO cursor_buffer = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);


	void renderGridFloor(RenderingBase::Camera &camera);
	void renderCameraFrustums(RenderingBase::Camera &camera);
	void renderCameraFrustums2D(glm::mat4 canvas_transform);
	void drawMousePixelCoords(RenderingBase::Camera &camera,
			glm::mat4 canvas_transform);
	void drawCameraIDs(RenderingBase::Camera &camera);
	void drawCameraIDs2D(RenderingBase::Camera &camera,
			glm::mat4 canvas_transform, int selectedCameraIndex);
	void drawImageBorder(glm::mat4 canvas_transform);
	void drawCornerText(RenderingBase::Camera &camera);

	void drawImages(const std::vector<glm::mat4> &transforms, int viewpoint, glm::vec2 mousePos);
	void prepareCameras();

	void screenShot(const RenderingBase::Camera& cam, const std::string& exportPath);

	Inspection inspection;


    bool hideGTMesh = false;
    std::unique_ptr<RenderingBase::VAO> gt_mesh;
    vec4 gt_mesh_cursor3d = vec4(0.0f);
    mat3 gt_mesh_rotation = mat3(1.0f);
    vec3 gt_mesh_translation = vec3(0);
    float gt_mesh_scale = 1;
    RenderingBase::Shader gt_mesh_shader = RenderingBase::ShaderLoader::load("mesh/gt_mesh.vs","mesh/gt_mesh.fs");
    void renderGTMesh(int PROJECTION_TYPE, RenderingBase::Camera& camera, glm::mat4 canvas_transform, int selectedCamIndex, int RemoveDistortion);
    void computeGTMeshTransform(const std::vector<vec3> &keypoints);

    // whether the optim has started
    bool started = false;
};

#endif /* SEQUENCE_SEQUENCE_H_ */
