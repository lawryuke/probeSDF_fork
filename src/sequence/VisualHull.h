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

#ifndef SEQUENCE_VISUALHULL_H_
#define SEQUENCE_VISUALHULL_H_

#include "../rendering_base/openglObjects.h"
#include "../rendering_base/Camera.h"
#include "../rendering_base/Parameters.h"

#include <vector>

#include "DataManager.h"
#include "../rendering_base/Texture2DArray.h"
#include "DownScale.h"
#include "Backgrounds.h"
#include "ReconstructionVolume.h"
#include "VisualHullDepthmap.h"

class VisualHull {
public:
	VisualHull(DataManager& dataManager);
	virtual ~VisualHull();

	bool displayStatusMsg();
	void updateGUI(const RenderingBase::Camera &camera, Backgrounds& backgrounds, VisualHullDepthMaps& depthmaps, const DownScale& downscale, int selectedCameraIndex);
	void render(const RenderingBase::Camera &camera, const VisualHullDepthMaps& depthmaps);
	void render(int selectedCameraIndex, const glm::mat4 &canvas_transform,
			const VisualHullDepthMaps& depthmaps, bool RemoveDistortion, bool DrawBorder,
			bool DrawBorderBVH);

	bool raytracingOnBorders(const VisualHullDepthMaps& depthmaps);
	bool build2DOccupancyTextures(const VisualHullDepthMaps& depthmaps, const DownScale& downscale);
private:

	struct UniformData{
		int viewIndex;
		float centerProjDist;
		int NodeOffset;
		int SegmentOffset;
	};

	std::vector<UniformData> buildUniformsData(const std::vector<CameraInfo> &cameras, const VisualHullDepthMaps& depthmaps, int i);
	void raytracingOnBorders(const VisualHullDepthMaps& depthmaps, int i);

	RenderingBase::Parameters params = RenderingBase::Parameters("PointCloud");
	RenderingBase::Shader shader = RenderingBase::ShaderLoader::load(
			"visual_hull/point_cloud.vs", "visual_hull/point_cloud.fs");

	RenderingBase::Shader borderShader = RenderingBase::ShaderLoader::load(
			"visual_hull/border.vs", "visual_hull/border.gs", "visual_hull/border.fs");
	RenderingBase::Shader bvhShader = RenderingBase::ShaderLoader::load("visual_hull/bvh.vs", "visual_hull/bvh.gs", "visual_hull/bvh.fs");

	RenderingBase::Shader raytracingShader = RenderingBase::ShaderLoader::load("visual_hull/raytracingShader.cp");
	RenderingBase::Shader writeVisualHullMaskShader = RenderingBase::ShaderLoader::load("visual_hull/writeVisualHullMask.cp");

	DataManager& dataManager;
	std::vector<RenderingBase::QueryBuffer> timers;

};

#endif /* SEQUENCE_VISUALHULL_H_ */
