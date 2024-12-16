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

#ifndef SRC_SEQUENCE_DOWNSCALE_H_
#define SRC_SEQUENCE_DOWNSCALE_H_

#include "../rendering_base/openglObjects.h"
#include "../rendering_base/Texture2D.h"
#include "../rendering_base/Texture2DArray.h"
#include <memory>

#include "CPUCommonTypes.h"
#include "DataManager.h"

class DownScale {
public:
	DownScale();
	virtual ~DownScale();

	void apply(TexturePtr& src, TexturePtr& dest, bool raw2rgb=false) const;
	void applyUpscale(TexturePtr& src, TexturePtr& dest) const;


	//void apply(Texture2DArray& src, Texture2DArray& dest, int layer) const;
	//void apply(Texture2DArray& src, Texture2DArray& dest) const;

	int downscaleVisualHull(DataManager& dataManager, int dstLOD) const;
	int upscaleVisualHull(DataManager& dataManager, int dstLOD) const;

private:
	RenderingBase::Shader downscaleBindlessShader = RenderingBase::ShaderLoader::load("downscale/downscaleBindless.cp");
	RenderingBase::Shader upscaleBindlessShader = RenderingBase::ShaderLoader::load("downscale/upscaleBindless.cp");
	RenderingBase::Shader downscaleVisualHullShader = RenderingBase::ShaderLoader::load("downscale/downscaleVisualHull.cp");
	RenderingBase::Shader upscaleVisualHullShader = RenderingBase::ShaderLoader::load("downscale/upscaleVisualHull.cp");
};

#endif /* SRC_SEQUENCE_DOWNSCALE_H_ */
