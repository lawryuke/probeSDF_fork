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

#ifndef SEQUENCE_INSPECTION_H_
#define SEQUENCE_INSPECTION_H_

#include "../rendering_base/Parameters.h"
#include "../rendering_base/openglObjects.h"

#include "DifferentialRendering.h"
#include "DataManager.h"
#include "ReconstructionVolume.h"

class Inspection {
public:
	Inspection();
	virtual ~Inspection();

	void updateGUI(DataManager& dataManager);
	void render(DataManager& dataManager, const RenderingBase::Camera& camera, const int selectedCam);

//	void jacobianGUI(SparseGrid& sparseGrid, DifferentialRendering& differentialRendering);
	//void renderRaySamples(const RenderingBase::Camera& camera, SparseGrid& sparseGrid, DifferentialRendering& differentialRendering);

private:
	RenderingBase::Parameters params = RenderingBase::Parameters("Inspection");
	float renderWidth = 0.2f;
	glm::ivec2 textureSize = glm::ivec2(100);

	enum TexSelection {
		NONE = 0,
		VISUAL_HULL_OCCUPANCY_2D = 1,
		VISUAL_HULL_COMPRESSED_OCCUPANCY_2D = 2,
		TILE_OCCUPANCY_2D = 3,

		VOXELS_TSDF = 4,
        VOXELS_CURRENT_COLOR = 5,

		COARSE_OCCUPANCY = 6,
		FINE_OCCUPANCY = 7,
		OCTREE_COARSE_AND_FINE_OCCUPANCY = 8,

		MLP_A = 9,
		MLP_B = 10,
        MLP_C = 11,

        ENVMAP = 12,

		TEX_SELECTION_COUNT
	};
	enum BufferSelection {
		NO_BUFFER = 0,
		VISUAL_HULL_TILE_DESCRIPTORS,
		VISUAL_HULL_DEPTH,
		BORDER_PIXELS,
		BVH_NODES,
		SEGMENTS,
		TILE2D_DESCRIPTORS,
		TILES_2D,
		FINE_BLOCKS_DESCRIPTORS,
		FINE_BLOCKS_FREE_STACK,
		VOXEL_BLOCKS_DESCRIPTORS,
		VOXEL_BLOCKS_FREE_STACK,
		VOXELS_TO_CHANGE,
		COUNT
	};

	int selection = TexSelection::NONE;
	int page = 0;
    int dataBand = 0;
    bool squaredGrads = false;
    uint64_t selectedHandle = 0;
    int layer = 0;
    float multiplier = 1;
    glm::vec4 pixel_data = glm::vec4(0);

    int envmapSelectionType = 0;
    int envmapLayer = 0;
    int envmapSHCoeff = 0;
    int envmapFace = 0;

	int buffSelection = BufferSelection::NO_BUFFER;

	RenderingBase::VBO buffer = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);
	std::string text = "";
	glm::ivec2 mousePos = glm::ivec2();

	int selectedShader = 0;
	RenderingBase::Shader shader = RenderingBase::ShaderLoader::load("inspect/inspectBindlessTexture.vs", "inspect/inspectBindlessTexture.fs");
    RenderingBase::Shader envmap_shader = RenderingBase::ShaderLoader::load("inspect/inspectEnvmap.vs", "inspect/inspectEnvmap.fs");

	bool shouldRenderRaySamples = false;
	int x = 0;
	int y = 0;
	float depth = 1000;
	//RenderingBase::Shader raySampleShader = RenderingBase::ShaderLoader::load("inspect/raySample.vs", "inspect/raySample.gs", "inspect/raySample.fs");

	std::vector<char> prog_binary;

};

#endif /* SEQUENCE_INSPECTION_H_ */
