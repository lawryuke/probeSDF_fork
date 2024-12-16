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

#ifndef SRC_SEQUENCE_SPARSEGRID_H_
#define SRC_SEQUENCE_SPARSEGRID_H_

#include "../rendering_base/openglObjects.h"
#include "../../resources/shaders/common/GPUCommonTypes.h"
#include "../rendering_base/BindlessBuffer.h"
#include "../rendering_base/Camera.h"
#include "../rendering_base/Texture2D.h"
#include "../rendering_base/Parameters.h"
#include "DataManager.h"

#include <memory>

class SparseGrid {
public:
	SparseGrid(DataManager& dataManager);
	virtual ~SparseGrid();

	void init(vec3 minCorner, vec3 volumeExtents, float volumeSize);
	void saveToDisk(std::basic_ostream<char>& f);

	struct GridFileData{
        scene_params params;
        EncodingData encoding;

        ivec3 voxels_per_side;

        std::vector<int> free_blocks_count_vector;
        BindlessBuffer<int> free_blocks_count_buffer;

        std::unique_ptr<BlockDescriptorLevel_CPU> blockDescriptorLevel[3];
        BindlessBuffer<uint64_t> compressedOccupancyInterpolation;
        std::unique_ptr<Texture3D> tsdf;
        std::unique_ptr<FeaturesCPU> features;
        std::unique_ptr<AngularFeaturesCPU> angular_features;
        MLPCPU mlp;

        std::atomic_flag uploaded = {};
        double copy_time_ms = 0.0f;
        bool isBeingUploaded = false;
	};

	void loadFromDisk(std::basic_istream<char>& f, GridFileData& data, const scene_params& scene_params, const EncodingData& encoding, GLuint gpuBuffID);
	void loadToMainThread(GridFileData& data);
	void allocateOccupancy(ivec3 voxels_per_side, int coarseBlocks, int fineBlocks);

    void allocateFeatures(bool init);

	void updateGUI();
	void drawBoxes(const RenderingBase::Camera& camera);
	void drawBoxes(int selectedCameraIndex, const glm::mat4& canvas_transform, bool RemoveDistortion);

	int DisplayedGridLevel = 0;
private:
	RenderingBase::Parameters params = RenderingBase::Parameters("SparseGrid");
	DataManager& dataManager;

	bool DrawBoxes = false;
    bool DrawEnvmapBoxes = false;

	//data under mouse cursor
	glm::vec4 cursor_data = glm::vec4(0);
	RenderingBase::VBO cursor_buffer = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);

    RenderingBase::Shader drawSparseGridBoxes_Shader = RenderingBase::ShaderLoader::load("sparseGrid/node.vs", "sparseGrid/node.gs", "sparseGrid/node.fs");
    RenderingBase::Shader drawEnvmapSparseGridBoxes_Shader = RenderingBase::ShaderLoader::load("sparseGrid/envmapNode.vs", "sparseGrid/envmapNode.gs", "sparseGrid/envmapNode.fs");

};

#endif /* SRC_SEQUENCE_SPARSEGRID_H_ */
