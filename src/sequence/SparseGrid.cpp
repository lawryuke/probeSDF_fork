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

#include "SparseGrid.h"

#include "../imgui/imgui.h"
#include "CPUCommonTypes.h"
#include "../glm/gtx/string_cast.hpp"
#include "SceneReferenceFrame.h"

#include <random>

SparseGrid::SparseGrid(DataManager& dataManager) : dataManager(dataManager) {

	drawSparseGridBoxes_Shader.init_uniforms({"projectionView", "transform", "level", "color",
		"PROJECTION_TYPE", "canvas_transform", "selectedCamIndex", "RemoveDistortion"});

    drawEnvmapSparseGridBoxes_Shader.init_uniforms({"projectionView", "transform", "level", "color",
                "PROJECTION_TYPE", "canvas_transform", "selectedCamIndex", "RemoveDistortion"});

	cursor_buffer.storeData(nullptr, sizeof(glm::vec4), GL_STATIC_DRAW);

}

SparseGrid::~SparseGrid() {
}

void SparseGrid::init(vec3 minCorner, vec3 volumeExtents, float voxelSize) {
	auto& grid = dataManager.sparseGridData;

	grid.minCorner = minCorner;
	grid.volumeExtents = volumeExtents;
	grid.voxel_size = voxelSize;
	grid.voxels_per_side = ivec3(round(volumeExtents / voxelSize));
	grid.volumeExtents = vec3(grid.voxels_per_side) * voxelSize;

	grid.free_blocks_count_vector = std::vector<int>(3);
	for(int i=0; i<3; i++){
        grid.blockDescriptorLevel[i] = std::make_unique<BlockDescriptorLevel_CPU>();
		grid.blockDescriptorLevel[i]->capacity = 0;
		grid.blockDescriptorLevel[i]->compressedOccupancyTextureSide = 0;
		grid.blockDescriptorLevel[i]->free_blocks_count = &grid.free_blocks_count_vector[i];
	}

}

void SparseGrid::saveToDisk(std::basic_ostream<char>& f){
	auto& grid = dataManager.sparseGridData;

	for(int i=0; i<3; i++){
		auto& level = *grid.blockDescriptorLevel[i];
		level.compressedOccupancy.saveToDisk(f);
        level.inoutFlags.saveToDisk(f);
		if(i != 2){
			level.occupancy->saveToDisk(f);
		}
		if(i != 0){
			level.blocks.saveToDisk(f);
			level.free_blocks_array.saveToDisk(f);
		}
		f.write((const char*)&level.capacity, sizeof(int));
		f.write((const char*)&level.compressedOccupancyTextureSide, sizeof(int));
	}

    grid.tsdf->saveToDisk(f, true, GL_HALF_FLOAT, GL_R16F);
    grid.compressedOccupancyInterpolation.saveToDisk(f);

	f.write((const char*)&grid.voxels_per_side, sizeof(ivec3));
	f.write((const char*)&grid.voxel_size, sizeof(int));

	grid.free_blocks_count_buffer.saveToDisk(f);
	f.write((const char*)grid.free_blocks_count_vector.data(), sizeof(int) * 3);

    grid.features->saveToDisk(f, dataManager.getMLP_Surface_Feature_Bands());
    grid.angular_features->saveToDisk(f, dataManager.getMLP_Angular_Feature_Bands());

    dataManager.sparseGridData.mlp.saveToDisk(f);
}


void SparseGrid::loadFromDisk(std::basic_istream<char>& f, GridFileData& data,
                              const scene_params& scene_params, const EncodingData& encoding, GLuint gpuBuffID){
    // this is always called from the shared context, we don't want to make the resources resident
    const bool makeResident = false;

    data.params = scene_params;
    data.encoding = encoding;

	for(int i=0; i<3; i++){
        if(!data.blockDescriptorLevel[i]){
            data.blockDescriptorLevel[i] = std::make_unique<BlockDescriptorLevel_CPU>();
        }
		auto& level = *data.blockDescriptorLevel[i];
        level.compressedOccupancy.updateFromDisk(f, makeResident, gpuBuffID);
        level.inoutFlags.updateFromDisk(f, makeResident, gpuBuffID);
		if(i != 2){
            Texture3D::fillOrCreate(level.occupancy, f, true, gpuBuffID!=-1);
		}
		if(i != 0){
			level.blocks.updateFromDisk(f, makeResident, gpuBuffID);
			level.free_blocks_array.updateFromDisk(f, makeResident, gpuBuffID);
		}

		f.read((char*)&level.capacity, sizeof(int));
		f.read((char*)&level.compressedOccupancyTextureSide, sizeof(int));
	}

    Texture3D::fillOrCreate(data.tsdf, f, true, gpuBuffID!=-1);

    data.compressedOccupancyInterpolation.updateFromDisk(f, makeResident, gpuBuffID);

	f.read((char*)&data.voxels_per_side, sizeof(ivec3));
	f.read((char*)&data.params.voxelSize, sizeof(float));

    data.free_blocks_count_buffer.updateFromDisk(f, makeResident, gpuBuffID);
    data.free_blocks_count_vector = std::vector<int>(3);
    f.read((char*)data.free_blocks_count_vector.data(), sizeof(int) * 3);

    if(!data.features){
        data.features = std::make_unique<FeaturesCPU>();
    }
    if(!data.angular_features){
        data.angular_features = std::make_unique<AngularFeaturesCPU>();
    }

    data.features->loadFromDisk(f, divUp(encoding.MLP_SURFACE_FEATURES, 4), makeResident, gpuBuffID);
    data.angular_features->loadFromDisk(f, divUp(encoding.MLP_ANGULAR_FEATURES, 4), makeResident, gpuBuffID);

    data.mlp.loadFromDisk(f, makeResident, gpuBuffID);

    glFinish(); // Don't forget this to make the data available to the main thread
    data.uploaded.test_and_set(); // Indicate that we have finished loading the data
    data.uploaded.notify_one();

}


void SparseGrid::loadToMainThread(GridFileData& data){
	auto& grid = dataManager.sparseGridData;

	grid.minCorner = data.params.minCorner;
	grid.volumeExtents = data.params.extent;

    std::swap(grid.blockDescriptorLevel[0], data.blockDescriptorLevel[0]);
    std::swap(grid.blockDescriptorLevel[1], data.blockDescriptorLevel[1]);
    std::swap(grid.blockDescriptorLevel[2], data.blockDescriptorLevel[2]);

    std::swap(grid.compressedOccupancyInterpolation, data.compressedOccupancyInterpolation);
    std::swap(grid.tsdf, data.tsdf);
    std::swap(grid.features, data.features);
    std::swap(grid.angular_features, data.angular_features);

    grid.voxels_per_side = data.voxels_per_side;
    grid.voxel_size = data.params.voxelSize;

    std::swap(grid.free_blocks_count_vector, data.free_blocks_count_vector);
    std::swap(grid.free_blocks_count_buffer, data.free_blocks_count_buffer);

	for(int i=0; i<3; i++){
		auto& level = *grid.blockDescriptorLevel[i];
        level.compressedOccupancy.makeBufferResident(GL_READ_WRITE, true);
        level.inoutFlags.makeBufferResident(GL_READ_WRITE, true);
		if(i != 2){
			level.occupancy->makeTextureHandleResident(true, true);
			level.occupancy->makeImageHandleResident(true, GL_READ_WRITE, true);
		}
		if(i != 0){
            level.blocks.makeBufferResident(GL_READ_WRITE, true);
            level.free_blocks_array.makeBufferResident(GL_READ_WRITE, true);
		}
		level.free_blocks_count = nullptr;
	}

    grid.tsdf->makeTextureHandleResident(true, true);
    grid.tsdf->makeImageHandleResident(true, GL_READ_WRITE, true);

    grid.compressedOccupancyInterpolation.makeBufferResident(GL_READ_WRITE, true);
    grid.free_blocks_count_buffer.makeBufferResident(GL_READ_WRITE, true);

    std::swap(grid.mlp.mlp_buffer, data.mlp.mlp_buffer);
    std::swap(grid.mlp.color_correct_buffer, data.mlp.color_correct_buffer);
    std::swap(grid.mlp.camera_latent_codes_buffer, data.mlp.camera_latent_codes_buffer);

    grid.mlp.mlp_buffer.makeBufferResident(GL_READ_WRITE, true);
    grid.mlp.color_correct_buffer.makeBufferResident(GL_READ_WRITE, true);
    grid.mlp.camera_latent_codes_buffer.makeBufferResident(GL_READ_WRITE, true);
    grid.features->makeResident(divUp(data.encoding.MLP_SURFACE_FEATURES, 4));
    grid.angular_features->makeResident(divUp(data.encoding.MLP_ANGULAR_FEATURES, 4));

    // main thread final setup
    dataManager.encodingData = data.encoding;
    dataManager.getReconstructionVolumeMinCorner() = data.params.minCorner;
    dataManager.getReconstructionVoxelSize() = data.params.voxelSize;
    dataManager.getReconstructionVolumeExtent() = data.params.extent;

    dataManager.currentIteration = data.params.currentIteration;
    dataManager.currentLOD = data.params.currentLOD;

    SceneReferenceFrame::setAll(data.params.ScaleMatrix, data.params.RotationEuler, data.params.Translation, data.params.SceneScale, data.params.exposure);
    dataManager.imageLODs = std::vector<ImageLOD>(dataManager.imagePyramidLevels);

}

void SparseGrid::updateGUI() {

	if(!dataManager.sparseGridData.initialized){
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Sparse Grid is not initialized");
		DrawBoxes = false;
	}else{
		ImGui::SliderInt("Selected Level", &DisplayedGridLevel, 0, 2);
		ImGui::Checkbox("Draw boxes", &DrawBoxes);

        if(dataManager.useEnvmap()){
            ImGui::Checkbox("Draw envmap boxes", &DrawEnvmapBoxes);
        }

//		const auto& svo = dataManager.svoBuffers.svo;
//		const int selectedLevel = std::min(DisplayedSparseGridLevel, (int)svo.currentMaxDepth);
//		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Octree stats at level %i:", selectedLevel);
//		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Leaves: %i", svo.levels_info->array[selectedLevel].leaves);
//		const std::string memsize = RenderingBase::prettyPrintMem(svo.levels[selectedLevel].allocated_blocks * sizeof(OctreeBlock));
//		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Allocated blocks: %" PRId64 " (%s)", svo.levels[selectedLevel].allocated_blocks, memsize.c_str());
	}

	DisplayedGridLevel = clamp(DisplayedGridLevel, 0, 2);

}

void SparseGrid::drawBoxes(const RenderingBase::Camera& camera){
	if((!DrawBoxes && !DrawEnvmapBoxes) || !dataManager.sparseGridData.initialized){
		return;
	}

	dataManager.prepareSceneUniforms({});
	dataManager.prepareDebugBlock();

	auto& sparseGridData = dataManager.sparseGridData;

    if(DrawBoxes){
        drawSparseGridBoxes_Shader.start();
        drawSparseGridBoxes_Shader.loadMat4("projectionView", camera.getProjectionViewMatrix());
        drawSparseGridBoxes_Shader.loadMat4("transform", glm::mat4(1.0f));
        drawSparseGridBoxes_Shader.loadInt("level", DisplayedGridLevel);
        drawSparseGridBoxes_Shader.loadVec4("color", glm::vec4(1, 0, 0, 1));
        drawSparseGridBoxes_Shader.loadInt("PROJECTION_TYPE", RENDER_PROJECTION_TYPE::PROJECT_ON_3D_CANVAS);

        int count;
        if(DisplayedGridLevel == 0){
            count = sparseGridData.blockDescriptorLevel[1]->capacity;
        }else if(DisplayedGridLevel == 1){
            count = sparseGridData.blockDescriptorLevel[2]->capacity;
        }else{
            count = sparseGridData.getAllocatedVoxels();
        }

        RenderingBase::VAO vao;
        vao.bind();
        glDrawArrays(GL_POINTS, 0, count);
        vao.unbind();

        drawSparseGridBoxes_Shader.stop();
    }

    if(DrawEnvmapBoxes){
        drawEnvmapSparseGridBoxes_Shader.start();
        drawEnvmapSparseGridBoxes_Shader.loadMat4("projectionView", camera.getProjectionViewMatrix());
        drawEnvmapSparseGridBoxes_Shader.loadMat4("transform", glm::mat4(1.0f));
        drawEnvmapSparseGridBoxes_Shader.loadInt("level", DisplayedGridLevel);
        drawEnvmapSparseGridBoxes_Shader.loadVec4("color", glm::vec4(1, 0, 0, 1));
        drawEnvmapSparseGridBoxes_Shader.loadInt("PROJECTION_TYPE", RENDER_PROJECTION_TYPE::PROJECT_ON_3D_CANVAS);

        int count;
        if(DisplayedGridLevel == 0){
            count = dataManager.envmapData->num_occupancy_tiles;
        }else if(DisplayedGridLevel == 1){
            count = dataManager.envmapData->num_voxel_tiles;
        }else{
            count = dataManager.envmapData->num_voxel_tiles*64;
        }

        glDisable(GL_CULL_FACE);
        RenderingBase::VAO vao;
        vao.bind();
        glDrawArrays(GL_POINTS, 0, count);
        vao.unbind();
        glEnable(GL_CULL_FACE);

        drawEnvmapSparseGridBoxes_Shader.stop();
    }

	dataManager.checkErrors();
}

void SparseGrid::drawBoxes(int selectedCameraIndex, const glm::mat4& canvas_transform, bool RemoveDistortion) {
	if(!DrawBoxes || !dataManager.sparseGridData.initialized){
		return;
	}

	dataManager.prepareSceneUniforms({});
	dataManager.prepareDebugBlock();

	auto& sparseGridData = dataManager.sparseGridData;

	drawSparseGridBoxes_Shader.start();
	drawSparseGridBoxes_Shader.loadInt("level", DisplayedGridLevel);
	drawSparseGridBoxes_Shader.loadVec4("color", glm::vec4(1, 0, 0, 1));
	drawSparseGridBoxes_Shader.loadInt("PROJECTION_TYPE", RENDER_PROJECTION_TYPE::PROJECT_ON_2D_CANVAS);
	drawSparseGridBoxes_Shader.loadMat4("canvas_transform", canvas_transform);
	drawSparseGridBoxes_Shader.loadInt("selectedCamIndex", selectedCameraIndex);
	drawSparseGridBoxes_Shader.loadInt("RemoveDistortion", RemoveDistortion);

	RenderingBase::VAO vao;
	vao.bind();
	glDrawArrays(GL_POINTS, 0, sparseGridData.blockDescriptorLevel[DisplayedGridLevel]->capacity);
	vao.unbind();

	drawSparseGridBoxes_Shader.stop();

	dataManager.checkErrors();
}

void SparseGrid::allocateOccupancy(ivec3 voxels_per_side, int coarseBlocks, int fineBlocks){

	auto& sparseGrid = dataManager.sparseGridData;

	const ivec3 coarseDims = ivec3(max3(divUp(voxels_per_side, 16)));
	const ivec3 fineDims = ivec3((int)ceil(cbrt(coarseBlocks))) * 4;
	const ivec3 voxelDims = ivec3((int)ceil(cbrt(fineBlocks))) * 4;

	const int compressedOccupancyCoarse = divUp(coarseDims.x, 4) * divUp(coarseDims.y, 4) * divUp(coarseDims.z, 4);
	const int compressedOccupancyFine = divUp(fineDims.x, 4) * divUp(fineDims.y, 4) * divUp(fineDims.z, 4);
	const int compressedOccupancyVoxels = divUp(voxelDims.x, 4) * divUp(voxelDims.y, 4) * divUp(voxelDims.z, 4);
    const int numVoxels = voxelDims.x * voxelDims.y * voxelDims.y;
    const int numTiles = numVoxels / 64;

	std::cout <<"Allocating Coarse Occupancy: " <<coarseDims.x <<"x" <<coarseDims.y <<"x" <<coarseDims.z <<" | ";
	std::cout <<"Compressed Coarse Occupancy: " <<divUp(coarseDims.x, 4) <<"x" <<divUp(coarseDims.y, 4) <<"x" <<divUp(coarseDims.z, 4) <<" " <<std::endl;

	std::cout <<"Allocating Fine Occupancy: " <<fineDims.x <<"x" <<fineDims.y <<"x" <<fineDims.z <<" | ";
	std::cout <<"Compressed Fine Occupancy: " <<divUp(fineDims.x, 4) <<"x" <<divUp(fineDims.y, 4) <<"x" <<divUp(fineDims.z, 4) <<" " <<std::endl;

    const auto initFreeBlocksArray = [](int count){
        std::vector<int> array;
        array.reserve(count);
        for(int i=0; i<count; i++){
            array.push_back(count-1-i);
        }
        return array;
    };

    const auto allocLevel = [&initFreeBlocksArray, &sparseGrid](ivec3 texS, int buffS, int lvl){
	    const ivec4 negative_one = ivec4(-1);
        const uvec4 zero = uvec4(0);

        BlockDescriptorLevel_CPU& level = *sparseGrid.blockDescriptorLevel[lvl];

        if(lvl != 2){
            level.occupancy = std::make_unique<Texture3D>(
                    texS.x, texS.y, texS.z,
                    GL_R32I, GL_RED_INTEGER, GL_INT, true, &negative_one, true);

            level.occupancy->createBindlessHandles();
            level.occupancy->makeTextureHandleResident(true);
            level.occupancy->makeImageHandleResident(true, GL_READ_WRITE);
        }

        level.compressedOccupancy.storeData(nullptr, buffS, GL_MAP_READ_BIT, true);
        level.compressedOccupancy.clearData(GL_RG32UI, GL_RG, GL_UNSIGNED_INT, &zero);
        level.inoutFlags.storeData(nullptr, buffS, GL_MAP_READ_BIT, true);
        level.inoutFlags.clearData(GL_RG32UI, GL_RG, GL_UNSIGNED_INT, &zero);

        if(lvl != 0){
            level.blocks.storeData(nullptr, buffS, GL_MAP_READ_BIT, true);
            level.blocks.clearData(GL_RGBA32UI, GL_RGBA, GL_UNSIGNED_INT, &negative_one);
            level.free_blocks_array.storeData(initFreeBlocksArray(buffS).data(), buffS, GL_MAP_READ_BIT);
            *level.free_blocks_count = buffS;
        }

        level.capacity = buffS;
        level.compressedOccupancyTextureSide = divUp(texS.x, 4);
    };

    allocLevel(coarseDims, compressedOccupancyCoarse, 0);
    allocLevel(fineDims, compressedOccupancyFine, 1);
    allocLevel(voxelDims, compressedOccupancyVoxels, 2);

	sparseGrid.compressedOccupancyInterpolation.storeData(nullptr, compressedOccupancyVoxels, GL_MAP_READ_BIT, true, true);
    sparseGrid.visibilityCounters.storeData(nullptr, numVoxels, GL_MAP_READ_BIT, true, true);

    sparseGrid.frustumTileVisibility.storeData(nullptr, divUp(numTiles, 32), GL_MAP_READ_BIT, true, true);

    sparseGrid.fineOccupancyNeighbors1 = std::make_unique<Texture3D>(fineDims.x, fineDims.y, fineDims.z,
                                                                   GL_RGBA32I, GL_RGBA, GL_INT,
                                                                   false,
                                                                   nullptr, true);
    sparseGrid.fineOccupancyNeighbors2 = std::make_unique<Texture3D>(fineDims.x, fineDims.y, fineDims.z,
                                                                   GL_RGBA32I, GL_RGBA, GL_INT,
                                                                   false,
                                                                   nullptr, true);

    sparseGrid.fineOccupancyNeighbors1->createBindlessHandles();
    sparseGrid.fineOccupancyNeighbors1->makeTextureHandleResident(true);
    sparseGrid.fineOccupancyNeighbors1->makeImageHandleResident(true, GL_READ_WRITE);
    sparseGrid.fineOccupancyNeighbors2->createBindlessHandles();
    sparseGrid.fineOccupancyNeighbors2->makeTextureHandleResident(true);
    sparseGrid.fineOccupancyNeighbors2->makeImageHandleResident(true, GL_READ_WRITE);

	sparseGrid.writeSparseGridInfo();

}

void SparseGrid::allocateFeatures(bool init) {
    auto& f = dataManager.sparseGridData;

    f.features = std::make_unique<FeaturesCPU>();
    f.angular_features = std::make_unique<AngularFeaturesCPU>();

    const vec4 zero = vec4(0);

    for(int i=0; i < dataManager.getMLP_Surface_Feature_Bands(); i++){
        const int count = dataManager.sparseGridData.getAllocatedOccupancyBlocks() * 256 * 3;
        f.features->features[i].storeData(nullptr, count, GL_MAP_READ_BIT, true, !init);
        f.features->features16f[i].storeData(nullptr, count, GL_MAP_READ_BIT, true, !init);
        f.features->features_adam_g1[i].storeData(nullptr, count, GL_MAP_READ_BIT, true, true);
        f.features->features_adam_g2[i].storeData(nullptr, count, GL_MAP_READ_BIT, true, true);
        f.features->features_grads[i].storeData(nullptr, count, GL_MAP_READ_BIT, true, true);

        if(init){
            vec4 initVal = vec4(.5f);
            f.features->features[i].clear(GL_RGBA32F, GL_RGBA, GL_FLOAT, &initVal);
            f.features->features16f[i].clear(GL_RGBA16F, GL_RGBA, GL_FLOAT, &initVal);
        }
    }

    const int sh_order = dataManager.getAngularFeaturesSHOrder();
    const int sh_coeffs = sh_order * sh_order;
    for(int i=0; i < dataManager.getMLP_Angular_Feature_Bands(); i++){
        const vec4 initVal = vec4(.05f);
        const fvec4 initVal16f = f16vec4(initVal);
        const int coarse_blocks = dataManager.sparseGridData.getAllocatedOccupancyBlocks();
        const int tex_width = ceil(sqrt(coarse_blocks));

        const int count = coarse_blocks * sh_coeffs * 8;
        f.angular_features->features[i].storeData(nullptr, count, GL_MAP_READ_BIT, true, true);
        f.angular_features->features16f[i].storeData(nullptr, count, GL_MAP_READ_BIT, true, true);
        f.angular_features->features_adam_g1[i].storeData(nullptr, count, GL_MAP_READ_BIT, true, true);
        f.angular_features->features_adam_g2[i].storeData(nullptr, count, GL_MAP_READ_BIT, true, true);
        f.angular_features->features_grads[i].storeData(nullptr, count, GL_MAP_READ_BIT, true, true);
        f.angular_features->packed_features16f[i] = std::make_unique<Texture3D>(
                tex_width*2, tex_width*2, sh_coeffs*2,
                GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT,
                true, nullptr, true,
                GL_NEAREST, GL_LINEAR, GL_CLAMP_TO_EDGE);
        f.angular_features->packed_features16f[i]->createBindlessHandles();
        f.angular_features->packed_features16f[i]->makeImageHandleResident(true, GL_READ_WRITE);
        f.angular_features->packed_features16f[i]->makeTextureHandleResident(true);

    }
}


