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

#include "Epoch.h"

#include <numeric>
#include <random>

Epoch::Epoch() {

}

Epoch::~Epoch() {

}

void Epoch::prepare(const ImageLOD& imageLOD, bool sparseMode, int camsPerBatch, int iteration, const glm::ivec4* (&activeCameras)[4]) {
	const int nbCams = (int)imageLOD.getNBCameras();

	currentBatch = 0;
	shuffledCameras = std::vector<int>();
	shuffledCameras.reserve(nbCams);
	batches = {};

	// add all the active cameras
	for(int camIndex=0; camIndex<nbCams; camIndex++){
		if(isCameraActive(*activeCameras[camIndex / 128], camIndex % 128)){
            if((sparseMode && imageLOD.depthTilesPerCameras.at(camIndex) > 0) || !sparseMode){
			    shuffledCameras.push_back(camIndex);
            }
		}
	}

	int activeCameraCount = (int)shuffledCameras.size();
    uint32_t seed = 123456 + iteration; // std::random_device{}();
	std::shuffle(shuffledCameras.begin(), shuffledCameras.end(), std::mt19937{seed});
	this->camsPerBatch = camsPerBatch = clamp(camsPerBatch, 1, activeCameraCount);

    if(sparseMode){
        // Count the number of 8x8 tiles that must be allocated
        std::vector<int> camerasSortedByNeededTiles(nbCams, 0);
        std::iota(camerasSortedByNeededTiles.begin(), camerasSortedByNeededTiles.end(), 0);
        std::sort(camerasSortedByNeededTiles.begin(), camerasSortedByNeededTiles.end(), [&imageLOD](int a, int b){
            return imageLOD.depthTilesPerCameras.at(a) > imageLOD.depthTilesPerCameras.at(b);
        });

        MAX_NEEDED_TILES = 0;
        for(int i=0; i<(int)camerasSortedByNeededTiles.size(); i++){
            int tiles = imageLOD.depthTilesPerCameras.at(camerasSortedByNeededTiles.at(i));
            if(i < camsPerBatch){
                MAX_NEEDED_TILES += tiles;
            }
        }
    }

    MAX_IMG_SIZE = ivec2(0);

	for(int i=0; i<activeCameraCount / camsPerBatch; i++){
		CamBatch batch = CamBatch{};
		batch.nbCams = camsPerBatch;
		int offset = i * camsPerBatch;

		for(int j=offset; j < offset+camsPerBatch; j++){
			const int camIndex = shuffledCameras.at(j);
			batch.camera_set[camIndex] = batch.cameras.size();
			batch.cameras.push_back(camIndex);

            batch.image_dims.push_back(imageLOD.cameras[camIndex].size());
            MAX_IMG_SIZE = max(MAX_IMG_SIZE, imageLOD.cameras[camIndex].size());

            if(sparseMode){
                const int tiles = imageLOD.depthTilesPerCameras.at(camIndex);
                batch.tiles_counts.push_back(tiles);
                batch.tile_descriptor_offsets.push_back(imageLOD.cumulatedDepthTilesPerCameras.at(camIndex));
                batch.tile_buffer_offsets.push_back(tiles);

                batch.tiles += tiles;
                batch.rays += batch.tiles * DEPTHMAP_TILE_SIZE;
            }else{
                batch.rays += imageLOD.cameras[camIndex].width * imageLOD.cameras[camIndex].height;
            }
		}
        if(sparseMode){
            std::exclusive_scan(batch.tile_buffer_offsets.begin(), batch.tile_buffer_offsets.end(), batch.tile_buffer_offsets.begin(), 0);
        }

		batches.push_back(batch);
	}

    MAX_IMG_SIZE = roundUp(MAX_IMG_SIZE, 8);

}
