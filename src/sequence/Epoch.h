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

#ifndef SEQUENCE_EPOCH_H_
#define SEQUENCE_EPOCH_H_

#include <vector>
#include <unordered_map>
#include "CPUCommonTypes.h"

struct CamBatch{
	int nbCams;//number of cameras in the batch
	int tiles;//number of 2d tiles in the batch
	int64_t rays;//number of rays in the batch
	std::unordered_map<int, int> camera_set; // maps each camera ID with its position in the list below.
	std::vector<int> cameras;                   // indices of the cameras
	std::vector<int> tiles_counts;             // number of tiles per camera
	std::vector<int> tile_descriptor_offsets;  // where to read the tile descriptors
	std::vector<int> tile_buffer_offsets;      // where to read and write in the tile buffers
    std::vector<ivec2> image_dims;             // size of the images
};

class Epoch {
public:
	Epoch();
	virtual ~Epoch();

	bool nextBatch(){
		return (++currentBatch) < (int)batches.size();
	}
	void prepare(const ImageLOD& imageLOD, bool sparseMode, int camsPerBatch, int iteration, const glm::ivec4* (&activeCameras)[4]);

	const CamBatch& getCurrentBatch() const{
		return batches.at(currentBatch);
	}

	int getNumBatches() const{
		return (int)batches.size();
	}

	std::vector<int> shuffledCameras;
	std::vector<CamBatch> batches;
	int currentBatch = 0;
	int MAX_NEEDED_TILES = 0;
    ivec2 MAX_IMG_SIZE; // max of the image sizes, rounded up to the nearest multiple of 8
    int camsPerBatch = 0;

};

#endif /* SEQUENCE_EPOCH_H_ */
