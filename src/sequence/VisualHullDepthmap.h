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

#ifndef SRC_SEQUENCE_DEPTHMAP_H_
#define SRC_SEQUENCE_DEPTHMAP_H_

#include "../rendering_base/openglObjects.h"
#include "CPUCommonTypes.h"
#include "../rendering_base/AsyncLoader.h"
#include "../rendering_base/Texture2DArray.h"
#include "FastBVH.h"

#include <mutex>
#include <condition_variable>
#include <atomic>

#include "DataManager.h"
#include "../rendering_base/BindlessBuffer.h"

class VisualHullDepthmap;

struct BorderData{
	//The following buffers are shared among all the depthmaps
	BindlessBuffer<BVHNode>& bvhNodes;
	BindlessBuffer<segment>& segments;
	BindlessBuffer<BorderPoint>& borderPixels;

	int NodeOffset=0;//Number of nodes to skip at the start of the buffer
	int NodeCount=0;//Number of nodes for that depthmap
	int SegmentOffset=0;//Number of segments to skip at the start of the buffer
	int SegmentCount=0;//Number of segments for that depthmap
	int BorderPixelOffset=0;//Number of BorderPoints to skip at the start of the buffer;
	int BorderPixels=0;//Number of BorderPoints for the depthmap

};

struct PixelInfo{
	//The following buffers are shared among all the depthmaps
	BindlessBuffer<TileDescriptor2D>& tileDescriptors2D;//An array of DepthTileDescriptors
	BindlessBuffer<float>& tiles_depth2D;//An array of DepthPixels
	int ForegroundPixels=0;//Number of DepthPixels for the depthmap
	int ForegroundPixelsOffset=0;//Number of DepthPixels to skip at the start of the foregroundPixelsBlock buffer
	int DepthTiles=0;//How many depth tiles in that image
	int DepthTilesOffset=0;//How many depth tiles in the previous images
};

/**
 * Contains data necessary to compute the visual hull.
 * Once computed, it can be discarded.
 */
class VisualHullDepthMaps {
public:
	VisualHullDepthMaps(DataManager& dataManager, AsyncLoader& asyncLoader);
	virtual ~VisualHullDepthMaps();
	void init();
	void allocSpace(int maxExpectedBorderPixels, int maxExpectedDepthTiles);
	bool buildVAOs();

	std::vector<VisualHullDepthmap> depthmaps;

	DataManager& dataManager;

	RenderingBase::VBO AtomicBlock = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);//2 values per depthmap {ForegroundPixelOffset, BorderPixelOffset}

	int TotalForegroundPixels=0;
	int TotalForegroundPixelTiles=0;
	int TotalBorderPixels=0;

	int maxExpectedBorderPixels = 0;
	int maxExpectedForegroundPixels = 0;
	int maxExpectedDepthTiles = 0;

	int getNbCameras() const{
		return nbCameras;
	}

	size_t memUsage(bool showGui);

private:
	int nbCameras=0;
	AsyncLoader& asyncLoader;

//	void* borderPtr = nullptr;

};

class VisualHullDepthmap {
public:

	VisualHullDepthmap(BorderData borderData, PixelInfo pixelData);
	virtual ~VisualHullDepthmap();

	VisualHullDepthmap(const VisualHullDepthmap&) = delete;
	VisualHullDepthmap& operator=(const VisualHullDepthmap&) = delete;

	VisualHullDepthmap(VisualHullDepthmap&&);
	VisualHullDepthmap& operator=(VisualHullDepthmap&&) = delete;

	void buildBorderBVH(AsyncLoader& imageLoader, const CameraInfo& camData, const std::vector<BorderPoint>& borders);
	void waitForBVH();
	void buildVAOs();

	std::atomic_bool finished_bvh = false;
	std::unique_ptr<FastBVH> fastBVH;

	BorderData borderData;
	PixelInfo pixelData;

	RenderingBase::VAO bvhNodesVAO;
	RenderingBase::VAO borderSegmentsVAO;
	RenderingBase::VAO foregroundPixelsVAO;
private:
	mutable std::mutex mutex;
	std::condition_variable condition;



};

#endif /* SRC_SEQUENCE_DEPTHMAP_H_ */
