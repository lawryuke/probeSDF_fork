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

#include "VisualHullDepthmap.h"

#include <mutex>

#include "FastBVH.h"

#include "../glm/gtx/string_cast.hpp"

static std::mutex printMtx;

VisualHullDepthmap::VisualHullDepthmap(BorderData borderData, PixelInfo pixelData) : borderData(borderData), pixelData(pixelData) {

}

VisualHullDepthmap::~VisualHullDepthmap() {
}


VisualHullDepthmap::VisualHullDepthmap(VisualHullDepthmap&& other) : borderData(other.borderData), pixelData(other.pixelData) {

}

static std::function<AABB(const segment&)> makeBox = [](const segment& s){
	auto box = AABB{glm::min(s.a, s.b), glm::max(s.a, s.b)};

	const float eps = 1.0E-4;
	box.minCorner -= glm::vec2(eps);
	box.maxCorner += glm::vec2(eps);

	return box;
};

void VisualHullDepthmap::buildBorderBVH(AsyncLoader& imageLoader, const CameraInfo& camData, const std::vector<BorderPoint>& borders) {

	fastBVH = nullptr;//We must delete it on the main thread
	finished_bvh = false;
	std::function<void()> f = [&](){

//		auto t0 = std::chrono::system_clock::now();

		std::unique_lock < std::mutex > lock(mutex);

		std::vector<segment> segments;
		for (int i = 0; i < this->borderData.BorderPixels; i++) {
			glm::vec4 uv_viewpoint_type = borders.at(i + this->borderData.BorderPixelOffset).uv_viewpoint_type;

			glm::vec2 c = glm::vec2(uv_viewpoint_type.x, uv_viewpoint_type.y);

			const float d = 1.0f/4.0f;

			glm::vec2 c0 = c + glm::vec2(-0.5, +0.5) + glm::vec2(0, -d);
			glm::vec2 c1 = c + glm::vec2(-0.5, -0.5) + glm::vec2(0, +d);
			glm::vec2 c2 = c + glm::vec2(-0.5, -0.5) + glm::vec2(+d, 0);
			glm::vec2 c3 = c + glm::vec2(+0.5, -0.5) + glm::vec2(-d, 0);
			glm::vec2 c4 = c + glm::vec2(+0.5, -0.5) + glm::vec2(0, +d);
			glm::vec2 c5 = c + glm::vec2(+0.5, +0.5) + glm::vec2(0, -d);
			glm::vec2 c6 = c + glm::vec2(+0.5, +0.5) + glm::vec2(-d, 0);
			glm::vec2 c7 = c + glm::vec2(-0.5, +0.5) + glm::vec2(+d, 0);


			glm::vec2 c8  = c + glm::vec2(-0.5, +0.5) + glm::vec2(+d, -d);
			glm::vec2 c9  = c + glm::vec2(-0.5, -0.5) + glm::vec2(+d, +d);
			glm::vec2 c10 = c + glm::vec2(+0.5, -0.5) + glm::vec2(-d, +d);
			glm::vec2 c11 = c + glm::vec2(+0.5, +0.5) + glm::vec2(-d, -d);

//			bool borderPoint = (int)c.x == 0 || (int)c.x == camData.width-1 || (int)c.y == 0 || (int)c.y == camData.height-1;

			const int code = (int) uv_viewpoint_type.w;

			enum side{
				L=0, R, T, B, TL, TR, BR, BL
			};

			const auto& air = [&](side s){
				return (code & (1<<s)) != 0;
			};

			//Horizontal segments
			if(air(T) && !air(L) && !air(R)){
				segments.push_back( { c1, c4 });
			}
			if(air(B) && !air(L) && !air(R)){
				segments.push_back( { c5, c0 });
			}
			//Vertical segments
			if(air(L) && !air(T) && !air(B)){
				segments.push_back( { c7, c2 });
			}
			if(air(R) && !air(T) && !air(B)){
				segments.push_back( { c3, c6 });
			}

			//Small Corner segments
			if(air(TL) && !air(T) && !air(L)){
				segments.push_back( { c1, c2 });
			}
			if(air(TR) && !air(T) && !air(R)){
				segments.push_back( { c3, c4 });
			}
			if(air(BR) && !air(B) && !air(R)){
				segments.push_back( { c5, c6 });
			}
			if(air(BL) && !air(B) && !air(L)){
				segments.push_back( { c7, c0 });
			}

			//Long Corner segments
			if(air(T) && air(L) && !air(R) && !air(B)){
				segments.push_back( { c7, c4 });
//				segments.push_back( { c7, c9 });
//				segments.push_back( { c9, c4 });
			}
			if(!air(T) && air(L) && !air(R) && air(B)){
				segments.push_back( { c5, c2 });
//				segments.push_back( { c5, c8 });
//				segments.push_back( { c8, c2 });
			}
			if(air(T) && !air(L) && air(R) && !air(B)){
				segments.push_back( { c1, c6 });
//				segments.push_back( { c1, c10 });
//				segments.push_back( { c10, c6 });
			}
			if(!air(T) && !air(L) && air(R) && air(B)){
				segments.push_back( { c3, c0 });
//				segments.push_back( { c3, c11 });
//				segments.push_back( { c11, c0 });
			}

			//3 segments cases
			if(!air(L) && air(R) && air(T) && air(B)){
				segments.push_back( { c1, c10 });
				segments.push_back( { c10, c11 });
				segments.push_back( { c11, c0 });
			}
			if(air(L) && !air(R) && air(T) && air(B)){
				segments.push_back( { c5, c8 });
				segments.push_back( { c8, c9 });
				segments.push_back( { c9, c4 });
			}
			if(air(L) && air(R) && !air(T) && air(B)){
				segments.push_back( { c3, c11 });
				segments.push_back( { c11, c8 });
				segments.push_back( { c8, c2 });
			}
			if(air(L) && air(R) && air(T) && !air(B)){
				segments.push_back( { c7, c9 });
				segments.push_back( { c9, c10 });
				segments.push_back( { c10, c6 });
			}
		}


		for(segment& segment : segments){
			segment.a = camData.toNDC(segment.a);
			segment.b = camData.toNDC(segment.b);
		}

		fastBVH = std::make_unique<FastBVH>(segments, makeBox);

//		auto t1 = std::chrono::system_clock::now();
//		auto time = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0);

//		{
//			std::lock_guard<std::mutex> lock(printMtx);
//			std::cout <<"Segments: " <<fastBVH->getSegments().size() <<std::endl;
//			std::cout <<"Nodes: " <<fastBVH->getNodes().size() <<std::endl;
//			std::cout << "Built border in " << time.count() << "ms for view " << camData.ID-1 << std::endl;
//		}

		finished_bvh = true;
	};

//	f();
	imageLoader.exec(std::move(f));
}

void VisualHullDepthmap::waitForBVH(){
	std::unique_lock < std::mutex > lock(mutex);
	const auto timeout = std::chrono::milliseconds(1);

	bool success = false;
	while(!success){
		success = condition.wait_for(lock, timeout, [this]() {
			return finished_bvh == true;
		});
	}
}

bool VisualHullDepthMaps::buildVAOs() {


	const int* ptr = (const int*)glMapNamedBuffer(AtomicBlock.getID(), GL_READ_ONLY);
	TotalForegroundPixels = ptr[0];
	TotalBorderPixels = ptr[1];
	TotalForegroundPixelTiles = TotalForegroundPixels / DEPTHMAP_TILE_SIZE;
	bool overflow = TotalForegroundPixels > maxExpectedForegroundPixels || TotalBorderPixels > maxExpectedBorderPixels;


	int currentForegroundPixelsOffset = 0;
	int currentBorderPixelsOffset = 0;
	for(int i=0; i<(int)depthmaps.size(); i++){
		int foregroundPixels = std::min(ptr[2*(i+1)+0], maxExpectedForegroundPixels);
		int borderPixels = std::min(ptr[2*(i+1)+1], maxExpectedBorderPixels);

		auto& depthmap = depthmaps.at(i);
		auto& pixelData = depthmap.pixelData;
		auto& borderData = depthmap.borderData;


		pixelData.ForegroundPixelsOffset = currentForegroundPixelsOffset;
		pixelData.ForegroundPixels = std::max(foregroundPixels - currentForegroundPixelsOffset, 0);
		pixelData.DepthTilesOffset = pixelData.ForegroundPixelsOffset / DEPTHMAP_TILE_SIZE;
		pixelData.DepthTiles = pixelData.ForegroundPixels / DEPTHMAP_TILE_SIZE;

		borderData.BorderPixelOffset = currentBorderPixelsOffset;
		borderData.BorderPixels = std::max(borderPixels - currentBorderPixelsOffset, 0);


		currentBorderPixelsOffset = borderPixels;
		currentForegroundPixelsOffset = foregroundPixels;

	}
	glUnmapNamedBuffer(AtomicBlock.getID());

	BorderPoint* borderPtr = (BorderPoint*)glMapNamedBuffer(dataManager.visualHullBuffers.borderPixels.getID(), GL_READ_ONLY);
	std::vector<BorderPoint> borders;
	borders.reserve(TotalBorderPixels);
	for (int i = 0; i < std::min(TotalBorderPixels, maxExpectedBorderPixels); i++) {
		borders.push_back(borderPtr[i]);
	}
	glUnmapNamedBuffer(dataManager.visualHullBuffers.borderPixels.getID());


	for(int i=0; i<(int)depthmaps.size(); i++){
		VisualHullDepthmap& depthmap = depthmaps.at(i);
		depthmap.buildBorderBVH(asyncLoader, dataManager.imageLODs[dataManager.segmentationPyramidLevel].cameras.at(i), borders);
	}
	for(VisualHullDepthmap& depthmap : depthmaps){
		depthmap.waitForBVH();
	}

	struct Offset{
		int NodeOffset=0;//Number of nodes to skip at the start of the buffer
		int NodeCount=0;//Number of nodes for that depthmap
		int SegmentOffset=0;//Number of segments to skip at the start of the buffer
		int SegmentCount=0;//Number of segments for that depthmap
	};

	std::vector<Offset> offsets;
	offsets.reserve(depthmaps.size());

	int totalNodes = 0;
	int totalSegments = 0;
	for(VisualHullDepthmap& depthmap : depthmaps){
		totalNodes += depthmap.fastBVH->getNodes().size();
		totalSegments += depthmap.fastBVH->getSegments().size();
	}

	std::vector<segment> segments;
	segments.reserve(totalSegments);
	std::vector<BVHNode> nodes;
	nodes.reserve(totalNodes);

	for(VisualHullDepthmap& depthmap : depthmaps){
		const auto& bvh = depthmap.fastBVH;
		offsets.emplace_back(Offset{(int)nodes.size(), (int)bvh->getNodes().size(), (int)segments.size(), (int)bvh->getSegments().size()});
		nodes.insert(nodes.end(), bvh->getNodes().begin(), bvh->getNodes().end());
		segments.insert(segments.end(), bvh->getSegments().begin(), bvh->getSegments().end());
	}

	dataManager.visualHullBuffers.bvhNodes.storeData(nodes.data(), nodes.size(), GL_MAP_READ_BIT);
	dataManager.visualHullBuffers.segments.storeData(segments.data(), segments.size(), GL_MAP_READ_BIT);


	for(int i=0; i<(int)depthmaps.size(); i++){
		auto& borderData = depthmaps.at(i).borderData;
		borderData.NodeOffset = offsets.at(i).NodeOffset;
		borderData.NodeCount = offsets.at(i).NodeCount;
		borderData.SegmentOffset = offsets.at(i).SegmentOffset;
		borderData.SegmentCount = offsets.at(i).SegmentCount;
		depthmaps.at(i).buildVAOs();
	}

	return overflow;
}

void VisualHullDepthmap::buildVAOs() {
	bvhNodesVAO = RenderingBase::VAO();
	bvhNodesVAO.bind();
	borderData.bvhNodes.bindAs(GL_ARRAY_BUFFER);
	int64_t baseNodeOffset = borderData.NodeOffset * sizeof(BVHNode);
	glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(BVHNode), (GLvoid*) (baseNodeOffset + 0*sizeof(float)));
	glVertexAttribIPointer(1, 4, GL_INT, sizeof(BVHNode), (GLvoid*) (baseNodeOffset + 4*sizeof(float)));
	borderData.bvhNodes.unbindAs(GL_ARRAY_BUFFER);
	bvhNodesVAO.unbind();

	borderSegmentsVAO = RenderingBase::VAO();
	borderSegmentsVAO.bind();
	borderData.segments.bindAs(GL_ARRAY_BUFFER);
	glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, (GLvoid*) (borderData.SegmentOffset * sizeof(segment)));
	borderData.segments.unbindAs(GL_ARRAY_BUFFER);
	borderSegmentsVAO.unbind();

	foregroundPixelsVAO = RenderingBase::VAO();
	foregroundPixelsVAO.bind();
	pixelData.tiles_depth2D.bindAs(GL_ARRAY_BUFFER);
	size_t basePixelOffset = pixelData.ForegroundPixelsOffset * sizeof(float);
	glVertexAttribPointer(0, 1, GL_FLOAT, GL_FALSE, 0, (GLvoid*) (basePixelOffset + 0));
	pixelData.tiles_depth2D.unbindAs(GL_ARRAY_BUFFER);
	foregroundPixelsVAO.unbind();
}

VisualHullDepthMaps::VisualHullDepthMaps(DataManager& dataManager,
		AsyncLoader &asyncLoader) : dataManager(dataManager), asyncLoader(asyncLoader) {
}

VisualHullDepthMaps::~VisualHullDepthMaps() {
	depthmaps.clear();

	// delete the visual hull buffers
	dataManager.visualHullBuffers.tileDescriptors2D.reset();
	dataManager.visualHullBuffers.tiles_depth2D.reset();
	dataManager.visualHullBuffers.borderPixels.reset();
	dataManager.visualHullBuffers.bvhNodes.reset();
	dataManager.visualHullBuffers.segments.reset();
	dataManager.visualHullBuffers.occupancy.clear();
	dataManager.visualHullBuffers.compressed_occupancy.clear();
}

void VisualHullDepthMaps::init(){

	BorderData borderData {dataManager.visualHullBuffers.bvhNodes, dataManager.visualHullBuffers.segments, dataManager.visualHullBuffers.borderPixels, 0, 0, 0, 0, 0, 0};
	PixelInfo pixelData{dataManager.visualHullBuffers.tileDescriptors2D, dataManager.visualHullBuffers.tiles_depth2D, 0, 0, 0, 0};

	nbCameras = dataManager.getNbCameras();
	depthmaps.reserve(nbCameras);
	for(int i=0; i<nbCameras; i++){
		depthmaps.emplace_back(borderData, pixelData);
	}

}

void VisualHullDepthMaps::allocSpace(int expectedBorderPixels,
		int expectedDepthTiles) {

	assert(nbCameras > 0);

	maxExpectedDepthTiles = expectedDepthTiles;
	maxExpectedForegroundPixels = expectedDepthTiles * DEPTHMAP_TILE_SIZE;
	maxExpectedBorderPixels = expectedBorderPixels;

	dataManager.visualHullBuffers.tiles_depth2D.storeData(nullptr, expectedDepthTiles * DEPTHMAP_TILE_SIZE, GL_MAP_READ_BIT);
	dataManager.visualHullBuffers.tileDescriptors2D.storeData(nullptr, expectedDepthTiles, GL_MAP_READ_BIT);

	dataManager.visualHullBuffers.borderPixels.storeData(nullptr, expectedBorderPixels, GL_MAP_READ_BIT);

	std::vector<int> v = std::vector<int>(2*(depthmaps.size()+1), 0);
	AtomicBlock.storeData(v.data(), v.size()*sizeof(int), GL_STATIC_DRAW);

	TextureVector& occupancy = dataManager.visualHullBuffers.occupancy;
	occupancy = std::vector<std::unique_ptr<RenderingBase::Texture2D>>(dataManager.getNbCameras());
	TextureVector& compressed_occupancy = dataManager.visualHullBuffers.compressed_occupancy;
	compressed_occupancy = std::vector<std::unique_ptr<RenderingBase::Texture2D>>(dataManager.getNbCameras());

	const auto& imageLOD = dataManager.imageLODs.at(dataManager.segmentationPyramidLevel);

	for(int i=0; i<(int)dataManager.visualHullBuffers.occupancy.size(); i++){
		int width = divUp(imageLOD.cameras[i].width, DEPTHMAP_TILE_WIDTH);
		int height = divUp(imageLOD.cameras[i].height, DEPTHMAP_TILE_WIDTH);
		const int negative_one = -1;
		occupancy[i] = std::make_unique<RenderingBase::Texture2D>("", (void*)&negative_one, width, height, GL_R32I, GL_RED_INTEGER, GL_INT, true);
		occupancy[i]->makeBindless();
		occupancy[i]->makeTextureHandleResident(true);
		occupancy[i]->makeImageHandleResident(true, GL_READ_WRITE);

		const glm::uvec2 zero2 = glm::uvec2(0);
		compressed_occupancy[i] = std::make_unique<RenderingBase::Texture2D>("", (void*)&zero2,
				width,
				height,
				GL_RG32UI, GL_RG_INTEGER, GL_UNSIGNED_INT, true);
		compressed_occupancy[i]->makeBindless();
		compressed_occupancy[i]->makeTextureHandleResident(true);
		compressed_occupancy[i]->makeImageHandleResident(true, GL_READ_WRITE);
	}

}

size_t VisualHullDepthMaps::memUsage(bool showGui) {

	size_t s1 = dataManager.visualHullBuffers.segments.getDataSize();
	size_t s2 = dataManager.visualHullBuffers.borderPixels.getDataSize();
	size_t s3 = dataManager.visualHullBuffers.bvhNodes.getDataSize();
	size_t s4 = dataManager.visualHullBuffers.tiles_depth2D.getDataSize();
	size_t s5 = dataManager.visualHullBuffers.tileDescriptors2D.getDataSize();
	size_t s6 = 0, s7 = 0;
	for(int i=0; i<(int)dataManager.visualHullBuffers.occupancy.size(); i++){
		s6 += dataManager.visualHullBuffers.occupancy[i]->memUsage();
		s7 += dataManager.visualHullBuffers.compressed_occupancy[i]->memUsage();
	}

	size_t s = s1 + s2 + s3 + s4 + s5 + s6 + s7;

	if(showGui && ImGui::TreeNode("Visual Hull", "Visual Hull Depthmaps (%s)", RenderingBase::prettyPrintMem(s).c_str())){
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Border segments: %s", RenderingBase::prettyPrintMem(s1).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Border pixels: %s", RenderingBase::prettyPrintMem(s2).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "BVH nodes: %s", RenderingBase::prettyPrintMem(s3).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Depth pixels: %s", RenderingBase::prettyPrintMem(s4).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Depth tile descriptors: %s", RenderingBase::prettyPrintMem(s5).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Occupancy texture: %s", RenderingBase::prettyPrintMem(s6).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Compressed Occupancy texture: %s", RenderingBase::prettyPrintMem(s7).c_str());
			ImGui::TreePop();
	}

	return s;
}
