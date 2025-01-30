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

#ifndef VOLUMETRIC_RENDERER_VOLUMETRICRENDERER_H_
#define VOLUMETRIC_RENDERER_VOLUMETRICRENDERER_H_

#include <memory>

#include "../sequence/DataManager.h"
#include "../rendering_base/openglObjects.h"
#include "../rendering_base/Parameters.h"
#include "../rendering_base/Camera.h"
#include "../sequence/SequenceLoader.h"
#include "../sequence/DifferentialRendering.h"
#include "../sequence/ReconstructionVolume.h"
#include "../sequence/Inspection.h"
#include "../sequence/VolumetricDataLoader.h"

#include <deque>
#include <unordered_map>

class VolumetricRenderer {
public:
	VolumetricRenderer(SharedContext& sharedContext);
	virtual ~VolumetricRenderer();

	void load(const std::string& VolumetricFile, const std::string& ScheduleFile, const int timestamp);
    bool checkLoaded(bool shouldChangeFrame);

	void updateGUI(RenderingBase::Camera& camera);
	void render(RenderingBase::Camera& camera);

    void setSelectedTimeStamp(int timestamp){
        selectedTimeStamp = timestamp;
    }

private:
	void addCustomReplacements(std::unordered_map<std::string, std::string>& m);
	RenderingBase::Parameters params = RenderingBase::Parameters("VolumetricRenderer");

    AsyncLoader async = AsyncLoader();
	SharedContext& sharedContext;
    std::string ScheduleFile;
    std::unique_ptr<DataManager> dataManager = std::make_unique<DataManager>();

    // Circular buffers of requests
    std::deque<std::shared_ptr<VolumetricDataLoader::VolumetricDataLoadingRequest>> availableRequests;
    std::deque<std::shared_ptr<VolumetricDataLoader::VolumetricDataLoadingRequest>> pendingRequests;
    // One request per frame
    std::unordered_map<int, std::shared_ptr<VolumetricDataLoader::VolumetricDataLoadingRequest>> contiguousRequests;

    SparseGrid::GridFileData gridFileData;
    std::unique_ptr<ReconstructionVolume> reconstructionVolume;
    std::unique_ptr<SparseGrid> grid;
    std::unique_ptr<DifferentialRendering> differentialRendering;
    std::unique_ptr<Inspection> inspection;

    bool SideBySideViews=false;
	bool NoInterface=false;

	int &selectedTimeStamp = params.getInt("SelectedTimestamp");

	int timeStamp = 0;
	int beginID = 0;
	int endID = 0;

    bool shouldChangeFrame = true;
	bool animate = false;
	bool reversed = false;
    bool keepAllFramesInRAM = false;
    bool exportMeshes = false;
	int animationSpeed = 0;
    uint64_t lastTime{};

    struct KeyFrame{
        vec3 camPos;
        vec3 camDir;
    };
    std::vector<KeyFrame> keyframes;
    bool followPath = false;
    float path_total_time = 10.0f;
    float path_current_time = 0.0f;


    bool renderSequence = false;
    #ifdef __unix__
    char renderOutputPath[4096] = "/tmp/RenderOutput";
    #else
    char renderOutputPath[4096] = "C:/tmp/RenderOutput";
    #endif
    int lastRenderedTimeStamp = 0;
    int lastRenderedMode=0;

    std::atomic_int imagesleft2write;

    const int maxFramesInFlight = 10;
    std::deque<std::shared_ptr<BindlessBuffer<char>>> transfer_buffers;
};

#endif /* VOLUMETRIC_RENDERER_VOLUMETRICRENDERER_H_ */
