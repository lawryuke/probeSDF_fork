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

#include "VolumetricRenderer.h"

#include "../sequence/SequenceLoader.h"
#include "../sequence/VolumetricDataLoader.h"
#include "../rendering_base/Introspection.h"
#include "../sequence/SceneReferenceFrame.h"

#include <chrono>
#include <stdlib.h>

VolumetricRenderer::VolumetricRenderer(SharedContext& sharedContext) :
    sharedContext(sharedContext)
{
    SequenceLoader::loadHeaders(
            [this](auto& m){
                addCustomReplacements(m);
            });

    reconstructionVolume = std::make_unique<ReconstructionVolume>(*dataManager);
    grid = std::make_unique<SparseGrid>(*dataManager);
    differentialRendering = std::make_unique<DifferentialRendering>(*dataManager, *reconstructionVolume, nullptr);
    inspection = std::make_unique<Inspection>();

    sharedContext.waitForAll();

    int threads=std::thread::hardware_concurrency() - 2;
    for(int i=0; i<min(threads, 40); i++){
        availableRequests.emplace_back(std::make_shared<VolumetricDataLoader::VolumetricDataLoadingRequest>());
    }

    gridFileData.isBeingUploaded = false;

    for(int i=0; i<maxFramesInFlight; i++){
        transfer_buffers.push_back(std::make_shared<BindlessBuffer<char>>());
    }
}

VolumetricRenderer::~VolumetricRenderer() {
}

void VolumetricRenderer::addCustomReplacements(std::unordered_map<std::string, std::string>& m){
    // nothing to do
}

bool VolumetricRenderer::checkLoaded(bool shouldChangeFrame){
    if(pendingRequests.empty()){
        return false;
    }

    for(int i=0; i<pendingRequests.size(); i++) {
        auto &request = pendingRequests.at(i);

        if (!request->decompressed.test()) {
            break; // no yet unzipped
        }
        if (transfer_buffers.empty()) {
            break; // can't upload
        }

        if (request->file_exists && !request->uploaded2gpu.test() && !request->isBeingUploaded) {
            request->isBeingUploaded = true;

            auto glBuff = std::move(transfer_buffers.front());
            transfer_buffers.pop_front();

            auto size = request->f->getSize();
            if (size > glBuff->getDataSize()) {
                const int flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
                glBuff->storeData(nullptr, size, GL_DYNAMIC_STORAGE_BIT | flags);
                glBuff->mapped_ptr = glMapNamedBufferRange(glBuff->getID(), 0, size, flags);
            }

            request->glBuff = std::move(glBuff);

            async.exec([request, size]() {
                const auto start = std::chrono::high_resolution_clock::now();
                memcpy(request->glBuff->mapped_ptr, request->f->getPtr(), request->f->getSize());
                const auto end = std::chrono::high_resolution_clock::now();
                request->upload_time_ms =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() * 1.0E-6;
                request->uploaded2gpu.test_and_set();
                request->uploaded2gpu.notify_one();
            });
        }

    }

    auto &request = pendingRequests.front();

    auto pop_request = [this](){
        auto g = std::move(pendingRequests.front());
        pendingRequests.pop_front();
        if(keepAllFramesInRAM){
            contiguousRequests[g->timestamp] = std::move(g);
        }else{
            availableRequests.push_back(std::move(g));
        }
    };

    if (!request->decompressed.test()) {
        return false; // no yet unzipped
    }

    if(!request->file_exists){
        pop_request();
        return true;
    }

    if(!request->uploaded2gpu.test()){
        return false; // no yet in the VRAM
    }

    if(!gridFileData.uploaded.test()){
        if (!gridFileData.isBeingUploaded) {
            gridFileData.isBeingUploaded = true;
            // copy to the gpu data structures
            VolumetricDataLoader::uploadVolumetricData(sharedContext, request, *grid, gridFileData);
        }
        return false;
    }

    if(!shouldChangeFrame){
        return false; // don't swap yet
    }

    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glFinish();

    const auto start_main_prepare = std::chrono::high_resolution_clock::now();

    VolumetricDataLoader::finalSetupVolumetricData(*dataManager, *differentialRendering, *grid, gridFileData);

    reconstructionVolume->extractMesh();

    this->timeStamp = gridFileData.params.timestamp;
    this->lastRenderedTimeStamp = -1;
    this->beginID = gridFileData.params.beginID;
    this->endID = gridFileData.params.endID;

    const auto end_main_prepare = std::chrono::high_resolution_clock::now();
    double main_prepare_ms = std::chrono::duration_cast<std::chrono::nanoseconds>(
            end_main_prepare - start_main_prepare).count() * 1.0E-6;

    size_t size = request->f->tellg();
    request->isBeingUploaded = false;
    request->uploaded2gpu.clear();
    transfer_buffers.push_back(std::move(request->glBuff));

    std::cout << "Finished Loading Frame " << this->timeStamp << std::endl;
    std::cout << "Decompress: " << request->decompress_time_ms
            << "ms | Upload: " << request->upload_time_ms <<"ms | Copy: "
            <<gridFileData.copy_time_ms << "ms | Prepare: "
            << main_prepare_ms << "ms | Size: " <<RenderingBase::prettyPrintMem(size) << std::endl;

    gridFileData.isBeingUploaded = false;
    gridFileData.uploaded.clear();

    if(exportMeshes){
        differentialRendering->extractMeshVertexColors();
        auto path = std::filesystem::path(request->path);
        std::string meshPath = path.parent_path().string() + "/mesh_" + std::to_string(request->timestamp);
        std::function<void()> f = reconstructionVolume->exportMeshTo(meshPath, exportFileFormat);
        async.exec(std::move(f));
    }

    request->decompress_time_ms = 0.0f;

    pop_request();

    return true;

}

void VolumetricRenderer::load(const std::string& VolumetricFile, const std::string& ScheduleFile, const int timestamp) {
    if(availableRequests.empty() && !keepAllFramesInRAM){
        return;
    }

    bool alreadyLoaded = false;

    std::shared_ptr<VolumetricDataLoader::VolumetricDataLoadingRequest> rq = nullptr;
    if(keepAllFramesInRAM){
        if(contiguousRequests[timestamp] != nullptr){
            rq = std::move(contiguousRequests[timestamp]);
            alreadyLoaded = rq->path == VolumetricFile;
        }else{
            rq = std::make_shared<VolumetricDataLoader::VolumetricDataLoadingRequest>();
        }
    }else{
        rq = std::move(availableRequests.front());
        availableRequests.pop_front();
    }

    pendingRequests.push_back(std::move(rq));
    rq = pendingRequests.back();

    if(!alreadyLoaded){

        rq->decompressed.clear();
        rq->decompress_time_ms = 0.0f;
        rq->path = VolumetricFile;
        rq->timestamp = timestamp;

        dataManager->schedule.read(ScheduleFile);
        this->ScheduleFile = ScheduleFile;

        VolumetricDataLoader::importVolumetricData(async, rq);
    }


}

int wrap(int x, int minVal, int maxVal){
    if(x < minVal) return maxVal;
    if(x > maxVal) return minVal;
    return x;
}

void VolumetricRenderer::updateGUI(RenderingBase::Camera &camera) {

    auto queue_load = [this](){
        selectedTimeStamp = wrap(selectedTimeStamp, beginID, endID);

        std::string& path = params.getString("Window#VolumetricFile");
        std::string parentPath = std::filesystem::path(path).parent_path().string();
        std::string newPath = parentPath + "/vol_" + std::to_string(selectedTimeStamp) + ".zip";
        load(newPath, ScheduleFile, selectedTimeStamp);
        path = newPath;

    };

	if(beginID != endID){

        const int frames_in_flight = maxFramesInFlight - (int)transfer_buffers.size();
        ImGui::TextColored(ImVec4(0, 1, 1, 1), "Frames in flight: %i", frames_in_flight);

        bool userWantsChangedFrame = false;
		const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;
		if (ImGui::ArrowButton("##timestampleft", ImGuiDir_Left)) {
			selectedTimeStamp--;
            userWantsChangedFrame = true;
		}
		ImGui::SameLine(0.0f, spacing);
		if (ImGui::ArrowButton("##timestampright", ImGuiDir_Right)) {
			selectedTimeStamp++;
            userWantsChangedFrame = true;
		}
		ImGui::SameLine();
        userWantsChangedFrame |= ImGui::SliderInt("Selected timestamp", &selectedTimeStamp, beginID, endID);

        if(userWantsChangedFrame){
            queue_load();
            shouldChangeFrame = true;
        }
        if(!animate && !pendingRequests.empty()){
            shouldChangeFrame = true; // load as soon as possible
        }

		if(ImGui::Checkbox("Animate", &animate)){
            auto now = std::chrono::high_resolution_clock::now().time_since_epoch();
            lastTime = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
		}

        ImGui::SameLine();
        if(ImGui::Checkbox("Keep All frames in RAM", &keepAllFramesInRAM)){
            availableRequests.clear();
            pendingRequests.clear();
            contiguousRequests.clear();
            if(!keepAllFramesInRAM){
                int threads=std::thread::hardware_concurrency() - 2;
                for(int i=0; i<min(threads, 40); i++){
                    availableRequests.emplace_back(std::make_shared<VolumetricDataLoader::VolumetricDataLoadingRequest>());
                }
            }
        }

        if(keepAllFramesInRAM){
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0,1,1,1), "(%i / %i)", (int)contiguousRequests.size(), endID - beginID + 1);
        }

        ImGui::Checkbox("Export Meshes", &exportMeshes);

        if(animate){
			ImGui::SameLine();
			ImGui::Checkbox("Reversed", &reversed);
			ImGui::SliderInt("Speed (Hz)", &animationSpeed, 0, 60);

            auto now = std::chrono::high_resolution_clock::now().time_since_epoch();
            uint64_t time = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();

            double deltaTms = double(time - lastTime) * 1.0E-6;

            bool enoughTimeSpent = animationSpeed != 0 && deltaTms*1.0E-3 > 1.0f / animationSpeed;

            if(animationSpeed > 0){
                if(keepAllFramesInRAM){
                    while(transfer_buffers.size() > 0 && pendingRequests.size() < 40){
                        selectedTimeStamp += reversed ? -1 : +1;
                        queue_load();
                    }
                }else{
                    if(!availableRequests.empty()){
                        selectedTimeStamp += reversed ? -1 : +1;
                        queue_load();
                    }
                }
            }else{
                shouldChangeFrame = true; // load as soon as possible
            }

            if(enoughTimeSpent && !shouldChangeFrame){
                lastTime = time;
                shouldChangeFrame = true;
            }
		}

        ImGui::Separator();
        ImGui::InputText("Render Output Folder", renderOutputPath, 4096);
        if(ImGui::Checkbox("Render Sequence to PNGs", &renderSequence)){
            selectedTimeStamp = beginID;
            differentialRendering->DebugVolumeRendering = true;
            lastRenderedTimeStamp = -2;
            lastRenderedMode = 0;
            animate = true;
        }

        if(renderSequence && lastRenderedTimeStamp == endID){
            renderSequence = false;
            animate = false;
            imagesleft2write.wait(0);
            std::filesystem::create_directories(std::string(renderOutputPath) + "/videos");

            const char* names[] = {"color", "normal", "ndotv", "transmittance"};
            for(int i=0; i<4; i++){
                std::string cmd = "ffmpeg -framerate 30 -start_number "+ std::to_string(beginID) + " -i \"" + std::string(renderOutputPath) + "/"
                        + std::string(names[i]) + R"(_%d.png" -crf 17 -vf format=yuv420p,"pad=ceil(iw/2)*2:ceil(ih/2)*2" -y )"
                        + std::string(renderOutputPath) + "/videos/" + std::string(names[i]) + ".mkv";
                std::cout <<"Running cmd:" <<std::endl;
                std::cout <<cmd <<std::endl;
                int res = system(cmd.c_str());
                std::cout <<"ffmpeg return code " <<res <<std::endl;
            }

        }

        ImGui::Separator();



	}else{
        shouldChangeFrame = true; // load as soon as possible
    }


    const int num_cameras = (int)dataManager->sparseGridData.mlp.color_correct_buffer.getSize();
    int& selectedColorCorrectCam = params.getInt("selectedColorCorrectCam");
    ImGui::SliderInt("Selected camera", &selectedColorCorrectCam, 0, num_cameras-1);
    selectedColorCorrectCam = clamp(selectedColorCorrectCam, 0, num_cameras-1);

    ImGui::Checkbox("Use per-cam latent code", &dataManager->getOptimizePerCamLatentCode());
    ImGui::Checkbox("Hide Volume lines", &NoInterface);

    bool hasToWait = renderSequence && lastRenderedTimeStamp == -1;
    shouldChangeFrame = shouldChangeFrame && !hasToWait;
    if(checkLoaded(shouldChangeFrame)){
        shouldChangeFrame = false;
    }

    if(reconstructionVolume){
		reconstructionVolume->updateGUI(nullptr, true);
		reconstructionVolume->showPlaneCutWindow();
        reconstructionVolume->showEnvmapPlaneCutWindow();
	}

	const auto& shortcut = [&camera](int key, auto action){
		static std::unordered_map<int, int> prev_state;
		int new_state = glfwGetKey(camera.getWindow(), key);
		if(new_state == GLFW_PRESS && prev_state[key] == GLFW_RELEASE){
			action();
		}
		prev_state[key] = new_state;
	};

	//color control
	shortcut(GLFW_KEY_C, [this](){
		params.getBool("ReconstructionVolume#useColors") = !params.getBool("ReconstructionVolume#useColors");
	});

	//volumetric rendering control
	shortcut(GLFW_KEY_V, [this](){
		if(differentialRendering)differentialRendering->DebugVolumeRendering = !differentialRendering->DebugVolumeRendering;
	});

	//plane cut control
	shortcut(GLFW_KEY_P, [this](){
		if(reconstructionVolume)reconstructionVolume->IsPlaneCutActive = !reconstructionVolume->IsPlaneCutActive;
	});

    //envmap plane cut control
    shortcut(GLFW_KEY_M, [this](){
        if(reconstructionVolume)reconstructionVolume->IsEnvmapPlaneCutActive = !reconstructionVolume->IsEnvmapPlaneCutActive;
    });

	//rotation control
	shortcut(GLFW_KEY_R, [&camera](){
		camera.setRotateCam(!camera.isRotateCam());
	});

    // cone movement control
    shortcut(GLFW_KEY_E, [&camera](){
        camera.setConeMovement(!camera.isConeMovement());
    });


    if(grid){
		grid->updateGUI();
		differentialRendering->renderVolumeGUI();
        differentialRendering->renderDDAGUI();
	}

	if(inspection && ImGui::TreeNode("Inspection")){
		inspection->updateGUI(*dataManager);
		ImGui::TreePop();
	}

	if(differentialRendering){
        differentialRendering->displayStatusMsg(*grid, *reconstructionVolume);

		ImGui::Checkbox("Volume Rendering (V)", &differentialRendering->DebugVolumeRendering);
		if(differentialRendering->DebugVolumeRendering){
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "Volume rendering is active");
		}
	}

    if(differentialRendering && ImGui::TreeNode("Path")){
        if(ImGui::Checkbox("Follow path", &followPath)){
            camera.setFreeCam(followPath);
        };
        ImGui::SliderFloat("Path travel time", &path_total_time, 1.0f, 30.0f);
        path_current_time = clamp(path_current_time, 0.0f, path_total_time);
        ImGui::SliderFloat("Path current time", &path_current_time, 0.0f, path_total_time);


        ImGui::Text("At lest 3 key frames are needed.");
		if(ImGui::Button("Insert Key Frame")){
            keyframes.emplace_back(camera.getCameraPos(), camera.getCameraDir());
        }
        ImGui::SameLine();
        if(ImGui::Button("Clear Key Frames")){
            keyframes.clear();
        }

        if(ImGui::TreeNode("KeyFrames", "%d Key Frames", (int)keyframes.size())){
            for(int i=0; i<(int)keyframes.size(); i++){
                vec3 pos = keyframes[i].camPos;
                vec3 dir = keyframes[i].camDir;
                ImGui::Text("Pos = ( %.3f %.3f %.3f), Dir = ( %.3f %.3f %.3f)", pos.x, pos.y, pos.z, dir.x, dir.y, dir.z);
            }
            ImGui::TreePop();
        }

		ImGui::TreePop();
	}


    if(ImGui::TreeNode("Camera viewpoint")){
        auto extractEulerAngleZYX = [](mat4 const& M,
                float & t1,
                float & t2,
                float & t3){
            //ZYX
            float T1 = atan2(M[0][1], M[0][0]);
            float C2 = sqrt(M[1][2]*M[1][2] + M[2][2]*M[2][2]);
            float T2 = atan2(-M[0][2], C2);
            float S1 = sin(T1);
            float C1 = cos(T1);
            float T3 = atan2(S1*M[2][0] - C1*M[2][1], C1*M[1][1] - S1*M[1][0]);
            t1 = T1;
            t2 = T2;
            t3 = T3;
        };

        std::string msg;
        auto winsize = camera.getWindowSize();

        float fovY = camera.getFovY();
        float f = winsize.y / (2 * tan(fovY));
        float fovX = atan(winsize.x / (2 * f));

        auto R = transpose(mat3(camera.getViewMatrix()));

        vec3 pos = camera.getCameraPos();

        vec3 eulerXYZ;
        extractEulerAngleZYX(R, eulerXYZ.x, eulerXYZ.y, eulerXYZ.z);
        eulerXYZ = degrees(eulerXYZ);

        auto q = glm::quat_cast(mat3(R));

        msg += string_format("Displayed frame: %d\n", timeStamp);

        msg += "Position XYZ:\n";
        msg += string_format("%.4f %.4f %.4f\n", pos.x, pos.y, pos.z);

        msg += "Quaternion WXYZ:\n";
        msg += string_format("%.4f %.4f %.4f %.4f\n", q.w, q.x, q.y, q.z);

        msg += string_format("Resolution: %d x %d\n", (int)winsize.x, (int)winsize.y);

        float l1 = 36.0f; // mm
        float l2 = 24.0f; // mm
        float focal_y = l2 / (2 * tan(fovY/2));
        float focal_x = l1 / (2 * tan(fovX/2));

        msg += string_format("focal: %.3f\n [vertical fit with 36mmx24mm sensor]", focal_y);


        ImGui::InputTextMultiline("##source",
                                  (char*)msg.c_str(),
                                  msg.size(),
                                  ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() * 16),
                                  ImGuiInputTextFlags_AllowTabInput);
        ImGui::TreePop();
    }

}

void VolumetricRenderer::render(RenderingBase::Camera &camera) {


//    glm::mat4 transform = SceneReferenceFrame::getSceneTransform();
//    camera.getViewMatrix() = camera.getViewMatrix() * transform;

    if(followPath){
        const int N = (int)keyframes.size();
        if(N >= 3){
            camera.setFreeCam(true);
            const int i = (int)(path_current_time / path_total_time * N);
            const float t = path_current_time / path_total_time * N - i;
            const KeyFrame a = keyframes[i % N], b = keyframes[(i+1) % N];

            const KeyFrame a_prev = keyframes[(i-1+N) % N], b_next = keyframes[(i+2) % N];

            const KeyFrame m0 = {(b.camPos - a_prev.camPos)/2.0f, (b.camDir - a_prev.camDir)/2.0f};
            const KeyFrame m1 = {(b_next.camPos - a.camPos)/2.0f, (b_next.camDir - a.camDir)/2.0f};

            const auto cubicSpline = [](vec3 p0, vec3 p1, vec3 m0, vec3 m1, float t){
                vec3 v0 = mix(p0, p0 + m0 / 3.0f, t);
                vec3 v1 = mix(p0 + m0 / 3.0f, p1 - m1 / 3.0f, t);
                vec3 v2 = mix(p1 - m1 / 3.0f, p1, t);

                return mix(mix(v0, v1, t), mix(v1, v2, t), t);

//                return (2.0f*p0+m0-2.0f*p1+m1) *t*t*t + (-3.0f*p0+3.0f*p1-2.0f*m0-m1)*t*t + m0*t + p0;
            };

            std::cout <<"i=" <<i <<", t=" <<t <<std::endl;

            vec3 p = cubicSpline(a.camPos, b.camPos, m0.camPos, m1.camPos, t);
            vec3 d = normalize(cubicSpline(a.camDir, b.camDir, m0.camDir, m1.camDir, t));
//            vec3 p = mix(a.camPos, b.camPos, t);
//            vec3 d = normalize(mix(a.camDir, b.camDir, t));

            camera.getCameraPos() = p;
            camera.getViewMatrix() = lookAt(p, p+d, vec3(0,1,0));
            camera.getProjectionViewMatrix() = camera.getProjectionMatrix() * camera.getViewMatrix();
            path_current_time += camera.getDt();
            if(path_current_time >= path_total_time){
                path_current_time -= path_total_time;
            }
        }

    }

	if(reconstructionVolume){

        if(reconstructionVolume->shouldExtractVertexColors()){
            differentialRendering->extractMeshVertexColors();
        }

		reconstructionVolume->render(-1, camera, false, SideBySideViews, NoInterface);
	}
	if(differentialRendering){

        if(renderSequence && lastRenderedTimeStamp == -1){
            switch(lastRenderedMode){
                case 0:
                    differentialRendering->DebugVolumeRenderingMode = 2; // Cinf
                    differentialRendering->DebugOtherVolumeRenderingMode = 0; // COLOR
                    break;
                case 1:
                    differentialRendering->DebugVolumeRenderingMode = 2; // Cinf
                    differentialRendering->DebugOtherVolumeRenderingMode = 1; // NORMAL
                    break;
                case 2:
                    differentialRendering->DebugVolumeRenderingMode = 2; // Cinf
                    differentialRendering->DebugOtherVolumeRenderingMode = 2; // NdotV
                    break;
                case 3:
                    differentialRendering->DebugVolumeRenderingMode = 3;// Tinf
                    differentialRendering->DebugOtherVolumeRenderingMode = 0; // COLOR
                    break;
            }
        }

		differentialRendering->renderVolume(camera, params.getInt("selectedColorCorrectCam"));
        differentialRendering->renderDDA(camera);
		grid->drawBoxes(camera);
	}
	if(inspection){
		inspection->render(*dataManager, camera, params.getInt("selectedColorCorrectCam"));
	}

    if(renderSequence && lastRenderedTimeStamp == -1){
        std::filesystem::create_directories(std::string(renderOutputPath));
        const char* names[] = {"color", "normal", "ndotv", "transmittance"};
        std::string name = names[lastRenderedMode];
        const std::string path = std::string(renderOutputPath) + "/" + name + "_" + std::to_string(timeStamp) + ".png";
        std::cout <<"Writing " <<path <<"..." <<std::endl;

        auto f = differentialRendering->saveVolumeRender(path);
        imagesleft2write++;
        async.exec([f=std::move(f), this](){
            f();
            imagesleft2write--;
            imagesleft2write.notify_one();
        });

        async.checkErrors();

        lastRenderedMode = (lastRenderedMode + 1) % 4;
        if(lastRenderedMode == 0){
            lastRenderedTimeStamp = timeStamp; // move to next frame
        }
    }

}
