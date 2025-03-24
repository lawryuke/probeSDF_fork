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

#include "DifferentialRendering.h"

#include "../implot/implot.h"

#include "../glm/gtx/matrix_interpolation.hpp"
#include "../../resources/shaders/common/constants.h"

#include "SequenceLoader.h"

#include <chrono>
#include <algorithm>
#include <numeric>

#include "../stb/stb_image_write.h"
#include "../rendering_base/Texture2D.h"
#include "cuda/MLP_Cuda.cuh"
#include "SceneReferenceFrame.h"
#include "cuda/CudaUniforms.cuh"

DifferentialRendering::DifferentialRendering(
        DataManager& dataManager, ReconstructionVolume &reconstructionVolume, DownScale* downscale) :
		dataManager(dataManager), downscale(downscale) {

    normalRegsShader.init_uniforms({});
    prepareNormalsShader.init_uniforms({});

    update_tsdf_Shader.init_uniforms({});
    update_features_Shader.init_uniforms({"Band"});
    update_angular_features_Shader.init_uniforms({"Band"});
    copy_angular_features_Shader.init_uniforms({"Band"});

    // Convolutions
    convolve_tsdf_Shader.init_uniforms({"CONVOLUTION_MODE"});
    laplacian_features_Shader.init_uniforms({"Band"});
    smooth_angular_features_Shader.init_uniforms({"Band"});

    //Coarse to fine
	subdivideSparseGridShader.init_uniforms({"AllocateBlocks"});
    upscale_tsdf_Shader.init_uniforms({});
    upscale_features_Shader.init_uniforms({"Band"});
    upscale_angular_features_Shader.init_uniforms({"Band"});
    upscale_InOutFlags_Shader.init_uniforms({"UpscaleCoarseOccupancy"});

    //Compact
    moveOccupancyShader.init_uniforms({"LEVEL"});
    moveVoxelsShader.init_uniforms({});
    moveFeaturesShader.init_uniforms({});
    moveAngularFeaturesShader.init_uniforms({"Band"});
    zeroUnusedFeaturesShader.init_uniforms({});
    zeroUnusedVoxelsShader.init_uniforms({});

    computeInterpolationMasksShader.init_uniforms({});
    updateSparseGridShader.init_uniforms({"AllocateOrDelete", "allocationThreshold"});
    deleteOrCreateVoxelsShader.init_uniforms({"AllocateOrDelete", "Stage"});
    computeTileNeighborsShader.init_uniforms({});

	simpleShader.init_uniforms({"transform", "handle", "uv_scale"});
	traceGridShader.init_uniforms({"mousePos", "camIndex", "ImageLOD", "RemoveDistortion", "handle", "maxLevel"});

	ddaTestShader.init_uniforms({"transform"});

    rasterMeshUVShader.init_uniforms({"transform"});
    resolveFBOShader.init_uniforms({"fbo", "dstIMG", "samples"});
    diffuseTexBordersShader.init_uniforms({"srcIMG", "dstIMG"});

	timers.reserve(NUM_OPS);
	for(int i=0; i<NUM_OPS; i++){
		timers.emplace_back(GL_TIME_ELAPSED);
	}

	const ivec4 zero = ivec4(0);
	dda_buffer.storeData(nullptr, dda_buffer_max_samples*3, GL_MAP_READ_BIT, true);
	dda_buffer.clearData(GL_R32I, GL_RED_INTEGER, GL_INT, &zero);

    volume_render_steps_counter_buffer.storeData(nullptr, 1, GL_MAP_READ_BIT, true);
    volume_render_steps_counter_buffer.clearData(GL_R32I, GL_RED_INTEGER, GL_INT, &zero);

	dataManager.sparseGridData.voxels_to_change_counter.storeData(&zero.x, 1, GL_MAP_READ_BIT);
	dataManager.sparseGridData.voxels_to_change.storeData(nullptr, 5'000'000, GL_MAP_READ_BIT);

	glGetIntegerv(GL_SM_COUNT_NV, &SM_COUNT);

    quad.bind();
    float positions[] = { -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f };
    quad.createFloatAttribute(0, positions, 8, 2, 0, GL_STATIC_DRAW);
    quad.unbind();
}

DifferentialRendering::~DifferentialRendering() {

	params.getBool("RepeatMode") = false;
}

void DifferentialRendering::printStats() {

	for(int i=0; i<(int)stats.size(); i++){
		std::cout <<"#################" <<std::endl;
		std::cout <<"Stats for level of detail " <<dataManager.imagePyramidLevels - 1 - i <<": " <<std::endl;
		std::cout <<"Total elapsed time: " <<stats.at(i).elapsedTime*0.001 <<" s" <<std::endl;
		std::cout <<"Total iterations: " <<stats.at(i).iterations <<std::endl;
//		std::cout <<"VRAM Usage: " <<stats.at(i).vramUsage <<" GB" <<std::endl;
	}

}

void DifferentialRendering::error_plot(){
	double photometric_RMSE = *pixel_errors.rbegin();
	double photometric_PSNR = 20.0 * log10(1.0f / photometric_RMSE);
	ImGui::TextColored(ImVec4(1, 0, 1, 1), "Photometric RMSE: %5.3f", photometric_RMSE);
	ImGui::SameLine();
	ImGui::TextColored(ImVec4(1, 0, 1, 1), "PSNR: %5.3f", photometric_PSNR);

	bool& XaxisTime = params.getBool("plotXAxisTime");

	ImGui::TextColored(ImVec4(1, 1, 1, 1), "X-axis units:");
	ImGui::SameLine();
	if(ImGui::RadioButton("# of iterations", !XaxisTime)){
		params.getBool("plotXAxisTime") = false;
	}
	ImGui::SameLine();
	if(ImGui::RadioButton("time", XaxisTime)){
		params.getBool("plotXAxisTime") = true;
	}

	int N = std::min(pixel_errors.size(), elapsed_times.size());


	std::vector<double> xs(N);
	if(XaxisTime){
		for (int i = 0; i < N; i++) {
			xs[i] = elapsed_times.at(i) * 0.001;
		}
	}else{
		for (int i = 0; i < N; i++) {
			xs[i] = i;
		}
	}


	double y_max2 = *std::max_element(begin(pixel_errors), end(pixel_errors));

	ImVec2 plotSize = ImVec2(ImGui::GetContentRegionAvailWidth() - 20, 250);
	ImPlotFlags flags = ImPlotFlags_YAxis2;
	ImPlotAxisFlags X_flags = ImPlotAxisFlags_AutoFit;
	ImPlotAxisFlags Y_flags = ImPlotAxisFlags_Lock;// | ImPlotAxisFlags_LogScale;

	ImPlot::SetNextPlotLimitsY(0, y_max2, ImGuiCond_Always, ImPlotYAxis_2);
	bool ok = ImPlot::BeginPlot("Loss", XaxisTime ? "elapsed time (s)" : "# of iterations", "Total loss", plotSize, flags, X_flags, Y_flags, Y_flags, Y_flags, "Photometric RMSE");
	if(ok){

		ImPlot::SetLegendLocation(ImPlotLocation_North, ImPlotOrientation_Horizontal, false);

		ImPlot::SetNextLineStyle(ImVec4(0, 1, 0, 1), 1);
        ImPlot::SetPlotYAxis(ImPlotYAxis_2);
		ImPlot::PlotLine("Photometric RMSE", xs.data(), pixel_errors.data(), N);

		ImPlot::EndPlot();
	}

}

float DifferentialRendering::getTimerMs(OPS op, bool total){
    if(total){
        return timers.at(op).getTotal() * 1.0E-6f;
    }else{
	    return timers.at(op).getLastResult(true) * 1.0E-6f;
    }
}

float DifferentialRendering::getLastTimersMs(OPS op, const int N, bool total){
    if(total){
        return timers.at(op).getTotal() * 1.0E-6f;
    }else{
	    return timers.at(op).getNLastResults(N, true)*1.0E-6f;
    }
}

bool DifferentialRendering::displayStatusMsg(SparseGrid& grid, ReconstructionVolume& reconstructionVolume) {
	static bool overflow = false;

	if(ImGui::TreeNode("Differential rendering status")){
        static bool total = false;
        static bool piechart = false;
        ImGui::Checkbox("Total", &total);
        ImGui::SameLine();
        ImGui::Checkbox("PieChart", &piechart);

        const int camsPerBatch = dataManager.epoch.camsPerBatch;

		std::vector<float> times;
        times.push_back(getTimerMs(CLEAR_GRADS, total));
        times.push_back(mlp_cuda.getTimerMS(CUDA_SHADING_OPS_FORWARD, camsPerBatch, total));
        times.push_back(mlp_cuda.getTimerMS(CUDA_SHADING_OPS_BLUR_VOXEL_COLORS, camsPerBatch, total));
		times.push_back(volumeRendering_cuda.getTimerMS(CUDA_RAYMARCHING_FORWARD_PASS, camsPerBatch, total));
		times.push_back(mlp_cuda.getTimerMS(CUDA_SHADING_OPS_COLOR_CORRECT, camsPerBatch, total));
        times.push_back(volumeRendering_cuda.getTimerMS(CUDA_RAYMARCHING_BACKWARD_PASS, camsPerBatch, total));
        times.push_back(mlp_cuda.getTimerMS(CUDA_SHADING_OPS_ACCUMULATE_TSDF_GRADS, camsPerBatch, total));
        times.push_back(mlp_cuda.getTimerMS(CUDA_SHADING_OPS_BACKWARD, camsPerBatch, total));

        times.push_back(getLastTimersMs(CONVOLVE_TSDF, 2, total));
        times.push_back(getTimerMs(PREPARE_NORMALS, total));
        times.push_back(getTimerMs(NORMALS_REGS, total));
        times.push_back(getTimerMs(FEATURES_SPATIAL_SMOOTHING, total));
		times.push_back(getTimerMs(UPDATE_VOXELS, total));
        times.push_back(getTimerMs(UPDATE_SPARSE_GRID, total));
        times.push_back(reconstructionVolume.getTimerMs(ReconstructionVolume::MARCHING_CUBES, total));
        times.push_back(mlp_cuda.getTimerMS(CUDA_EXTRACT_VERTEX_COLORS, 1, total));

		const float GPU = std::reduce(times.begin(), times.end());
        const float CPU = total ? totalTimeCPUms : stepTimeCPU.count() * 1.0E-6f;
		if(ImGui::TreeNode("Step", "Step [CPU: %s][GPU: %s]", prettyPrintTime(CPU).c_str(), prettyPrintTime(GPU).c_str())){
			if(piechart){
                std::vector<const char*> labels = {
                    "Clear grads",
                    "Shading forward pass",
                    "Blur Colors",
                    "Ray forward pass",
                    "Color correction",
                    "Ray backward pass",
                    "Accumulate tsdf grads",
                    "Shading backward pass",
                    "Convolve tsdf & features",
                    "Prepare normals",
                    "Normal regs",
                    "Features Spatial Smoothing",
                    "Update voxels",
                    "Update sparse grid",
                    "Marching Cubes",
                    "Vertex coloring"
                };
                std::vector<std::pair<float, int>> sortedKeys;
                for(int i=0; i<times.size(); i++){
                    sortedKeys.push_back({times[i], i});
                }

                std::sort(sortedKeys.begin(), sortedKeys.end(), [](auto& a, auto& b){
                    return a.first > b.first;
                });

                std::vector<float> sortedtimes;
                std::vector<const char*> sortedLabels;
                for(int i=0; i<times.size(); i++){
                    sortedtimes.push_back(sortedKeys[i].first * (total ? 0.001f : 1.0f));
                    sortedLabels.push_back(labels[sortedKeys[i].second]);
                }

                ImPlot::SetNextPlotLimitsX(0, 1, ImGuiCond_Always);
//                ImPlot::SetNextPlotLimitsY(0, 1, ImGuiCond_Always);
                ImVec2 plotSize = ImVec2(ImGui::GetContentRegionAvailWidth() - 20, 450);
                if (ImPlot::BeginPlot("Time distribution", nullptr, nullptr, plotSize, ImPlotFlags_Equal | ImPlotFlags_NoBoxSelect)) {
                    ImPlot::SetLegendLocation(ImPlotLocation_NorthEast, ImPlotOrientation_Vertical, true);
                    ImPlot::PlotPieChart(sortedLabels.data(), sortedtimes.data(), times.size(), 0.5, 0.5, 0.4, true,total ? "%.2fs" : "%.2fms", 90);
                    ImPlot::EndPlot();
                }
            }else{
                int index = 0;
                const ImVec4 color = ImVec4(1, 0, 1, 1);
                ImGui::TextColored(color, "Clear grads: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Shading forward pass: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Blur Colors: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Ray forward pass: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Color correction: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Ray backward pass: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Accumulate tsdf grads: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Shading backward pass: %s", prettyPrintTime(times[index++]).c_str());

                ImGui::TextColored(color, "Convolve tsdf: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Prepare normals: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Normal regs: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Laplacian features: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Update voxels: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Update sparse grid: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Marching Cubes: %s", prettyPrintTime(times[index++]).c_str());
                ImGui::TextColored(color, "Vertex coloring: %s", prettyPrintTime(times[index++]).c_str());
            }
            ImGui::TreePop();
		}


		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Total iterations: %d", dataManager.getTotalIterations());

		if(!pixel_errors.empty()){
            if(ImGui::TreeNode("Loss plot")){
			    error_plot();
                ImGui::TreePop();
            }
		}

		ImGui::TreePop();

	}

	return overflow;
}

void DifferentialRendering::manageCameraSettings(){

	ImGui::BeginDisabled(!initialized);

	if(ImGui::TreeNode("Camera Settings")){
        if(initialized) {
            int selectedCam = params.getInt("Sequence#SelectedCamera");
            float rmse = per_cam_rmse.at(selectedCam);
            float psnr = per_cam_psnr.at(selectedCam);

            ImGui::TextColored(ImVec4(0, 1, 0, 1), "PSNR %.3f", psnr);
            ImGui::TextColored(ImVec4(0, 1, 0, 1), "RMSE %.3f", rmse);

            if (ImGui::TreeNode("All RMSE")) {
                for (int i = 0; i < (int) per_cam_rmse.size(); i++) {
                    ImGui::TextColored(ImVec4(0, 1, 0, 1), "%d: %.5f", i, per_cam_rmse.at(i));
                }

                ImGui::TreePop();
            }

            int buffID = dataManager.sparseGridData.mlp.color_correct_buffer.getID();
            if (buffID > 0 && ImGui::TreeNode("Color correction")) {

                ColorCorrectionData correction = ((ColorCorrectionData *) (glMapNamedBuffer(buffID,
                                                                                            GL_READ_ONLY)))[selectedCam];
                glUnmapNamedBuffer(buffID);

                ImVec2 plotSize = ImVec2(ImGui::GetContentRegionAvailWidth() - 20, 250);
                ImPlotFlags flags = ImPlotFlags_YAxis2;
                ImPlotAxisFlags X_flags = ImPlotAxisFlags_AutoFit;
                ImPlotAxisFlags Y_flags = ImPlotAxisFlags_Lock;

                std::vector<float> x(CURVE_POINTS, 0.0f);
                std::vector<float> r(CURVE_POINTS, 0.0f);
                std::vector<float> g(CURVE_POINTS, 0.0f);
                std::vector<float> b(CURVE_POINTS, 0.0f);
                std::vector<float> r2(CURVE_POINTS, 0.0f);
                std::vector<float> g2(CURVE_POINTS, 0.0f);
                std::vector<float> b2(CURVE_POINTS, 0.0f);

                for (int i = 0; i < CURVE_POINTS; i++) {
                    x[i] = float(i) / float(CURVE_POINTS - 1);
                    r[i] = correction.convolved_curve[i].x;
                    g[i] = correction.convolved_curve[i].y;
                    b[i] = correction.convolved_curve[i].z;
                    r2[i] = correction.curve[i].x;
                    g2[i] = correction.curve[i].y;
                    b2[i] = correction.curve[i].z;
                }

                static bool convolved_curves = true;
                ImGui::Checkbox("Convolved Curves", &convolved_curves);
                ImPlot::SetNextPlotLimitsY(0.0f, 1.0f, ImGuiCond_Always, ImPlotYAxis_1);
                bool ok = ImPlot::BeginPlot(
                        "Correction Curves",
                        "x", "y",
                        plotSize, flags, X_flags, Y_flags);
                if (ok) {
                    ImPlot::SetLegendLocation(ImPlotLocation_South, ImPlotOrientation_Horizontal, true);
                    ImPlot::SetPlotYAxis(ImPlotYAxis_1);
                    if (convolved_curves) {
                        ImPlot::SetNextLineStyle(ImVec4(1, 0, 0, 1), 1);
                        ImPlot::PlotLine("r", x.data(), r.data(), CURVE_POINTS);
                        ImPlot::SetNextLineStyle(ImVec4(0, 1, 0, 1), 1);
                        ImPlot::PlotLine("g", x.data(), g.data(), CURVE_POINTS);
                        ImPlot::SetNextLineStyle(ImVec4(0, 0, 1, 1), 1);
                        ImPlot::PlotLine("b", x.data(), b.data(), CURVE_POINTS);
                    } else {
                        ImPlot::SetNextLineStyle(ImVec4(1, 0, 0, 1), 1);
                        ImPlot::PlotLine("r", x.data(), r2.data(), CURVE_POINTS);
                        ImPlot::SetNextLineStyle(ImVec4(0, 1, 0, 1), 1);
                        ImPlot::PlotLine("g", x.data(), g2.data(), CURVE_POINTS);
                        ImPlot::SetNextLineStyle(ImVec4(0, 0, 1, 1), 1);
                        ImPlot::PlotLine("b", x.data(), b2.data(), CURVE_POINTS);
                    }

                    ImPlot::EndPlot();
                }


                if (ImGui::TreeNode("details")) {
                    for (int i = 0; i < CURVE_POINTS; i++) {
                        ImGui::Text("curve points %d / %d : ", i, CURVE_POINTS);
                        ImGui::Text("curve %.4f %.4f %.4f", correction.curve[i].x, correction.curve[i].y,
                                    correction.curve[i].z);
                        ImGui::Text("grads %.4f %.4f %.4f", correction.curve_grads[i].x, correction.curve_grads[i].y,
                                    correction.curve_grads[i].z);
                        ImGui::Text("adam g1 %.4f %.4f %.4f", correction.curve_adam_g1[i].x,
                                    correction.curve_adam_g1[i].y, correction.curve_adam_g1[i].z);
                        ImGui::Text("adam g2 %.4f %.4f %.4f", correction.curve_adam_g2[i].x,
                                    correction.curve_adam_g2[i].y, correction.curve_adam_g2[i].z);
                    }
                    ImGui::TreePop();
                }

                ImGui::TreePop();
            }

        }
        ImGui::TreePop();
    }

	ImGui::EndDisabled();
}

void DifferentialRendering::manageActiveCameras(ReconstructionVolume &reconstructionVolume){

	const std::vector<CameraInfo>& cameras = dataManager.getCurrentImageLOD().cameras;

    static int manageActiveOrTestCameras = 0;
    ImGui::RadioButton("Active Cameras", &manageActiveOrTestCameras, 0);
    ImGui::SameLine();
    ImGui::RadioButton("Test Cameras", &manageActiveOrTestCameras, 1);

	if(ImGui::TreeNode("Manage Cameras")){
		const int nCams = cameras.size();

        std::vector<glm::ivec4*> cameras_bitfield(4, nullptr);
        if(manageActiveOrTestCameras == 0){
            cameras_bitfield = {
                &params.getiVec4("activeCameras0"),
                &params.getiVec4("activeCameras1"),
                &params.getiVec4("activeCameras2"),
                &params.getiVec4("activeCameras3")
            };
        }else{
            cameras_bitfield = {
                &params.getiVec4("testCameras0"),
                &params.getiVec4("testCameras1"),
                &params.getiVec4("testCameras2"),
                &params.getiVec4("testCameras3")
            };
        }


		static std::array<bool, MAX_CAMERAS> states = {};
		for(int i=0; i<nCams; i++){
			states[i] = isCameraActive(*cameras_bitfield[i / 128], i % 128);
		}

		const int COLUMNS_COUNT = 5;
		if (ImGui::BeginTable("table_activeCameras", COLUMNS_COUNT, ImGuiTableFlags_Borders))
		{

		int i = 0;
		for (int row = 0; row < (nCams + COLUMNS_COUNT-1) / COLUMNS_COUNT; row++)
		{
			ImGui::TableNextRow();
			for (int column = 0; column < COLUMNS_COUNT; column++)
			{
				ImGui::TableSetColumnIndex(column);
				if(i < nCams){
					char buf[32];
					sprintf(buf, "Cam %d   ", i);
					ImGui::Checkbox(buf, &states[i]);
				}
				i++;
			}
		}
		ImGui::EndTable();
		}
		for(int i=0; i<nCams; i++){
			setCameraActive(*cameras_bitfield[i / 128], i % 128, states[i]);
		}

		ImVec2 buttonSize =  ImVec2(ImGui::GetContentRegionAvailWidth() / 4, ImGui::GetTextLineHeight()*1.5f);
		if(ImGui::Button("Select all", buttonSize)){
			for(int i=0; i<nCams; i++){
				setCameraActive(*cameras_bitfield[i / 128], i % 128, true);
			}
		}
		ImGui::SameLine();
		if(ImGui::Button("De-select all", buttonSize)){
			for(int i=0; i<nCams; i++){
				setCameraActive(*cameras_bitfield[i / 128], i % 128, false);
			}
		}

		ImGui::SameLine();
		if(ImGui::Button("Short focals", buttonSize)){
			for(int i=0; i<nCams; i++){
				float r = 2.0 * cameras.at(i).K[0][0] / cameras.at(i).width;
				setCameraActive(*cameras_bitfield[i / 128], i % 128, r < 1.5);
			}
		}
		ImGui::SameLine();
		if(ImGui::Button("Long focals", buttonSize)){
			for(int i=0; i<nCams; i++){
				float r = 2.0 * cameras.at(i).K[0][0] / cameras.at(i).width;
				setCameraActive(*cameras_bitfield[i / 128], i % 128, r > 1.5);
			}
		}

        for(int i=dataManager.getNbCameras(); i<MAX_CAMERAS; i++){
            setCameraActive(*cameras_bitfield[i / 128], i % 128, false);//disable the non-existing cameras
        }

		ImGui::TreePop();
	}

}

bool DifferentialRendering::step(RenderingBase::Camera* camera,
                                 SparseGrid& sparseGrid,
                                 ReconstructionVolume &reconstructionVolume,
                                 bool autoCoarseToFine,
                                 const std::function<void()>& exportData,
                                 bool marchingCubes){
	bool overflow = false;
	if(dataManager.sparseGridData.getAllocatedVoxelBlocks() == 0){
		return overflow;
	}

    glFinish(); // TODO ?
    auto startCPU = std::chrono::system_clock::now();

    const bool firstLOD = dataManager.getCurrentLOD()+1 == dataManager.imagePyramidLevels;

    const glm::ivec4* activeCameras[4] = {
            &params.getiVec4("activeCameras0"),
            &params.getiVec4("activeCameras1"),
            &params.getiVec4("activeCameras2"),
            &params.getiVec4("activeCameras3")
    };

    const int iteration = dataManager.getIterationsAtCurrentLOD();
    dataManager.currentIteration = iteration;

    if(!dataManager.epoch.nextBatch()){
        dataManager.epoch.prepare(dataManager.getCurrentImageLOD(), dataManager.useVisualHull(),
                                  dataManager.getCamerasPerBatch(), iteration, activeCameras);
        allocateTexelBuffers(dataManager.getCurrentImageLOD());
    }
    const CamBatch& batch = dataManager.epoch.getCurrentBatch();

	dataManager.prepareSceneUniforms();

    clearGrads();
	rayForwardBackward();
    computeNormalRegs();
    featuresSmoothing();
    convolve_grid(false);
    updateVoxels();

    bool DynamicVoxelAllocation = false;
    if(iteration % 5 == 0){
        updateSparseGrid(false, DynamicVoxelAllocation);

        if(dataManager.useEnvmap() && DynamicVoxelAllocation && iteration > 20){
            prepareCudaData.mapResources();
            prepareCudaData.prepareBatchData(dataManager.hyperparameters);
            envmap_cuda.trim(AllocateOrDelete);
            prepareCudaData.unmapResources();
        }
    }

    convolve_grid(true);
    prepareNormals();

	if(marchingCubes){
		reconstructionVolume.extractMesh();
	}

	readOptimizationMetrics();

	dataManager.incrementIterationsAtCurrentLOD();
	if(DynamicVoxelAllocation){
        auto& grid = dataManager.sparseGridData;
        grid.readSparseGridInfo();// Read the number of allocated elements in the grid
        if(dataManager.useEnvmap()){
            dataManager.envmapData->readSparseGridInfo();
        }

        ivec4 voxels_to_change_counter = *(ivec4*)glMapNamedBuffer(grid.voxels_to_change_counter.getID(), GL_READ_ONLY);
        glUnmapNamedBuffer(grid.voxels_to_change_counter.getID());
        const int voxelsToChange = min(voxels_to_change_counter.x, (int)grid.voxels_to_change.getSize());
        grid.setActiveVoxels(voxels_to_change_counter.y);
    }

    auto endCPU = std::chrono::system_clock::now();
    stepTimeCPU = std::chrono::duration_cast<std::chrono::nanoseconds>(endCPU - startCPU);
    totalTimeCPUms += stepTimeCPU.count() * 1.0E-6;

    const bool tooManyIterations = dataManager.getIterationsAtCurrentLOD() >= dataManager.getMaxIterationsPerLOD();
    if(autoCoarseToFine && tooManyIterations){

        //extract the mesh if not done already
        if(!marchingCubes) {
            reconstructionVolume.extractMesh();
        }

        if(dataManager.getCurrentLOD() > 0){
            compactGrid(sparseGrid); // try to reduce the space used up
            zeroUnusedFeaturesAndVoxels();
            extractMeshVertexColors();

            exportData();

            endTime = std::chrono::system_clock::now();
            elapsedTime += std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
            startTime = endTime;
            stats.push_back(Stats{dataManager.getTotalIterations(), (double)elapsedTime.count(), params.getFloat("Sequence#VRAMUsage")});

            trimGrid(sparseGrid);
            nextGridLevelOfDetail(sparseGrid);
            nextImageLevelOfDetail();
        }else if(!finished){
            compactGrid(sparseGrid); // try to reduce the space used up
            zeroUnusedFeaturesAndVoxels();
            extractMeshVertexColors();

            exportData();

            endTime = std::chrono::system_clock::now();
            elapsedTime += std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
            startTime = endTime;
            stats.push_back(Stats{dataManager.getTotalIterations(), (double)elapsedTime.count(), params.getFloat("Sequence#VRAMUsage")});

            setFinished(true);
            params.getBool("RepeatMode") = false;
            printStats();
        }



        return false;
    }

	if(dataManager.sparseGridData.getAllocatedVoxelBlocks() == 0 || overflow){
		setFinished(true);
		params.getBool("RepeatMode") = false;
	}

	if(!finished){
		endTime = std::chrono::system_clock::now();
		elapsedTime += std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
        startTime = endTime;
		elapsed_times.push_back((double)elapsedTime.count());
	}

	return overflow;
}

void DifferentialRendering::updateGUI(RenderingBase::Camera &camera,
                                      SparseGrid& sparseGrid,
                                      ReconstructionVolume &reconstructionVolume,
                                      SharedContext& sharedContext) {
	bool overflow = false;

	ImVec2 buttonSize =  ImVec2(ImGui::GetContentRegionAvailWidth(), ImGui::GetTextLineHeight()*1.5f);

	ImGui::Checkbox("Volume Rendering (V)", &DebugVolumeRendering);
	ImGui::SameLine();
	if(ImGui::Checkbox("Step repeat", &params.getBool("RepeatMode"))){
        if(params.getBool("RepeatMode")){
            startTimer();
        }else{
            stopTimer();
        }
    }
	ImGui::SameLine();
	ImGui::Checkbox("Enable Dynamic Allocation", &params.getBool("DynamicVoxelAllocation"));
	ImGui::Checkbox("Automatic coarse to fine", &params.getBool("AutoCoarseToFine"));
    ImGui::Checkbox("Color Correction", &dataManager.getOptimizeColorCorrection());
    ImGui::SameLine();
    if(dataManager.getOptimizeColorCorrection()){
        ImGui::Checkbox("Per-Channel Correction", &dataManager.getOptimizePerChannelColorCorrection());
        ImGui::SameLine();
    }
    ImGui::Checkbox("Optimize within light spots", &dataManager.getOptimizeWithinLightSpots());
    ImGui::Checkbox("Optimize per cam latent code", &dataManager.getOptimizePerCamLatentCode());


	if(!params.getBool("AutoCoarseToFine")){
		const bool lastImageLOD = dataManager.getCurrentLOD() == 0;
		if(lastImageLOD){
			ImGui::BeginDisabled(true);
		}
		if(ImGui::Button("Next Image & Grid LOD", ImVec2(buttonSize.x*0.33f, buttonSize.y))){
            trimGrid(sparseGrid);
			nextGridLevelOfDetail(sparseGrid);
            nextImageLevelOfDetail();
        }
		ImGui::SameLine();
		if(ImGui::Button("Next Image LOD", ImVec2(buttonSize.x*0.33f, buttonSize.y))){
			nextImageLevelOfDetail();
		}
		if(lastImageLOD){
			ImGui::EndDisabled();
		}
		ImGui::SameLine();
		if(ImGui::Button("Next Grid LOD", ImVec2(buttonSize.x*0.33f, buttonSize.y))){
            trimGrid(sparseGrid);
			nextGridLevelOfDetail(sparseGrid);
		}

        if(dataManager.useEnvmap()){
            if(ImGui::Button("Next Envmap LOD", ImVec2(buttonSize.x*0.33f, buttonSize.y))){
                nextEnvmapLevelOfDetail();
            }
            ImGui::SameLine();
        }

        if(ImGui::Button("Compact Grid", ImVec2(buttonSize.x*0.33f, buttonSize.y))){
            compactGrid(sparseGrid);
        }
        ImGui::SameLine();
        if(ImGui::Button("Zero Unused Features", ImVec2(buttonSize.x*0.33f, buttonSize.y))){
            zeroUnusedFeaturesAndVoxels();
        }

    }

	if(overflow){
		params.getBool("RepeatMode") = false;
	}

	bool repeatMode = params.getBool("RepeatMode");
	bool doStep = false;
	if(repeatMode){
		doStep = true;
	}else{
		ImGui::PushButtonRepeat(true);
		doStep = ImGui::Button("Step", buttonSize);
		ImGui::PopButtonRepeat();
		ImGui::Separator();
	}

	ImGuiTabBarFlags tab_bar_flags = ImGuiTabBarFlags_FittingPolicyMask_;
	if (ImGui::BeginTabBar("MyTabBar", tab_bar_flags)) {

        ImVec4 texCol = ImVec4(0, 1, 0, 1);

		const float L = 100.0f;
		if(ImGui::BeginTabItem("Regularizations & Sampling")){

			if(ImGui::TreeNode("Regularizations")){
				ImGui::TextColored(texCol, "Photometric Loss Weight: %.4f", dataManager.getPhotometricLossWeight());
                HelpMarker("Pushes rendered images towards ground truth images.");

                ImGui::TextColored(texCol, "TSDF Gaussian Reg: %.4f", dataManager.getTSDFSmoothingReg());
                HelpMarker("TSDF must be close to its convolved version.");

                ImGui::TextColored(texCol, "Features Laplacian Reg: %.4f", dataManager.getFeaturesLaplacianReg());
                HelpMarker("Features must be smooth.");

                ImGui::TextColored(texCol, "Colors Gaussian Reg: %.4f", dataManager.getColorSmoothingReg());
                HelpMarker("Predicted colors must be close to their convolved version.");

                ImGui::TextColored(texCol, "Eikonal Reg: %.4f", dataManager.getEikonalReg());
				HelpMarker("Ensures the gradients of the tsdf has unit norm.");

                ImGui::TextColored(texCol, "Smooth Normal Reg: %.4f", dataManager.getSmoothNormalReg());
                HelpMarker("Penalize deviations of the normal from its neighbors.");

                ImGui::TextColored(texCol, "Smooth color correction Reg: %.4f", dataManager.getColorCorrectSmoothnessReg());
                HelpMarker("The color correction curves should be smooth.");

				ImGui::TextColored(texCol, "2D Binarization Reg: %.4f", dataManager.getBinarizationReg2D());
				HelpMarker("Penalize non-binary transmittance values");

                ImGui::TextColored(texCol, "3D Binarization Reg: %.4f", dataManager.getBinarizationReg3D());
                HelpMarker("Penalize tsdf values close to zero");

                ImGui::TextColored(texCol, "Mask Regularization: %.4f", dataManager.getMaskRegularization());
                HelpMarker("Penalize the transmittance to match the alpha channel of the input images.");

                ImGui::TextColored(texCol, "Mask Carving Regularization: %.4f", dataManager.getMaskCarvingRegularization());
                HelpMarker("The tsdf should be > 0 for all samples of a ray considered outside the mask.");
                ImGui::TextColored(texCol, "Non-stick regularization: %.4f", dataManager.getNonStickRegularization());
                HelpMarker("Prevents the tsdf from sticking to the borders of the reconstruction volume");

				ImGui::TreePop();
			}
			if(ImGui::TreeNode("Sampling")){
                vec3 W;
                dataManager.prepare_gaussian_weights(&W.x);
                ImGui::TextColored(texCol, "Gaussian Sigma: %.4f", dataManager.getGaussianKernelSigma());
                HelpMarker("Controls the spread of the gaussian used to regularize the TSDF as well as the predicted colors.");
                ImGui::TextColored(texCol, "Kernel Weights: %.3f %.3f %.3f", W.x, W.y, W.z);
                HelpMarker("Weights of the 5x5x5 gaussian kernel, derived from the sigma value above.");

                ImGui::TextColored(texCol, "Density: %.4f", dataManager.getLerpedDensity());
                HelpMarker("Global density value used to compute the volume integral. Higher values correspond to samples more tighly packed near the zero level set.");
                ImGui::TextColored(texCol, "TSDF Inverse Slope: %.4f", dataManager.getTSDFInverseSlope());
                HelpMarker("Slope of the TSDF used in the Eikonal regularization.");
                ImGui::TextColored(texCol, "Min Step size: %.4f", dataManager.getMinStepSize());
                HelpMarker("Lower bound on the adaptive step size, given relative to a voxel's side length.");
                ImGui::TextColored(texCol, "Max Step size: %.4f", dataManager.getMaxStepSize());
                HelpMarker("Upper bound on the adaptive step size, given relative to a voxel's side length.");
                ImGui::TextColored(texCol, "Transmittance step: %.4f", dataManager.getTransmittanceStep());
                HelpMarker("An adaptive step is computed such that the transmittance of the next sample decreases by this given value.");

				ImGui::TreePop();
			}
			if(ImGui::TreeNode("Learning rate")){

                ImGui::TextColored(texCol, "Learning rate: %.4f", dataManager.getLearningRate());
                HelpMarker("Learning rate of the tsdf and of the features.");
                ImGui::TextColored(texCol, "ADAM beta: %.4f %.4f", dataManager.getBeta1(), dataManager.getBeta2());
                HelpMarker("Adam's momentum.");
                ImGui::TextColored(texCol, "MLP Learning rate: %.4f", dataManager.getMLPLearningRate());
                HelpMarker("Learning rate of the MLP weights as well as of the color correction curves parameters.");
                ImGui::TextColored(texCol, "MLP ADAM beta: %.4f %.4f", dataManager.getMLPbeta1(), dataManager.getMLPbeta2());
                HelpMarker("Adam's momentum.");

				ImGui::TreePop();
			}
			if(ImGui::TreeNode("Dynamic Allocation")){
                const float limit = -log(min_transmittance) / dataManager.getLerpedDensity() * dataManager.getAllocationLimitMultiplier();
                const float eps = 1.25f;

                ImGui::TextColored(texCol, "Allocation limit multiplier: %.4f",
                                   dataManager.getAllocationLimitMultiplier());
                HelpMarker("Determines the width of the band of allocated voxels around the zero level set. The density is also taken into account.");
				ImGui::TextColored(texCol, "Allocation Threshold: %.3f", limit * eps);
                HelpMarker("Samples for which the tsdf is greater than this value are considered negligible.");
				ImGui::TreePop();
			}
			if(ImGui::TreeNode("Batching")){
                ImGui::TextColored(texCol, "Cameras Per Batch: %d", dataManager.getCamerasPerBatch());
                HelpMarker("Number of cameras used per iteration.");
                ImGui::TextColored(texCol, "Iterations per LOD: %d", dataManager.getMaxIterationsPerLOD());
                HelpMarker("Number of iterations before moving to the next LOD");

                ImGui::TreePop();
			}
			ImGui::EndTabItem();
		}
		overflow |= displayStatusMsg(sparseGrid, reconstructionVolume);

		if(ImGui::BeginTabItem("Cameras")){
			manageActiveCameras(reconstructionVolume);
			manageCameraSettings();
			ImGui::EndTabItem();
		}

		if(ImGui::BeginTabItem("Samples")){
            renderDDAGUI();
			ImGui::EndTabItem();
		}

		ImGui::EndTabBar();
	}


	if(doStep){
		overflow |= step(&camera, sparseGrid, reconstructionVolume, params.getBool("AutoCoarseToFine"), [](){}, true);
	}


	if(overflow){
		params.getBool("RepeatMode") = false;
	}


	if(ImGui::Button("Export volumetric data to tmp")){
		auto time = std::time(nullptr);
		std::stringstream ss;
		ss << std::put_time(std::localtime(&time), "%Y-%m-%d_%H-%M-%S"); // ISO 8601 without timezone information.
		auto s = ss.str();
		std::replace(s.begin(), s.end(), ':', '-');
		std::string path =  "/tmp/" + ss.str() + "/volumeData.zip";

        std::string dir = "/tmp/" + ss.str();
        if (!std::filesystem::is_directory(dir) || !std::filesystem::exists(dir)) {
            std::filesystem::create_directory(dir);
        }

        std::cout <<"Not implemented!" <<std::endl;
        // todo
//		SequenceLoader::exportVolumetricData(dataManager, &sparseGrid, path, 0, 0, 0);
	}
}

bool DifferentialRendering::reset(){
	bool overflow = false;

	auto& imageLOD = dataManager.getCurrentImageLOD();

	stats.clear();
	pixel_errors.clear();
	elapsed_times.clear();

    dataManager.resetIterations();
	resetTexelBuffers(imageLOD);

	per_cam_rmse = std::vector<float>(dataManager.getNbCameras());
	per_cam_psnr = std::vector<float>(dataManager.getNbCameras());
    per_cam_rays = std::vector<int>(dataManager.getNbCameras());

	initialized = !overflow;
    AllocateOrDelete = 0;
	return overflow;
}

bool DifferentialRendering::initBuffers(){
	if(dataManager.sparseGridData.getAllocatedVoxelBlocks() == 0){
		return false;
	}
	bool overflow = false;

	auto& imageLOD = dataManager.getCurrentImageLOD();
    const glm::ivec4* activeCameras[4] = {
            &params.getiVec4("activeCameras0"),
            &params.getiVec4("activeCameras1"),
            &params.getiVec4("activeCameras2"),
            &params.getiVec4("activeCameras3")
    };
	dataManager.epoch.prepare(dataManager.getCurrentImageLOD(), dataManager.useVisualHull(),
                              dataManager.getCamerasPerBatch(), 0, activeCameras);

	allocateTexelBuffers(imageLOD);


	initialized = !overflow;
	return overflow;
}

void DifferentialRendering::convolve_grid(bool forward){
    dataManager.prepareDebugBlock();

    auto& q = timers[CONVOLVE_TSDF].push_back();
    q.begin();

    auto call_tsdf_convolve = [this](int mode){
        convolve_tsdf_Shader.loadInt("CONVOLUTION_MODE", mode);
        glDispatchCompute(SM_COUNT, 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
    };

    convolve_tsdf_Shader.start();
    if(forward){
        call_tsdf_convolve(0);
        if(dataManager.sparseGridData.convolved_tsdf2){
            call_tsdf_convolve(1);
        }
    }else{
        call_tsdf_convolve(2);
    }
    convolve_tsdf_Shader.stop();

    q.end();
    dataManager.checkErrors();

}

void DifferentialRendering::clearGrads(){
    auto& q = timers.at(CLEAR_GRADS).push_back();
    q.begin();
    const ivec4 zero32i = ivec4(0);
    const vec4 zero32f = vec4(0.0f);
    const f16vec4 zero16f = f16vec4(vec4(0.0f));
    dataManager.sparseGridData.normals_grads->clear(&zero16f);
    dataManager.sparseGridData.tsdf_grads->clear(&zero16f);
    dataManager.sparseGridData.convolved_tsdf_grads->clear(&zero16f);
    for(int i=0; i<dataManager.getMLP_Surface_Feature_Bands(); i++){
        dataManager.sparseGridData.features->features_grads[i].clear(GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT,&zero16f);
    }
    for(int i=0; i<dataManager.getMLP_Angular_Feature_Bands(); i++){
        dataManager.sparseGridData.angular_features->features_grads[i].clear(GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT,&zero16f);
    }
    dataManager.sparseGridData.visibilityCounters.clear(GL_R8UI, GL_RED_INTEGER, GL_INT, &zero32i);

    q.end();
}

void DifferentialRendering::rayForwardBackward(){
    const CamBatch& batch = dataManager.epoch.getCurrentBatch();

    const bool SparseMode = dataManager.useVisualHull();
    const int currentLOD = dataManager.getCurrentLOD();
    const bool firstLOD = currentLOD+1 == dataManager.imagePyramidLevels;

    const auto& imgLod = dataManager.getCurrentImageLOD();

    std::vector<Color_Correction::BackgroundShadowMapStruct> bg_structs;
    if(dataManager.useBackgrounds() && dataManager.trainBackgroundShadowMaps()){
        bg_structs.reserve(batch.cameras.size());
        for(auto camIdx : batch.cameras){
            auto& camInfo = dataManager.getCurrentImageLOD().cameras[camIdx];
            bg_structs.emplace_back(camInfo.background_shadowmap->getCudaSurfObj(),
                                    (float*)camInfo.background_shadowmap_grad.getCudaPtr(),
                                    camInfo.background_shadowmap_adam->getCudaSurfObj(),
                                    camInfo.background_shadowmap->getWidth(),
                                    camInfo.background_shadowmap->getHeight());
        }
    }

    prepareCudaData.mapResources();
    prepareCudaData.prepareBatchData(dataManager.hyperparameters);

    // Clear MLP & color correction grads
    mlp_cuda.call_clear_grads(false, batch.cameras, bg_structs);

    if(dataManager.useEnvmap()){
        envmap_cuda.clearGrads();
    }

    const bool frustum_culling = params.getBool("FrustumCulling");

    for(int batch_index = 0; batch_index < batch.nbCams; batch_index++){
        prepareCudaData.prepareCamData(batch, batch_index, SparseMode);

        auto& perCamData = prepareCudaData.cudaUniforms.perCamData;
        int tilesX, tilesY;
        if(perCamData.SparseMode){
            tilesX = perCamData.tiles_count;
            tilesY = 1;
        }else{
            tilesX = (perCamData.imageSizeAtLOD.x + 7) / 8;
            tilesY = (perCamData.imageSizeAtLOD.y + 7) / 8;
        }

        // Precompute shading + blur colors + clear color grads
        mlp_cuda.call_forward_pass(SM_COUNT, true, false, frustum_culling);

        // Ray marching forward pass
        volumeRendering_cuda.call_forward(SM_COUNT, tilesX, tilesY, true);

        if(dataManager.useEnvmap()){
            envmap_cuda.forward(tilesX, tilesY);
        }

        // Apply color correction and compute the loss
        mlp_cuda.call_color_mapping(SM_COUNT, true);

        // Ray marching backward pass
        volumeRendering_cuda.call_backward(tilesX, tilesY);

        if(dataManager.useEnvmap()){
            envmap_cuda.backward(tilesX, tilesY);
        }

        // Accumulate photometric grads to tsdf
        mlp_cuda.call_accumulate_tsdf_grads(SM_COUNT);

		// Shading backward pass
        mlp_cuda.call_backward_pass(SM_COUNT, frustum_culling);
    }

    // optimizer step on MLP & color correction
    mlp_cuda.call_update(batch.cameras, firstLOD, dataManager.getIgnoreFresnelTerm(), bg_structs);

    if(dataManager.useEnvmap()){
        envmap_cuda.update();
    }

    prepareCudaData.unmapResources();

}

void DifferentialRendering::computeNormalRegs(){
    auto& q = timers.at(NORMALS_REGS).push_back();
    q.begin();
    dataManager.prepareDebugBlock();
    normalRegsShader.start();
    glDispatchCompute(dataManager.sparseGridData.getAllocatedVoxelBlocks(), 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    normalRegsShader.stop();
    dataManager.checkErrors();
    q.end();
}

void DifferentialRendering::featuresSmoothing(){
    const int sh_order = dataManager.getAngularFeaturesSHOrder();
    const int fine_blocks = dataManager.sparseGridData.getAllocatedVoxelBlocks();
    const int coarse_blocks = dataManager.sparseGridData.getAllocatedOccupancyBlocks();
    const int angular_features_groups = divUp((8 * sh_order * sh_order) * coarse_blocks, 256);

    auto& q = timers.at(FEATURES_SPATIAL_SMOOTHING).push_back();
    q.begin();
    dataManager.prepareDebugBlock();

    if(dataManager.hyperparameters.FeaturesLaplacianReg > 0){
        laplacian_features_Shader.start();
        for(int Band=0; Band < dataManager.getMLP_Surface_Feature_Bands(); Band++){
            laplacian_features_Shader.loadInt("Band", Band);
            glDispatchCompute(coarse_blocks * 3, 1, 1);
        }
        laplacian_features_Shader.stop();
    }

    if(dataManager.hyperparameters.AngularFeaturesSpatialSmoothness > 0){
        smooth_angular_features_Shader.start();
        for(int Band = 0; Band < dataManager.getMLP_Angular_Feature_Bands(); Band++){
            smooth_angular_features_Shader.loadInt("Band", Band);
            glDispatchCompute(angular_features_groups, 1, 1);
        }
        smooth_angular_features_Shader.stop();
    }

    glMemoryBarrier(GL_ALL_BARRIER_BITS);

    dataManager.checkErrors();
    q.end();
}

void DifferentialRendering::zeroUnusedFeaturesAndVoxels(){
    dataManager.prepareDebugBlock();
    zeroUnusedFeaturesShader.start();
    glDispatchCompute(dataManager.sparseGridData.getAllocatedOccupancyBlocks() * 3, 1, 1);
    zeroUnusedFeaturesShader.stop();
    zeroUnusedVoxelsShader.start();
    glDispatchCompute(dataManager.sparseGridData.getAllocatedVoxelBlocks(), 1, 1);
    zeroUnusedVoxelsShader.stop();
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    dataManager.checkErrors();
}

void DifferentialRendering::updateVoxels(){
    const int sh_order = dataManager.getAngularFeaturesSHOrder();
    const int fine_blocks = dataManager.sparseGridData.getAllocatedVoxelBlocks();
    const int coarse_blocks = dataManager.sparseGridData.getAllocatedOccupancyBlocks();
    const int angular_features_groups = divUp((8 * sh_order * sh_order) * coarse_blocks, 256);


    auto& q = timers.at(UPDATE_VOXELS).push_back();
    q.begin();
    dataManager.prepareDebugBlock();
    update_tsdf_Shader.start();
    glDispatchCompute(fine_blocks, 1, 1);
    update_tsdf_Shader.stop();

    update_features_Shader.start();
    for(int Band=0; Band < dataManager.getMLP_Surface_Feature_Bands(); Band++){
        update_features_Shader.loadInt("Band", Band);
        glDispatchCompute(coarse_blocks * 3, 1, 1);
    }
    update_features_Shader.stop();

    update_angular_features_Shader.start();
    for(int Band=0; Band < dataManager.getMLP_Angular_Feature_Bands(); Band++){
        update_angular_features_Shader.loadInt("Band", Band);
        glDispatchCompute(angular_features_groups, 1, 1);
    }
    update_angular_features_Shader.stop();
    glMemoryBarrier(GL_ALL_BARRIER_BITS);

    copy_angular_features_Shader.start();
    for(int Band=0; Band < dataManager.getMLP_Angular_Feature_Bands(); Band++){
        copy_angular_features_Shader.loadInt("Band", Band);
        glDispatchCompute(angular_features_groups, 1, 1);
    }
    copy_angular_features_Shader.stop();
    glMemoryBarrier(GL_ALL_BARRIER_BITS);

    dataManager.checkErrors();
    q.end();
}

void DifferentialRendering::prepareNormals(){
    auto& q = timers.at(PREPARE_NORMALS).push_back();
    q.begin();
    dataManager.prepareDebugBlock();
    prepareNormalsShader.start();
    glDispatchCompute(dataManager.sparseGridData.getAllocatedVoxelBlocks(), 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    prepareNormalsShader.stop();
    dataManager.checkErrors();
    q.end();
}

void DifferentialRendering::updateSparseGrid(bool initialization, bool& DynamicVoxelAllocation){
	if(dataManager.sparseGridData.getAllocatedVoxelBlocks() == 0){
		return;
	}
	auto& grid = dataManager.sparseGridData;
	const int iteration = dataManager.getIterationsAtCurrentLOD();

	DynamicVoxelAllocation = params.getBool("DynamicVoxelAllocation");
	const bool firstLOD = dataManager.getCurrentLOD() == dataManager.imagePyramidLevels-1;

	if(initialization){
		dataManager.prepareSceneUniforms();
		DynamicVoxelAllocation = false;
	}

	// reset the counter of voxels to change
	const ivec4 zero = ivec4(0);
	grid.voxels_to_change_counter.storeData(&zero.x, 4, GL_MAP_READ_BIT);
	grid.voxels_to_change.clearData(GL_RGBA32I, GL_RGBA, GL_INT, &zero.x);

	float allocationThreshold = -log(min_transmittance) / dataManager.getLerpedDensity() *
            dataManager.getAllocationLimitMultiplier();
    allocationThreshold = clamp(allocationThreshold, 0.4f, 10.0f);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, grid.voxels_to_change_counter.getID());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, grid.voxels_to_change.getID());

    auto& q = timers.at(UPDATE_SPARSE_GRID).push_back();
    q.begin();
    if(DynamicVoxelAllocation){
        dataManager.prepareDebugBlock();
        updateSparseGridShader.start();
        updateSparseGridShader.loadFloat("allocationThreshold", allocationThreshold);
        updateSparseGridShader.loadInt("AllocateOrDelete", AllocateOrDelete);
        glDispatchCompute(dataManager.sparseGridData.getAllocatedVoxelBlocks(), 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        updateSparseGridShader.stop();
        dataManager.checkErrors();

        dataManager.prepareDebugBlock();
        deleteOrCreateVoxelsShader.start();
        deleteOrCreateVoxelsShader.loadInt("AllocateOrDelete", AllocateOrDelete);
        if(AllocateOrDelete){
            for(int stage = 0; stage < 3; stage ++){
                deleteOrCreateVoxelsShader.loadInt("Stage", stage);
                glDispatchCompute(SM_COUNT, 1, 1);
                glMemoryBarrier(GL_ALL_BARRIER_BITS);
            }
        }else{
            glDispatchCompute(SM_COUNT, 1, 1);
            glMemoryBarrier(GL_ALL_BARRIER_BITS);
        }
        deleteOrCreateVoxelsShader.stop();
        dataManager.checkErrors();
        AllocateOrDelete = 1-AllocateOrDelete; // flip
    }

    computeInterpolationMasksShader.start();
    glDispatchCompute(dataManager.sparseGridData.getAllocatedVoxelBlocks(), 1, 1);
    computeInterpolationMasksShader.stop();

    computeTileNeighborsShader.start();
    glDispatchCompute(dataManager.sparseGridData.getAllocatedOccupancyBlocks(), 1, 1);
    computeTileNeighborsShader.stop();
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    q.end();

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, 0);

}

void DifferentialRendering::initEnvmapLerpMasks(){
    prepareCudaData.prepareBatchData(dataManager.hyperparameters);
    prepareCudaData.mapResources();
    envmap_cuda.initLerpMasks();
    prepareCudaData.unmapResources();
}

void DifferentialRendering::readOptimizationMetrics(){

	vec4* metrics = (vec4*)glMapNamedBuffer(dataManager.camera_metrics.getID(), GL_READ_ONLY);
	glUnmapNamedBuffer(dataManager.camera_metrics.getID());

    float total_valid_rays = 0.0f;
	float total_l2_loss = 0.0f;
	float totalRays = 0;
	for(int i=0; i<dataManager.getNbCameras(); i++){
		const float rays = dataManager.getPerCameraRays(i);

		float l2_loss = metrics[i].x;
        float valid_rays = metrics[i].y;

		if(l2_loss > 0){
            total_l2_loss += l2_loss;
            total_valid_rays += valid_rays;
			totalRays += valid_rays;

			float rmse = sqrt(l2_loss / (valid_rays * 3.0f));
			per_cam_rmse.at(i) = rmse;
			per_cam_psnr.at(i) = 20.0 * log10(1.0f / rmse);
            per_cam_rays.at(i) = valid_rays;
		}
	}

	pixel_errors.push_back(sqrt(total_l2_loss / (totalRays * 3.0f)));

}


void DifferentialRendering::resetTexelBuffers(ImageLOD & imageLOD){
	imageLOD.rendered_color_transmittance.reset();
	imageLOD.cinf_transmittance.reset();
	imageLOD.dLoss_dCinf_transmittance.reset();

    imageLOD.dense_rendered_color_transmittance.clear();
    imageLOD.dense_cinf_transmittance.clear();
    imageLOD.dense_dLoss_dCinf_transmittance.clear();
    imageLOD.dense_envmap_cinf_transmittance.clear();
    imageLOD.dense_envmap_dLoss_dCinf_transmittance.clear();
}

bool DifferentialRendering::allocateTexelBuffers(ImageLOD & imageLOD){

    const auto& epoch = dataManager.epoch;
    const bool useEnvmap = dataManager.useEnvmap();

    if(dataManager.useVisualHull()){
        // Sparse mode
        const int tiles = epoch.MAX_NEEDED_TILES;

        if(imageLOD.rendered_color_transmittance.getSize() == tiles * DEPTHMAP_TILE_SIZE){
            return false;
        }

        imageLOD.rendered_color_transmittance.storeData(nullptr, tiles * DEPTHMAP_TILE_SIZE, GL_MAP_READ_BIT, true);
        imageLOD.cinf_transmittance.storeData(nullptr, tiles * DEPTHMAP_TILE_SIZE, GL_MAP_READ_BIT, true);
        imageLOD.dLoss_dCinf_transmittance.storeData(nullptr, tiles * DEPTHMAP_TILE_SIZE, GL_MAP_READ_BIT, true);

        const vec4 zero = vec4(0.0f);
        imageLOD.rendered_color_transmittance.clearData(GL_RGBA16F, GL_RGBA, GL_FLOAT, &zero);
        imageLOD.cinf_transmittance.clearData(GL_RGBA16F, GL_RGBA, GL_FLOAT, &zero);
        imageLOD.dLoss_dCinf_transmittance.clearData(GL_RGBA16F, GL_RGBA, GL_FLOAT, &zero);
    }else{
        // Dense mode

        if((int)imageLOD.dense_cinf_transmittance.size() == epoch.camsPerBatch &&
            imageLOD.dense_cinf_transmittance[0]->getSize() == epoch.MAX_IMG_SIZE){
            return false;
        }

        imageLOD.dense_rendered_color_transmittance.clear();
        imageLOD.dense_cinf_transmittance.clear();
        imageLOD.dense_dLoss_dCinf_transmittance.clear();
        if(useEnvmap) {
            imageLOD.dense_envmap_cinf_transmittance.clear();
            imageLOD.dense_envmap_dLoss_dCinf_transmittance.clear();
        }

        imageLOD.dense_rendered_color_transmittance.reserve(epoch.camsPerBatch);
        imageLOD.dense_cinf_transmittance.reserve(epoch.camsPerBatch);
        imageLOD.dense_dLoss_dCinf_transmittance.reserve(epoch.camsPerBatch);
        if(useEnvmap) {
            imageLOD.dense_envmap_cinf_transmittance.reserve(epoch.camsPerBatch);
            imageLOD.dense_envmap_dLoss_dCinf_transmittance.reserve(epoch.camsPerBatch);
        }

        const auto alloc_dense_tex = [](int width, int height, int internalFormat=GL_RGBA16F){
            const vec4 zero = vec4(0.0f);
            auto tex = std::make_unique<RenderingBase::Texture2D>(
                    "", &zero, width, height, internalFormat,GL_RGBA, GL_FLOAT, true, true);
            tex->makeBindless();
            tex->makeTextureHandleResident(true);
            tex->makeImageHandleResident(true, GL_READ_WRITE);
            return tex;
        };

        const auto& batch = epoch.getCurrentBatch();
        const int width = epoch.MAX_IMG_SIZE.x;
        const int height = epoch.MAX_IMG_SIZE.y;
        for(int i=0; i<epoch.camsPerBatch; i++){
            imageLOD.dense_rendered_color_transmittance.push_back(alloc_dense_tex(width, height));
            imageLOD.dense_cinf_transmittance.push_back(alloc_dense_tex(width, height));
            imageLOD.dense_dLoss_dCinf_transmittance.push_back(alloc_dense_tex(width, height));
            if(useEnvmap) {
                imageLOD.dense_envmap_cinf_transmittance.push_back(alloc_dense_tex(width, height));
                imageLOD.dense_envmap_dLoss_dCinf_transmittance.push_back(alloc_dense_tex(width, height));
            }
        }
    }

	return true;
}


void DifferentialRendering::allocateBackgroundShadowMaps(bool init){
    auto& imageLOD = dataManager.getCurrentImageLOD();
    for(CameraInfo& camInfo : imageLOD.cameras){
        const int w = (camInfo.width+7)/8+1;
        const int h = (camInfo.height+7)/8+1;
        camInfo.background_shadowmap = std::make_unique<RenderingBase::Texture2D>(
                "background_shadowmap", nullptr, w, h,GL_R32F, GL_RED, GL_FLOAT, true, true);
        camInfo.background_shadowmap_adam = std::make_unique<RenderingBase::Texture2D>(
                "background_shadowmap_adam", nullptr, w, h,GL_RG32F, GL_RG, GL_FLOAT, true, true);

        if(init){
            const float one = 1.0f;
            camInfo.background_shadowmap->clear((void *) &one, GL_FLOAT);
        }

        camInfo.background_shadowmap->makeBindless();
        camInfo.background_shadowmap->makeTextureHandleResident(true);
        camInfo.background_shadowmap->makeImageHandleResident(true, GL_READ_WRITE);
        camInfo.background_shadowmap_adam->makeBindless();
        camInfo.background_shadowmap_adam->makeTextureHandleResident(true);
        camInfo.background_shadowmap_adam->makeImageHandleResident(true, GL_READ_WRITE);

        camInfo.background_shadowmap_grad.storeData(nullptr, w*h, 0, true, true, true);
    }
}

void DifferentialRendering::deleteBackgroundShadowMaps(ImageLOD& imageLOD){
    for(CameraInfo& camInfo : imageLOD.cameras){
        camInfo.background_shadowmap.reset();
        camInfo.background_shadowmap_grad.reset();
        camInfo.background_shadowmap_adam.reset();
    }
}

void DifferentialRendering::nextImageLevelOfDetail(){
	if(dataManager.sparseGridData.getAllocatedVoxelBlocks() == 0){
		return;
	}

	{
		auto& imageLOD = dataManager.getCurrentImageLOD();
		imageLOD.tileDescriptors2D.reset();
		imageLOD.tiles2D.reset();

		for(CameraInfo& camInfo : imageLOD.cameras){
			camInfo.texture.reset();
		}

		resetTexelBuffers(imageLOD);
	}

	dataManager.nextLOD();
	auto& imageLOD = dataManager.getCurrentImageLOD();
	auto& previousLOD = dataManager.imageLODs.at(dataManager.getCurrentLOD()+1);

	params.getInt("Sequence#SelectedLOD") = dataManager.getCurrentLOD();
    const glm::ivec4* activeCameras[4] = {
            &params.getiVec4("activeCameras0"),
            &params.getiVec4("activeCameras1"),
            &params.getiVec4("activeCameras2"),
            &params.getiVec4("activeCameras3")
    };
	dataManager.epoch.prepare(dataManager.getCurrentImageLOD(), dataManager.useVisualHull(),
                              dataManager.getCamerasPerBatch(), 0, activeCameras);

	allocateTexelBuffers(imageLOD);

	for(CameraInfo& camInfo : previousLOD.cameras){
		camInfo.occupancy.reset();
	}

    if(dataManager.useBackgrounds() && dataManager.trainBackgroundShadowMaps()){
        allocateBackgroundShadowMaps(false);
        prepareCudaData.mapResources();
        for(int camIdx = 0; camIdx < previousLOD.getNBCameras(); camIdx++){
            auto& sm0 = previousLOD.cameras[camIdx].background_shadowmap;
            auto& sm1 = imageLOD.cameras[camIdx].background_shadowmap;
            auto s0 = Color_Correction::BackgroundShadowMapStruct{
                    sm0->getCudaSurfObj(), nullptr, 0, sm0->getWidth(), sm0->getHeight()};
            auto s1 = Color_Correction::BackgroundShadowMapStruct{
                    sm1->getCudaSurfObj(), nullptr, 0, sm1->getWidth(), sm1->getHeight()};
            mlp_cuda.call_upscale_bg_shadowmap(s0, s1);
        }
        prepareCudaData.unmapResources();
        deleteBackgroundShadowMaps(previousLOD);
    }

    per_cam_rmse = std::vector<float>(dataManager.getNbCameras());
    per_cam_psnr = std::vector<float>(dataManager.getNbCameras());
    per_cam_rays = std::vector<int>(dataManager.getNbCameras());
}


void DifferentialRendering::trimGrid(SparseGrid& grid){
    return;
// do some trimming if allowed to
//    bool dynamicAllocation = true;
//    while(dynamicAllocation){
//        AllocateOrDelete = 0;
//        updateSparseGrid(false, dynamicAllocation, 0.85f);
//
//        if(!dynamicAllocation){
//            break;
//        }
//
//        dataManager.sparseGridData.readSparseGridInfo();// Read the number of remaining leaves in the grid
//        auto& voxels_to_change_counter = dataManager.sparseGridData.voxels_to_change_counter;
//        ivec4 counter = *(ivec4*)glMapNamedBuffer(voxels_to_change_counter.getID(), GL_READ_ONLY);
//        glUnmapNamedBuffer(voxels_to_change_counter.getID());
//        const int maxVoxelsToChange = (int)dataManager.sparseGridData.voxels_to_change.getSize();
//        const int deletedVoxels = min(counter.x, maxVoxelsToChange);
//        dataManager.sparseGridData.setActiveVoxels(counter.y);
//
//        std::cout <<"Deleted " <<deletedVoxels <<" voxels." <<std::endl;
//        if(deletedVoxels < maxVoxelsToChange){
//            break;
//        }
//    }
}

void DifferentialRendering::nextGridLevelOfDetail(SparseGrid& grid){
	if(dataManager.sparseGridData.getAllocatedVoxelBlocks() == 0){
		return;
	}
	auto& sparseGridData = dataManager.sparseGridData;

	// move the data to the previous lod
    UpscaleData* previous_lod = sparseGridData.move2upscale();
    previous_lod->features->keepUpscaleData();
    previous_lod->angular_features->keepUpscaleData();
    previous_lod->tsdf.reset();

    const PreviousLODGPU previous_lod_gpu = previous_lod->toGL();

    BindlessBuffer<PreviousLODGPU> upscaleDataUBO;
    upscaleDataUBO.storeData(&previous_lod_gpu, 1, 0);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, upscaleDataUBO.getID());

    sparseGridData.features = std::make_unique<FeaturesCPU>();
    sparseGridData.angular_features = std::make_unique<AngularFeaturesCPU>();

	// inititalize the new lod
	const float voxelSize = sparseGridData.voxel_size * 0.5f;
	sparseGridData.voxel_size = voxelSize;
	sparseGridData.voxels_per_side = ivec3(round(sparseGridData.volumeExtents / voxelSize));
	sparseGridData.free_blocks_count_vector = std::vector<int>(3);
	for(int i=0; i<3; i++){
        sparseGridData.blockDescriptorLevel[i] = std::make_unique<BlockDescriptorLevel_CPU>();
		sparseGridData.blockDescriptorLevel[i]->free_blocks_count = &sparseGridData.free_blocks_count_vector[i];
	}

	const ivec3 voxels_per_side = sparseGridData.voxels_per_side;

	const ivec4 zeroes = ivec4(0);
	RenderingBase::VBO AtomicsVBO = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);
	AtomicsVBO.storeData(&zeroes, sizeof(ivec4), GL_STATIC_DRAW);
	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, AtomicsVBO.getID());

	dataManager.prepareSceneUniforms({});
	dataManager.prepareDebugBlock();

	subdivideSparseGridShader.start();
	subdivideSparseGridShader.loadInt("AllocateBlocks", false);
	const int groups = previous_lod->blockDescriptorLevel[1]->capacity;
	glDispatchCompute(groups, 1, 1);
	glMemoryBarrier(GL_ALL_BARRIER_BITS);
	subdivideSparseGridShader.stop();
	dataManager.checkErrors();

	const ivec4 blocks = *(ivec4*)glMapNamedBuffer(AtomicsVBO.getID(), GL_READ_ONLY);
	glUnmapNamedBuffer(AtomicsVBO.getID());

	std::cout <<"Coarse Blocks: " <<blocks.x <<std::endl;
	std::cout <<"Fine Blocks: " <<blocks.y <<std::endl;

	int coarseBlocks = blocks.x;
	int fineBlocks = blocks.y;
	const ivec3 voxelDims = ivec3(ceil(cbrt(fineBlocks))) * 4;

	grid.allocateOccupancy(voxels_per_side, coarseBlocks, fineBlocks);

	// step 2: allocate and write occupancy
	AtomicsVBO.storeData(&zeroes, sizeof(ivec4), GL_STATIC_DRAW);
	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, AtomicsVBO.getID());

	dataManager.prepareSceneUniforms();
	dataManager.prepareDebugBlock();
	subdivideSparseGridShader.start();
	subdivideSparseGridShader.loadInt("AllocateBlocks", true);
	glDispatchCompute(groups, 1, 1);
	glMemoryBarrier(GL_ALL_BARRIER_BITS);
	subdivideSparseGridShader.stop();
	dataManager.checkErrors();

	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);

	// step 3 allocate voxels

	std::cout <<"Allocating Voxel Atlas: " <<voxelDims.x <<"x" <<voxelDims.y <<"x" <<voxelDims.z <<" | ";
	std::cout <<"Compressed Voxel Occupancy: " <<divUp(voxelDims.x, 4) <<"x" <<divUp(voxelDims.y, 4) <<"x" <<divUp(voxelDims.z, 4) <<" " <<std::endl;

    dataManager.allocateVoxelsTextures(voxelDims);

	dataManager.sparseGridData.readSparseGridInfo();
	dataManager.prepareSceneUniforms();

    const int sh_order = dataManager.getAngularFeaturesSHOrder();
    const int fine_blocks = sparseGridData.getAllocatedVoxelBlocks();
    const int coarse_blocks = sparseGridData.getAllocatedOccupancyBlocks();
    const int angular_features_groups = divUp((8 * sh_order * sh_order) * coarse_blocks, 256);


    // upscale the flags
    dataManager.prepareDebugBlock();
    upscale_InOutFlags_Shader.start();
    upscale_InOutFlags_Shader.loadInt("UpscaleCoarseOccupancy", true);
    const int compressedCoarseDims = sparseGridData.getCompressedOccupancyTextureSide(0);
    glDispatchCompute(compressedCoarseDims, compressedCoarseDims, compressedCoarseDims);
    upscale_InOutFlags_Shader.loadInt("UpscaleCoarseOccupancy", false);
    glDispatchCompute(coarse_blocks, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    dataManager.checkErrors();
    upscale_InOutFlags_Shader.stop();

	// upscale the voxels
	dataManager.prepareDebugBlock();
	upscale_tsdf_Shader.start();
	glDispatchCompute(fine_blocks, 1, 1);
	glMemoryBarrier(GL_ALL_BARRIER_BITS);
	dataManager.checkErrors();
    upscale_tsdf_Shader.stop();

    previous_lod->convolved_tsdf.reset();

    grid.allocateFeatures(false);
    dataManager.prepareSceneUniforms();

    upscale_features_Shader.start();
    for(int Band = 0; Band < dataManager.getMLP_Surface_Feature_Bands(); Band++){
        upscale_features_Shader.loadInt("Band", Band);
        glDispatchCompute(coarse_blocks * 3, 1, 1);
    }
    upscale_features_Shader.stop();
    glMemoryBarrier(GL_ALL_BARRIER_BITS);


    upscale_angular_features_Shader.start();
    for(int Band = 0; Band < dataManager.getMLP_Angular_Feature_Bands(); Band++){
        upscale_angular_features_Shader.loadInt("Band", Band);
        glDispatchCompute(angular_features_groups, 1, 1);
    }
    upscale_angular_features_Shader.stop();
    glMemoryBarrier(GL_ALL_BARRIER_BITS);

	sparseGridData.readSparseGridInfo();

    bool dynamicAllocation = false;
    updateSparseGrid(true, dynamicAllocation);

    // reset the previous lod
    glBindBufferBase(GL_UNIFORM_BUFFER, 2, 0);
    delete previous_lod;

//	DisplayedGridLevel = 2;
//    grid.DisplayedGridLevel = 0;

    const glm::ivec4* activeCameras[4] = {
            &params.getiVec4("activeCameras0"),
            &params.getiVec4("activeCameras1"),
            &params.getiVec4("activeCameras2"),
            &params.getiVec4("activeCameras3")
    };
	dataManager.epoch.prepare(dataManager.getCurrentImageLOD(), dataManager.useVisualHull(), dataManager.getCamerasPerBatch(), 0, activeCameras);

    convolve_grid(true);
    prepareNormals();

    std::vector<int> ivec(dataManager.getNbCameras());
    std::iota(ivec.begin(), ivec.end(), 0);
    prepareCudaData.mapResources();
    prepareCudaData.prepareBatchData(dataManager.hyperparameters);

    mlp_cuda.call_clear_grads(true,ivec, {});
    prepareCudaData.unmapResources();
}

void DifferentialRendering::compactGrid(SparseGrid& grid){

    auto& sparseGridData = dataManager.sparseGridData;

    const ivec3 voxels_per_side = sparseGridData.voxels_per_side;
    const int coarseBlocks = sparseGridData.getActiveOccupancyBlocks();
    const int fineBlocks = sparseGridData.getActiveVoxelBlocks();
    const ivec3 voxelDims = ivec3(ceil(cbrt(fineBlocks))) * 4;

    // move the data to the previous lod
    UpscaleData* previous_lod = sparseGridData.move2upscale();
    previous_lod->features->keepUpscaleData();
    previous_lod->angular_features->keepUpscaleData();
    const PreviousLODGPU previous_lod_gpu = previous_lod->toGL();

    BindlessBuffer<PreviousLODGPU> upscaleDataUBO;
    upscaleDataUBO.storeData(&previous_lod_gpu, 1, 0);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, upscaleDataUBO.getID());

    sparseGridData.features = std::make_unique<FeaturesCPU>();
    sparseGridData.angular_features = std::make_unique<AngularFeaturesCPU>();

    std::cout <<"Coarse Blocks: " <<coarseBlocks <<std::endl;
    std::cout <<"Fine Blocks: " <<fineBlocks <<std::endl;

    // init hierarchy
    sparseGridData.free_blocks_count_vector = std::vector<int>(3);
    for(int i=0; i<3; i++){
        sparseGridData.blockDescriptorLevel[i] = std::make_unique<BlockDescriptorLevel_CPU>();
        sparseGridData.blockDescriptorLevel[i]->free_blocks_count = &sparseGridData.free_blocks_count_vector[i];
    }
    grid.allocateOccupancy(voxels_per_side, coarseBlocks, fineBlocks);

    // Step 1: transfer occupancy & in/out flags & block descriptors
    {
        glCopyNamedBufferSubData(previous_lod->blockDescriptorLevel[0]->inoutFlags.getID(), sparseGridData.blockDescriptorLevel[0]->inoutFlags.getID(), 0, 0, previous_lod->blockDescriptorLevel[0]->inoutFlags.getDataSize());
        dataManager.prepareSceneUniforms();
        dataManager.prepareDebugBlock();
        moveOccupancyShader.start();
        moveOccupancyShader.loadInt("LEVEL", 1);
        glDispatchCompute(divUp((int)previous_lod->blockDescriptorLevel[1]->blocks.getSize(), 1024), 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        dataManager.checkErrors();
        dataManager.prepareDebugBlock();
        moveOccupancyShader.loadInt("LEVEL", 2);
        glDispatchCompute(divUp((int)previous_lod->blockDescriptorLevel[2]->blocks.getSize(), 1024), 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        subdivideSparseGridShader.stop();
        dataManager.checkErrors();
    }

    std::cout <<"Allocating Voxel Atlas: " <<voxelDims.x <<"x" <<voxelDims.y <<"x" <<voxelDims.z <<" | ";
    std::cout <<"Compressed Voxel Occupancy: " <<divUp(voxelDims.x, 4) <<"x" <<divUp(voxelDims.y, 4) <<"x" <<divUp(voxelDims.z, 4) <<" " <<std::endl;

    dataManager.allocateVoxelsTextures(voxelDims);
    grid.allocateFeatures(false);

    dataManager.sparseGridData.readSparseGridInfo();
    dataManager.prepareSceneUniforms();

    // Step 2: transfer the voxels
    dataManager.prepareDebugBlock();
    moveVoxelsShader.start();
    glDispatchCompute(previous_lod->blockDescriptorLevel[2]->blocks.getSize(), 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    moveVoxelsShader.stop();
    dataManager.checkErrors();

    // Step 3: transfer the features
    const int coarse_blocks = previous_lod->blockDescriptorLevel[1]->blocks.getSize();
    dataManager.prepareDebugBlock();
    moveFeaturesShader.start();
    glDispatchCompute(coarse_blocks, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    moveFeaturesShader.stop();
    dataManager.checkErrors();

    const int sh_order = dataManager.getAngularFeaturesSHOrder();
    const int angular_features_groups = divUp((8 * sh_order * sh_order) * coarse_blocks, 256);
    moveAngularFeaturesShader.start();
    for(int Band = 0; Band < dataManager.getMLP_Angular_Feature_Bands(); Band++){
        moveAngularFeaturesShader.loadInt("Band", Band);
        glDispatchCompute(angular_features_groups, 1, 1);
    }
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    moveAngularFeaturesShader.stop();
    dataManager.checkErrors();


    // delete the previous data
    glBindBufferBase(GL_UNIFORM_BUFFER, 2, 0);
    delete previous_lod;

    convolve_grid(true);
    prepareNormals();

    bool dynamicAllocation = false;
    updateSparseGrid(true, dynamicAllocation);
}

void DifferentialRendering::nextEnvmapLevelOfDetail(){
    UpscaleEnvmapCPU upscaleDataCPU = dataManager.envmapData->prepareUpscaleData();
    CudaEnvmapUpscaleData data = {
            upscaleDataCPU.convolved_tsdfs.getCudaPtr(),
            upscaleDataCPU.convolved_features.getCudaPtr(),
            upscaleDataCPU.packed_angular_features_half_dims,
            upscaleDataCPU.angular_features_lerp->getCudaTexObj(),
            { },
            { },
            (int*)upscaleDataCPU.fine_occupancy.getCudaPtr(),
            (uint64_t*)upscaleDataCPU.fine_occupancy_masks.getCudaPtr(),
            (uint64_t*)upscaleDataCPU.voxel_masks.getCudaPtr(),
            upscaleDataCPU.num_voxel_tiles,
            upscaleDataCPU.num_occupancy_tiles
    };
    for(int i=0; i<6; i++){
        data.coarse_occupancy[i] = (int*)upscaleDataCPU.coarse_occupancy[i].getCudaPtr();
        data.coarse_occupancy_masks[i] = (uint64_t*)upscaleDataCPU.coarse_occupancy_masks[i].getCudaPtr();
        auto toInt4 = [](glm::ivec4 v){
            return int4{v.x, v.y, v.z, v.w};
        };
        data.frustum_voxel_res[i] = toInt4(upscaleDataCPU.frustum_voxel_res[i]);
        data.frustum_fine_res[i] = toInt4(upscaleDataCPU.frustum_fine_res[i]);
        data.frustum_coarse_res[i] = toInt4(upscaleDataCPU.frustum_coarse_res[i]);
        data.frustum_coarser_res[i] = toInt4(upscaleDataCPU.frustum_coarser_res[i]);
    }

    int num_occupancy_tiles, num_voxel_tiles;
    prepareCudaData.mapResources();
    envmap_cuda.countNextLevelOfDetailTiles(num_occupancy_tiles, num_voxel_tiles, data);
    prepareCudaData.unmapResources();
    dataManager.envmapData->allocateUpscaledGrid(num_occupancy_tiles, num_voxel_tiles);

    prepareCudaData.mapResources();
    prepareCudaData.prepareBatchData(dataManager.hyperparameters);
    envmap_cuda.initFromPreviousLevel(data);
    prepareCudaData.unmapResources();

    dataManager.envmapData->readSparseGridInfo();
}

void DifferentialRendering::renderVolumeGUI(){
	if(!DebugVolumeRendering || !dataManager.sparseGridData.initialized){
		return;

	}
	ImGui::Begin("Volume Rendering", &DebugVolumeRendering);   // Pass a pointer to our bool variable (the window will have a closing button that will clear the bool when clicked)

	const char* modes[] = {
			"SPARSE GRID",
			"FINAL_RENDER",
			"C_INF",
			"TRANSMITTANCE",
            "ENVMAP_CINF",
            "ENVMAP_TINF",
            "ENVMAP_AVERAGE_DEPTH",
            "ENVMAP_TOTAL_WEIGHT",
            "ENVMAP_NORMALMAP"
	};
	ImGui::Combo("Mode", &DebugVolumeRenderingMode, modes, 9);
    const char* other_modes[] = {
            "COLOR",
            "NORMAL",
            "NdotV"
    };
    ImGui::Combo("Other Modes", &DebugOtherVolumeRenderingMode, other_modes, 3);

    ImGui::Checkbox("Frustum Culling", &params.getBool("FrustumCulling"));
    ImGui::Checkbox("Freeze Shading", &freeze_shading);
    ImGui::SameLine();
	ImGui::Checkbox("Render DDA Samples", &render_dda_samples);

    ImGui::Text("MLP Modes:");
    ImGui::SameLine();
    ImGui::RadioButton("Colors", &Visualization_Mode, 0);
    ImGui::SameLine();
    ImGui::RadioButton("Angular Features", &Visualization_Mode, 1);
    ImGui::SameLine();
    ImGui::RadioButton("Surface Features", &Visualization_Mode, 2);

    if(Visualization_Mode > 0){
        const int max_bands = Visualization_Mode == 1 ? dataManager.getMLP_Angular_Feature_Bands() : dataManager.getMLP_Surface_Feature_Bands();
        if(max_bands > 1){
            ImGui::SliderInt("Selected Band", &selected_feature_band, 0, max_bands-1);
        }
        selected_feature_band = clamp(selected_feature_band, 0, max_bands-1);
    }else{
        ImGui::Checkbox("Fresnel term", &fresnel_term);
        ImGui::SameLine();
        ImGui::Checkbox("Disable Surface Features", &disable_surface_features);
    }

    if(Visualization_Mode == 0 || Visualization_Mode == 1){
        ImGui::SliderInt("Max SH Order", &Visualization_SH_Order, 0, dataManager.getAngularFeaturesSHOrder());
        Visualization_SH_Order = clamp(Visualization_SH_Order, 0, dataManager.getAngularFeaturesSHOrder());
    }

	ImGui::SliderFloat("Render res", &TraceRenderingRes, 0.1f, 1.0f);
	ImGui::SliderFloat("Render size", &TraceRenderingWidth, 0.1f, 1.0f);
    ImGui::SliderFloat2("Render Offset", &TraceRenderingOffset.x, -1.0f, 1.0f);

	ImGui::ColorEdit3("Background Color", &params.getVec4("DifferentialRendering#BackgroundColor").x, ImGuiColorEditFlags_NoInputs);

	params.getFloat("VolumeRenderingVoxelsLOD") = 0;
	ImGui::Checkbox("Show Color Correction", &params.getBool("ShowColorCorrection"));

	if(DebugVolumeRenderingMode == 0){
		float t = getTimerMs(RENDER_GRID, false);
		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Grid Rendering: %.3f ms", t);
	}else{
        static dvec3 totals = dvec3(0.0f);
        static dvec3 totals_squared = dvec3(0.0f);
        static dvec3 displayMean = dvec3(0.0f);
        static dvec3 displayStdDev = dvec3(0.0f);
        static int frames = 0;
        const float shading = mlp_cuda.getTimerMS(CUDA_SHADING_OPS_FULLSCREEN_RENDER, 1, false);
        const float rayMarching = volumeRendering_cuda.getTimerMS(CUDA_RAYMARCHING_FORWARD_PASS_FULLSCREEN, 1, false);
        const float correct = mlp_cuda.getTimerMS(CUDA_SHADING_OPS_FULLSCREEN_COLOR_CORRECT, 1, false);
        totals += vec3(shading, rayMarching, correct);
        totals_squared += vec3(shading, rayMarching, correct) * vec3(shading, rayMarching, correct);
        frames++;
        if(totals.x + totals.y + totals.z > 1000.0f || frames > 60){
            totals /= frames;
            totals_squared /= frames;
            displayMean = totals;
            displayStdDev = sqrt(totals_squared - totals*totals);
            frames = 0;
            totals = totals_squared = dvec3(0.0f);
        }


        ImGui::TextColored(ImVec4(1, 0, 1, 1), "Avg Shading: %.3f | Render: %.3f | Color: %.3f (ms)", displayMean.x, displayMean.y, displayMean.z);
        ImGui::TextColored(ImVec4(1, 0, 1, 1), "Dev Shading: %.3f | Render: %.3f | Color: %.3f (ms)", displayStdDev.x, displayStdDev.y, displayStdDev.z);

        ImGui::TextColored(ImVec4(1, 0, 1, 1), "Expected framerate: %.1f FPS", 1000.0f / (displayMean.x+displayMean.y+displayMean.z));
	}

    ivec4 steps_counter = *(ivec4*)glMapNamedBuffer(volume_render_steps_counter_buffer.getID(), GL_READ_ONLY);
    glUnmapNamedBuffer(volume_render_steps_counter_buffer.getID());

    const int valid_rays = steps_counter.z;
    const int total_rays = steps_counter.w;
    ImGui::TextColored(ImVec4(1, 0, 1, 1),
                       "Avg Samples: %.1f | Avg Iterations: %.1f | Valid Rays: %.1f %%",
                       float(steps_counter.x) / float(valid_rays),
                       float(steps_counter.y) / float(total_rays),
                       100*float(valid_rays) / float(total_rays));


    ImGui::End();
}

void DifferentialRendering::renderDDAGUI(){

    ImGui::Checkbox("Render DDA Samples", &render_dda_samples);
    if(render_dda_samples){

        auto count_samples = [](std::vector<glm::vec4>& vec, auto& buff){
            vec4* cursor_data = (vec4*)glMapNamedBuffer(buff.getID(), GL_READ_ONLY);
            vec = std::vector<glm::vec4>(cursor_data, cursor_data+dda_buffer_max_samples*3);
            glUnmapNamedBuffer(buff.getID());

            int count = 0;
            for(int i=0; i<dda_buffer_max_samples; i++){
                if(vec[3*i+0] == vec4(0.0f)){
                    break;
                }
                count++;
            }
            return count;
        };

        std::vector<glm::vec4> vec;
        int samples_count = count_samples(vec, dda_buffer);
        if(ImGui::TreeNode("Path", "Path (%d samples)", samples_count)){
            std::vector<double> xs, ys, zs;
            xs.reserve(samples_count);
            ys.reserve(samples_count);
            zs.reserve(samples_count);
            for(int i=0; i<samples_count; i++){
                const vec4 c = vec[3*i+2];
                xs.push_back(c.z);
                ys.push_back(c.y); // Tpartial
                zs.push_back(c.x); // tsdf
            }

            ImVec2 plotSize = ImVec2(ImGui::GetContentRegionAvailWidth() - 20, 250);
            ImPlotFlags flags = ImPlotFlags_YAxis2;
            ImPlotAxisFlags X_flags = ImPlotAxisFlags_AutoFit;
            ImPlotAxisFlags Y_flags = ImPlotAxisFlags_Lock;// | ImPlotAxisFlags_LogScale;

            ImPlot::SetNextPlotLimitsY(0.0f, 1.0f, ImGuiCond_Always, ImPlotYAxis_1);
            ImPlot::SetNextPlotLimitsY(-1.0f, 1.0f, ImGuiCond_Always, ImPlotYAxis_2);
            bool ok = ImPlot::BeginPlot("Path", "t", "Tpartial",
                                        plotSize, flags, X_flags, Y_flags, Y_flags, Y_flags, "tsdf");
            if(ok){
                ImPlot::SetLegendLocation(ImPlotLocation_South, ImPlotOrientation_Horizontal, true);
                ImPlot::SetNextLineStyle(ImVec4(0, 1, 0, 1), 1);
                ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle);
                ImPlot::SetPlotYAxis(ImPlotYAxis_1);
                ImPlot::PlotLine("Tpartial", xs.data(), ys.data(), samples_count);
                ImPlot::SetNextLineStyle(ImVec4(0, 1, 1, 1), 1);
                ImPlot::SetPlotYAxis(ImPlotYAxis_2);
                ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle);
                ImPlot::PlotLine("tsdf", xs.data(), zs.data(), samples_count);
                ImPlot::EndPlot();
            }

            if(ImGui::TreeNode("Details")){
                for(int i=0; i<samples_count; i++){
                    const vec4 a = vec[3*i+0];
                    const vec4 b = vec[3*i+1];
                    const vec4 c = vec[3*i+2];
                    ImGui::Text("Sample %d:", i);
                    ImGui::Text("%.3f %.3f %.3f %.3f", a.x, a.y, a.z, a.w);
                    ImGui::Text("%.3f %.3f %.3f %.3f", b.x, b.y, b.z, b.w);
                    ImGui::Text("%.3f %.3f %.3f %.3f", c.x, c.y, c.z, c.w);
                }
                ImGui::TreePop();
            }

            ImGui::TreePop();
        }

        if(dataManager.useEnvmap()){
            samples_count = count_samples(vec, dataManager.envmapData->envmap_dda_data);
            if(ImGui::TreeNode("EnvmapPath", "Envmap Path (%d samples)", samples_count)){
                std::vector<double> xs, ys, zs;
                xs.reserve(samples_count);
                ys.reserve(samples_count);
                zs.reserve(samples_count);
                for(int i=0; i<samples_count; i++){
                    const vec4 c = vec[3*i+2]; // vec4(density, transmittance, dt, alpha)
                    xs.push_back(i);
                    ys.push_back(c.w); // alpha
                    zs.push_back(c.y); // transmittance
                }

                ImVec2 plotSize = ImVec2(ImGui::GetContentRegionAvailWidth() - 20, 250);
                ImPlotFlags flags = ImPlotFlags_YAxis2;
                ImPlotAxisFlags X_flags = ImPlotAxisFlags_AutoFit;
                ImPlotAxisFlags Y_flags = ImPlotAxisFlags_Lock;// | ImPlotAxisFlags_LogScale;

                ImPlot::SetNextPlotLimitsY(0.0f, 1.0f, ImGuiCond_Always, ImPlotYAxis_1);
                ImPlot::SetNextPlotLimitsY(0.0f, 1.0f, ImGuiCond_Always, ImPlotYAxis_2);
                bool ok = ImPlot::BeginPlot("Path", "sample", "Tpartial",
                                            plotSize, flags, X_flags, Y_flags, Y_flags, Y_flags, "tsdf");
                if(ok){
                    ImPlot::SetLegendLocation(ImPlotLocation_South, ImPlotOrientation_Horizontal, true);
                    ImPlot::SetNextLineStyle(ImVec4(0, 1, 0, 1), 1);
                    ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle);
                    ImPlot::SetPlotYAxis(ImPlotYAxis_1);
                    ImPlot::PlotLine("Tpartial", xs.data(), zs.data(), samples_count);
                    ImPlot::SetNextLineStyle(ImVec4(0, 1, 1, 1), 1);
                    ImPlot::SetPlotYAxis(ImPlotYAxis_2);
                    ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle);
                    ImPlot::PlotLine("Alpha", xs.data(), ys.data(), samples_count);
                    ImPlot::EndPlot();
                }

                if(ImGui::TreeNode("Details")){
                    for(int i=0; i<samples_count; i++){
                        const vec4 a = vec[3*i+0];
                        const vec4 b = vec[3*i+1];
                        const vec4 c = vec[3*i+2];
                        ImGui::Text("Sample %d:", i);
                        ImGui::Text("%.3f %.3f %.3f %.3f", a.x, a.y, a.z, a.w);
                        ImGui::Text("%.3f %.3f %.3f %.3f", b.x, b.y, b.z, b.w);
                        ImGui::Text("%.3f %.3f %.3f %.3f", c.x, c.y, c.z, c.w);
                    }
                    ImGui::TreePop();
                }
                ImGui::TreePop();
            }
        }

    }
}

void DifferentialRendering::renderDDA(RenderingBase::Camera& camera){
	if(!render_dda_samples){
		return;
	}

    auto count_samples = [this](auto& buffer){
        vec4* cursor_data = (vec4*)glMapNamedBuffer(buffer.getID(), GL_READ_ONLY);
        std::vector<glm::vec4> vec(cursor_data, cursor_data+dda_buffer_max_samples*3);
        glUnmapNamedBuffer(buffer.getID());

        int count = 0;
        for(int i=0; i<dda_buffer_max_samples; i++){
            const vec4 a = vec[3*i+0];
            if(a == vec4(0.0f)){
                break;
            }
            count++;
        }
        return count;
    };

    int count = count_samples(dda_buffer);
    int envmap_count = 0;
    if(dataManager.useEnvmap() && dataManager.envmapData){
        envmap_count = count_samples(dataManager.envmapData->envmap_dda_data);
    }

	ddaTestShader.start();
	ddaTestShader.loadMat4("transform", camera.getProjectionViewMatrix());
	RenderingBase::VAO vao;
	vao.bind();
	glDepthMask(GL_FALSE);
	glPointSize(10);
	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, dda_buffer.getID());
	glDrawArrays(GL_POINTS, 0, count);
    if(envmap_count > 0){
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, dataManager.envmapData->envmap_dda_data.getID());
        glDrawArrays(GL_POINTS, 0, envmap_count);
    }
	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
	glDisable(GL_BLEND);
	glDepthMask(GL_TRUE);
	vao.unbind();
	ddaTestShader.stop();

}

void DifferentialRendering::renderVolume(const RenderingBase::Camera &camera, int mlpCamIndex) {
	if(!DebugVolumeRendering || !dataManager.sparseGridData.initialized){
		return;
	}

	glm::mat3 R = glm::mat3(camera.getViewMatrix());
	glm::vec3 T = glm::vec3(camera.getViewMatrix()[3]);

	float a = camera.getProjectionMatrix()[0][0];
	float b = camera.getProjectionMatrix()[1][1];

	const int lod = dataManager.getCurrentLOD();

	float width = ceil(camera.getWindowSize().x * TraceRenderingRes) * (1<<lod);
	float height = ceil(camera.getWindowSize().y * TraceRenderingRes) * (1<<lod);

	glm::mat3 K = glm::transpose(glm::mat3(
			    a * width / 2, 0,         width / 2,
                0,         b * height/2, height/2,
                0,         0,         1));

	glm::mat3 R_GL_TO_CV = glm::mat3(
			1, 0, 0,
			0, -1, 0,
			0, 0, -1);

	R = R_GL_TO_CV * R;
	T = R_GL_TO_CV * T;

	CameraData data;
	data.K = glm::vec4(K[0][0], K[1][1], K[2][0], K[2][1]);
	data.distortion1 = glm::vec4(0.0f);
	data.distortion2 = glm::ivec4(0, 0, (int)width, (int)height);
	glm::mat4x3 cameraTransform = glm::mat4x3(R);
	cameraTransform[3] = T;
	data.cameraTransform = glm::transpose(cameraTransform);

	dataManager.prepareSceneUniforms({data});

	int imgWidth = width / (1<<lod);
	int imgHeight = height / (1<<lod);


	glm::mat4 transform = glm::mat4(1.0f);
	float w = width * TraceRenderingWidth;
	float h = (float)height / width * w;
	transform[0][0] = w / width;
	transform[1][1] = h / height;
	transform[3][0] = 1.0f - w / width + TraceRenderingOffset.x;
	transform[3][1] = -1.0f + h / height + TraceRenderingOffset.y;

	mousePos = camera.getMouseCoords() * TraceRenderingRes;

    const bool ShowColorCorrection = params.getBool("ShowColorCorrection");
    const bool RemoveGround = params.getBool("ReconstructionVolume#RemoveGround");
    const float GroundHeight = params.getFloat("ReconstructionVolume#GroundHeight");

	renderVolumeInternal(0, mlpCamIndex, lod, transform, true, RemoveGround, GroundHeight, ShowColorCorrection, false, ivec2(imgWidth, imgHeight));
}

void DifferentialRendering::renderVolume(int selectedCameraIndex,
                                         const glm::mat4& canvas_transform,
                                         bool RemoveDistortion,
                                         const glm::vec2 mousePosNDC) {
	if(!DebugVolumeRendering || !dataManager.sparseGridData.initialized){
		return;
	}
	dataManager.prepareSceneUniforms();

	const auto &camData = dataManager.imageLODs.at(0).cameras.at(selectedCameraIndex);
	glm::mat4 canvas_inverse = glm::inverse(canvas_transform);

	float x = mousePosNDC.x;
	float y = mousePosNDC.y;

	// in [-1, 1]
	float u = canvas_inverse[0][0] * x + canvas_inverse[3][0];
	float v = canvas_inverse[1][1] * y + canvas_inverse[3][1];

	u = (u * 0.5f + 0.5f) * camData.width;
	v = (v * -0.5f + 0.5f) * camData.height;

	float true_u = u;
	float true_v = v;

	if(RemoveDistortion){
		float fx = camData.K[0][0];
		float fy = camData.K[1][1];
		float cx = camData.K[2][0];
		float cy = camData.K[2][1];

		u = (u - cx) / fx;
		v = (v - cy) / fy;

		glm::vec2 distortedPixels = camData.toPixels(glm::vec2(u, v));
		u = distortedPixels.x;
		v = distortedPixels.y;
	}

	mousePos = floor(glm::vec2(u, v)) / float(1 << dataManager.getCurrentLOD());

	const bool ShowColorCorrection = params.getBool("ShowColorCorrection");

    const ivec2 true_img_size = dataManager.getCurrentImageLOD().cameras.at(selectedCameraIndex).size();
    const vec2 uv_scale = vec2(camData.size()) / vec2(true_img_size << dataManager.getCurrentLOD());

    const bool RemoveGround = params.getBool("ReconstructionVolume#RemoveGround");
    const float GroundHeight = params.getFloat("ReconstructionVolume#GroundHeight");

	renderVolumeInternal(selectedCameraIndex, selectedCameraIndex,
                         dataManager.getCurrentLOD(), canvas_transform,
                         RemoveDistortion, RemoveGround, GroundHeight, ShowColorCorrection,true,
                         true_img_size,
                         true,
                         uv_scale
                         );

}


void DifferentialRendering::renderVolumeInternal(int camIndex, int mlpCamIndex, int ImageLOD,
                                                 const glm::mat4& canvas_transform,
                                                 bool RemoveDistortion,
                                                 bool RemoveGround,
                                                 float GroundHeight,
                                                 bool ShowColorCorrection,
                                                 bool useBackgroundImg,
                                                 ivec2 imgSize, bool drawOnScreen, vec2 uv_scale) {
	const int width = imgSize.x;
	const int height = imgSize.y;

	if(imgSize.x == 0 || imgSize.y == 0){
		return;
	}
	const auto& realloc =
            [](TexturePtr& tex, GLenum internalFormat, GLenum format, int width, int height, int s=1){
		if(!tex || tex->getWidth() != divUp(width, s) || tex->getHeight() != divUp(height, s)){
			tex = std::make_unique<RenderingBase::Texture2D>("", nullptr, divUp(width, s),
					divUp(height, s), internalFormat, format, GL_UNSIGNED_BYTE, false, true);
			tex->makeBindless();
			tex->makeImageHandleResident(true, GL_READ_WRITE);
			tex->makeTextureHandleResident(true);
		}
	};

    realloc(img_render, GL_RGBA16F, GL_RGBA, width, height);
    if(dataManager.useEnvmap()){
        realloc(img_render_envmap, GL_RGBA16F, GL_RGBA, width, height);
    }

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, dda_buffer.getID());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, volume_render_steps_counter_buffer.getID());

    const ivec4 zero = ivec4(0);
    volume_render_steps_counter_buffer.clearData(GL_R32I, GL_RED_INTEGER, GL_INT, &zero);

    if(DebugVolumeRenderingMode == 0){
		auto& q = timers.at(RENDER_GRID).push_back();
		q.begin();
		dataManager.prepareDebugBlock();
		traceGridShader.start();
		traceGridShader.loadiVec2("mousePos", mousePos);
		traceGridShader.loadInt("camIndex", camIndex);
		traceGridShader.loadInt("ImageLOD", ImageLOD);
		traceGridShader.loadInt("RemoveDistortion", RemoveDistortion);
		traceGridShader.loadUInt64("handle", img_render->getImageHandle());
		traceGridShader.loadInt("maxLevel", DisplayedGridLevel);
		glDispatchCompute(divUp(width, 8), divUp(height, 8), 1);
		glMemoryBarrier(GL_ALL_BARRIER_BITS);
		traceGridShader.stop();
		dataManager.checkErrors();
		q.end();
	}else{

        prepareCudaData.prepareBatchData(dataManager.hyperparameters);
        prepareCudaData.prepareCamDataForRender(
                camIndex,
                ImageLOD,
                mlpCamIndex,
                useBackgroundImg,
                params.getVec4("DifferentialRendering#BackgroundColor"),
                ShowColorCorrection,
                DebugVolumeRenderingMode-1,
                DebugOtherVolumeRenderingMode,
                Visualization_SH_Order,
                img_render,
                img_render_envmap,
                RemoveDistortion,
                RemoveGround,
                GroundHeight,
                mousePos,
                dda_buffer,
                volume_render_steps_counter_buffer);

        prepareCudaData.mapResources();
        if(!freeze_shading){
            mlp_cuda.call_forward_pass(SM_COUNT, false, false, params.getBool("FrustumCulling"), Visualization_Mode, selected_feature_band, fresnel_term, disable_surface_features);
        }
        volumeRendering_cuda.call_forward(SM_COUNT, divUp(width, 8), divUp(height, 8), false);
        if(dataManager.useEnvmap()){
            envmap_cuda.forward(divUp(width, 8), divUp(height, 8));
        }

        mlp_cuda.call_color_mapping(SM_COUNT, false);
        prepareCudaData.unmapResources();
	}
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, 0);


    if(drawOnScreen){
        dataManager.prepareDebugBlock();
        simpleShader.start();
        simpleShader.loadMat4("transform", canvas_transform);
        simpleShader.loaduVec2("handle", glm::unpackUint2x32(img_render->getImageHandle()));
        simpleShader.loadVec2("uv_scale", uv_scale);

        quad.bind();
        quad.bindAttribute(0);

        quad.bind();
        quad.bindAttribute(0);
//        glEnable(GL_BLEND);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glEnable(GL_CULL_FACE);
        glEnable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        quad.unbindAttribute(0);
        quad.unbind();

        quad.unbindAttribute(0);
        quad.unbind();
        simpleShader.stop();
        dataManager.checkErrors();
    }

}



void DifferentialRendering::extractMeshVertexColors(const int MLPBiasCamera){

    prepareCudaData.prepareBatchData(dataManager.hyperparameters);
    prepareCudaData.prepareCamDataForRender(
            0,
            0,
            MLPBiasCamera,
            false,
            vec4(0),
            false,
            DebugVolumeRenderingMode-1,
            DebugOtherVolumeRenderingMode,
            Visualization_SH_Order,
            img_render,
            img_render_envmap,
            false,
            false,
            0,
            mousePos,
            dda_buffer,
            volume_render_steps_counter_buffer);

    glm::mat4 transform = SceneReferenceFrame::getSceneTransform();
    transform = glm::inverse(transform);

    auto& sparseGridData = dataManager.sparseGridData;
    void* ptr = sparseGridData.vertices.getCudaPtr();
    const int num_vertices = std::min(sparseGridData.TotalVertices, (int)sparseGridData.vertices.getSize());

    prepareCudaData.mapResources();
    mlp_cuda.call_extract_vertex_colors(SM_COUNT, ptr, num_vertices, (float*)&transform);
    prepareCudaData.unmapResources();

}

void DifferentialRendering::extractMeshTexture(RenderingBase::VAO& vao, const std::string& dst,
                                               const int res, const int multisample,
                                               const int MLPBiasCamera){

    prepareCudaData.prepareBatchData(dataManager.hyperparameters);
    prepareCudaData.prepareCamDataForRender(
            0,
            0,
            MLPBiasCamera,
            false,
            vec4(0),
            false,
            DebugVolumeRenderingMode-1,
            DebugOtherVolumeRenderingMode,
            Visualization_SH_Order,
            img_render,
            img_render_envmap,
            false,
            false,
            0,
            mousePos,
            dda_buffer,
            volume_render_steps_counter_buffer);

    glm::mat4 transform = SceneReferenceFrame::getSceneTransform();
    transform = glm::inverse(transform);

    // 1) Call MLP to generate per-voxel colors
    prepareCudaData.mapResources();
    mlp_cuda.call_forward_pass(SM_COUNT, false, true, false);
    prepareCudaData.unmapResources();

    // 2) Rasterize uvs to the FBO

    glViewport(0, 0, res, res);

    RenderingBase::FBO fbo("TEX BAKING FBO", multisample);
    fbo.addTextureAttachment("COLOR", RenderingBase::AttachmentFormat_RGBA16F);
    if(!fbo.finish()){
        std::cout <<"Error, framebuffer is incomplete." <<std::endl;
    }

    fbo.resize(res, res);
    fbo.setViewport();

    fbo.bind();
    fbo.bindColorAttachments({"COLOR"});
    fbo.clearColorAttachment("COLOR", glm::vec4(0, 0, 0, 0));

    rasterMeshUVShader.start();
    rasterMeshUVShader.loadMat4("transform", transform);
    vao.bind();
    vao.bindAttributes({0, 2});
    glDrawElements(GL_TRIANGLES, vao.getIndexCount(), GL_UNSIGNED_INT, 0);
    vao.unbindAttributes({0, 2});
    vao.unbind();
    rasterMeshUVShader.stop();

    fbo.unbind();

    RenderingBase::Texture2D tex = RenderingBase::Texture2D("", nullptr, res, res, GL_RGBA16F, GL_RGBA, GL_FLOAT, true, false);
    tex.makeBindless();
    tex.makeImageHandleResident(true, GL_READ_WRITE);
    if(multisample > 0){
        // resolve the FBO
        resolveFBOShader.start();
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, fbo.getAttachment("COLOR")->getID());
        resolveFBOShader.loadHandle("dstIMG", tex.getImageHandle());
        resolveFBOShader.loadInt("samples", multisample);
        glDispatchCompute(divUp(res, 16), divUp(res, 16), 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        resolveFBOShader.stop();
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, 0);
    }else{
        glCopyImageSubData(fbo.getAttachment("COLOR")->getID(), GL_TEXTURE_2D, 0, 0, 0, 0, tex.getID(), GL_TEXTURE_2D, 0, 0, 0, 0, res, res, 1);
    }


    RenderingBase::Texture2D tex2 = RenderingBase::Texture2D("", nullptr, res, res, GL_RGBA16F, GL_RGBA, GL_FLOAT, true, false);
    tex2.makeBindless();
    tex2.makeImageHandleResident(true, GL_READ_WRITE);

    diffuseTexBordersShader.start();
    for(int i=0; i<2; i++){
        diffuseTexBordersShader.loadHandle("srcIMG", (i%2 == 0 ? tex : tex2).getImageHandle());
        diffuseTexBordersShader.loadHandle("dstIMG", (i%2 == 0 ? tex2 : tex).getImageHandle());
        glDispatchCompute(divUp(res, 16), divUp(res, 16), 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
    }
    diffuseTexBordersShader.stop();

    char* buff = new char[res * res * 3];
    glGetTextureImage(tex.getID(), 0, GL_RGB, GL_UNSIGNED_BYTE, res*res*4, buff);
    stbi_flip_vertically_on_write(false);
    stbi_write_png(dst.c_str(), res, res, 3, buff, 0);

}


std::function<void()> DifferentialRendering::saveVolumeRender(const std::string& path){

    if(img_render){
        int width = img_render->getWidth();
        int height = img_render->getHeight();
        size_t buff_size = width * height * 4 * 1;
        unsigned char* buff = new unsigned char[buff_size];
        glGetTextureImage(img_render->getID(), 0, GL_RGBA, GL_UNSIGNED_BYTE, buff_size, buff);
        vec4 zero = vec4(0);
        img_render->clear(&zero.x, GL_FLOAT);

        return [buff_size, buff, width, height, path](){
            for(int i=0; i<(int)buff_size/4; i++){
                u8vec4& v = ((u8vec4*)buff)[i];
                v.w = 255 - v.w; // Flip transmittance
            }
            stbi_flip_vertically_on_write(false);
            stbi_write_png(path.c_str(), width, height, 4, buff, 0);
            delete[] buff;
        };
    }

    return [](){};
}


void DifferentialRendering::renderAllViewpoints(AsyncLoader& async, const std::string& path, const int timestamp){

    std::filesystem::create_directories(path + "/renders");

    std::vector<glm::ivec4*> cameras_bitfield = {
            &params.getiVec4("testCameras0"),
            &params.getiVec4("testCameras1"),
            &params.getiVec4("testCameras2"),
            &params.getiVec4("testCameras3")
    };

    const mat4 canvas_transform = mat4(1.0f);
    dataManager.prepareSceneUniforms();
    for(int i=0; i<dataManager.getNbCameras(); i++){
        const bool needed = isCameraActive(*cameras_bitfield[i / 128], i % 128);
        if(!needed)continue;
        const auto& cam = dataManager.getCurrentImageLOD().cameras.at(i);
        glm::ivec2 size = cam.size();
        const int camID = cam.ID;
        // use the timestamp to format the image file name
        std::string dstFile = path + "/renders/" + string_format(cam.fileformat, timestamp);
        // ensure we write the render as png (lossless)
        dstFile = dstFile.substr(0, dstFile.find_last_of('.')) + ".png";
        const std::string msg = "rendering image " + std::to_string(i) + " \r";
        std::cout <<msg;
        std::cout.flush();
        renderVolumeInternal(i, i, dataManager.getCurrentLOD(),
                             canvas_transform, false, false, 0.0f, true, true, size, false);
        auto f = saveVolumeRender(dstFile);
        async.exec(std::move(f));
    }

}

void DifferentialRendering::exportColorCorrection(const std::string& file){
    const int buffID = dataManager.sparseGridData.mlp.color_correct_buffer.getID();
    ColorCorrectionData* correction = (ColorCorrectionData *)(glMapNamedBuffer(buffID, GL_READ_ONLY));

    std::cout <<"Writing color correction curves to " <<file <<std::endl;
    std::ofstream myfile;
    myfile.open (file);
    for(int i=0; i<dataManager.getNbCameras(); i++){
        for(int j=0; j<CURVE_POINTS; j++){
            auto v = correction[i].convolved_curve[j];
            myfile <<v.x <<" " <<v.y <<" " <<v.z <<std::endl;
        }
    }
    myfile.close();

    glUnmapNamedBuffer(buffID);

}

