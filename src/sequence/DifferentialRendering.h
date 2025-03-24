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

#ifndef SRC_SEQUENCE_DIFFERENTIALRENDERING_H_
#define SRC_SEQUENCE_DIFFERENTIALRENDERING_H_

#include "../rendering_base/openglObjects.h"
#include "../rendering_base/Parameters.h"
#include "Backgrounds.h"
#include "CPUCommonTypes.h"
#include "../rendering_base/BindlessTexture2DArray.h"
#include "Epoch.h"

#include "DataManager.h"
#include <chrono>
#include "ReconstructionVolume.h"
#include "VisualHullDepthmap.h"
#include "cuda/PrepareCudaData.h"
#include "cuda/MLP_Cuda.cuh"
#include "cuda/VolumeRenderingCuda.cuh"
#include "cuda/EnvmapCuda.cuh"

class DifferentialRendering {
public:
	enum OPS{
        CLEAR_GRADS,
        PREPARE_NORMALS,
        NORMALS_REGS,
		UPDATE_VOXELS,
		UPDATE_SPARSE_GRID,
        CONVOLVE_TSDF,
        FEATURES_SPATIAL_SMOOTHING,

		RENDER_GRID,
		NUM_OPS
	};

	DifferentialRendering(DataManager& dataManager, ReconstructionVolume &reconstructionVolume, DownScale* downscale);
	virtual ~DifferentialRendering();

	float getTimerMs(OPS op, bool total);
	float getLastTimersMs(OPS op, const int N, bool total);

	bool displayStatusMsg(SparseGrid& grid, ReconstructionVolume& reconstructionVolume);
	void manageActiveCameras(ReconstructionVolume &reconstructionVolume);
	void updateGUI(RenderingBase::Camera &camera, SparseGrid& grid, ReconstructionVolume& reconstructionVolume, SharedContext& sharedContext);

	bool step(RenderingBase::Camera* camera, SparseGrid& grid, ReconstructionVolume &reconstructionVolume, bool autoCoarseToFine,
			const std::function<void()>& exportData, bool marchingCubes);

	glm::ivec4 getActiveCameras(int i) const{
        switch(i){
            case 0: return params.getiVec4("activeCameras0");
            case 1: return params.getiVec4("activeCameras1");
            case 2: return params.getiVec4("activeCameras2");
            case 3: return params.getiVec4("activeCameras3");
            default:
                assert(false);
                return ivec4(0);
        }
	}

	void setFinished(bool finished) {
		this->finished = finished;
	}

	bool hasFinished() const{
		return finished;
	}

    void startTimer() {
        startTime = std::chrono::system_clock::now();
    }
    void stopTimer() {
        endTime = std::chrono::system_clock::now();
        elapsedTime += std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
    }

	float getElapsedTime() const{
		return elapsedTime.count() / 1000.0f;
	}

	/**
	 * PSNR of the last batch
	 */
	float getPSNR() const{
		float PSNR = 0;
		if(pixel_errors.size() > 0){
			double photometric_RMSE = *pixel_errors.rbegin();
			PSNR = 20.0f * (float)log10(1.0f / photometric_RMSE);
		}
		return PSNR;
	}

	/**
	 * PSNRs of the active cameras
	 */
	float getAveragePSNR() const{
		if(per_cam_psnr.empty()){
			return 0.0f;
		}
		float total_error = 0.0f;
		float total_rays = 0;
		for(int i=0; i<dataManager.getNbCameras(); i++){
		    const glm::ivec4 activeCameras = getActiveCameras(i / 128);
			if(isCameraActive(activeCameras, i % 128)){
				const float rays = (float)per_cam_rays.at(i);
				float rmse = per_cam_rmse.at(i);
				total_error += rmse * rmse * rays * 3.0f;
				total_rays += rays;
			}
		}

		float rmse = sqrt(total_error / (total_rays * 3.0f));
		float PSNR = 20.0f * log10(1.0f / rmse);
		return PSNR;
	}

	/**
	 * RMSE of the last batch
	 */
	float getRMSE() const{
		double photometric_RMSE = 0;
		if(pixel_errors.size() > 0){
			photometric_RMSE = *pixel_errors.rbegin();
		}
		return (float)photometric_RMSE;
	}

	void resetElapsedTime(){
		elapsedTime = std::chrono::milliseconds(0);
	}

    PrepareCudaData& getPrepareCudaData() {
        return prepareCudaData;
    }

	bool reset();
	bool initBuffers();

    void clearGrads();
    void convolve_grid(bool forward);
	void rayForwardBackward();
    void computeNormalRegs();
    void featuresSmoothing();
    void zeroUnusedFeaturesAndVoxels();
    void updateVoxels();
    void prepareNormals();

	void updateSparseGrid(bool initialization, bool& DynamicVoxelAllocation);
    void initEnvmapLerpMasks();

	void readOptimizationMetrics();
    void nextImageLevelOfDetail();
    void nextGridLevelOfDetail(SparseGrid& grid);
    void trimGrid(SparseGrid& grid);
    void compactGrid(SparseGrid& grid);
    void nextEnvmapLevelOfDetail();

    void allocateBackgroundShadowMaps(bool init);
    void deleteBackgroundShadowMaps(ImageLOD& imageLOD);

	void printStats();

    void renderDDAGUI();
	void renderDDA(RenderingBase::Camera& camera);
    void renderVolumeGUI();
    void renderVolume(const RenderingBase::Camera& camera, int mlpCamIndex);
    std::function<void()> saveVolumeRender(const std::string& path);
    void renderVolume(int selectedCameraIndex, const glm::mat4& canvas_transform, bool RemoveDistortion, const glm::vec2 mousePosNDC);

	void renderVolumeInternal(int camIndex, int mlpCamIndex, int ImageLOD,
                              const glm::mat4& canvas_transform,
                              bool RemoveDistortion,
                              bool RemoveGround,
                              float GroundHeight,
                              bool ShowColorCorrection, bool useBackgroundImg, ivec2 image_size,
                              bool drawOnScreen=true,
                              vec2 uv_scale=vec2(1.0f));

    void extractMeshVertexColors(const int MLPBiasCamera=0);
    void extractMeshTexture(RenderingBase::VAO& vao, const std::string& dst, const int res, const int multisample, const int MLPBiasCamera);

    void renderAllViewpoints(AsyncLoader& async, const std::string& path, const int timestamp);
    void exportColorCorrection(const std::string &file);

	bool DebugVolumeRendering = false;
	int DisplayedGridLevel = 0;
    int DebugVolumeRenderingMode = 1;
    int DebugOtherVolumeRenderingMode = 0;
    int Visualization_SH_Order = 4;
    int Visualization_Mode = 0;
    int selected_feature_band=0;
    bool fresnel_term=true;
    bool disable_surface_features=false;
private:
	float TraceRenderingRes = 1.0f;
	float TraceRenderingWidth = 1.0f;
    vec2 TraceRenderingOffset = vec2(0.0f);

	int SM_COUNT = 0; // # of streaming multiprocessors

    //data under mouse cursor
    glm::ivec2 mousePos = glm::ivec2(0);
    bool render_dda_samples = false;
    BindlessBuffer<vec4> dda_buffer;
    BindlessBuffer<ivec4> volume_render_steps_counter_buffer;

    bool freeze_shading = false;
    TexturePtr img_render;
    TexturePtr img_render_envmap;

    RenderingBase::Shader simpleShader = RenderingBase::ShaderLoader::load("simple/simple_bindless.vs", "simple/simple_bindless.fs");
    RenderingBase::Shader traceGridShader = RenderingBase::ShaderLoader::load("sparseGrid/traceGrid.cp");

    RenderingBase::Parameters params = RenderingBase::Parameters("DifferentialRendering");

    DataManager& dataManager;
    DownScale* downscale;
    PrepareCudaData prepareCudaData = PrepareCudaData(dataManager);

    MLP_Cuda mlp_cuda = MLP_Cuda(prepareCudaData.cudaUniforms);
    VolumeRenderingCuda volumeRendering_cuda = VolumeRenderingCuda(prepareCudaData.cudaUniforms);
    EnvmapCuda envmap_cuda = EnvmapCuda(prepareCudaData.cudaUniforms);

    RenderingBase::Shader normalRegsShader = RenderingBase::ShaderLoader::load("differentialRendering/derivatives/normalRegs.cp");
    RenderingBase::Shader prepareNormalsShader = RenderingBase::ShaderLoader::load("differentialRendering/prepareNormals.cp");

    RenderingBase::Shader update_tsdf_Shader = RenderingBase::ShaderLoader::load("differentialRendering/update/update_tsdf.cp");
    RenderingBase::Shader update_features_Shader = RenderingBase::ShaderLoader::load("differentialRendering/update/update_features.cp");
    RenderingBase::Shader update_angular_features_Shader = RenderingBase::ShaderLoader::load("differentialRendering/update/update_angular_features.cp");
    RenderingBase::Shader copy_angular_features_Shader = RenderingBase::ShaderLoader::load("differentialRendering/update/copy_angular_features.cp");

    // Convolutions
    RenderingBase::Shader convolve_tsdf_Shader = RenderingBase::ShaderLoader::load("differentialRendering/convolve_tsdf.cp");
    RenderingBase::Shader laplacian_features_Shader = RenderingBase::ShaderLoader::load("differentialRendering/derivatives/features_laplacian.cp");
    RenderingBase::Shader smooth_angular_features_Shader = RenderingBase::ShaderLoader::load("differentialRendering/derivatives/smooth_angular_features.cp");

    // Grid updates
    RenderingBase::Shader computeInterpolationMasksShader = RenderingBase::ShaderLoader::load("differentialRendering/ComputeInterpolationMasks.cp");
	RenderingBase::Shader updateSparseGridShader = RenderingBase::ShaderLoader::load("differentialRendering/updateSparseGrid.cp");
    RenderingBase::Shader deleteOrCreateVoxelsShader = RenderingBase::ShaderLoader::load("differentialRendering/delete_or_create_voxels.cp");
    RenderingBase::Shader computeTileNeighborsShader = RenderingBase::ShaderLoader::load("differentialRendering/ComputeTileNeighbors.cp");

    //Coarse to fine
	RenderingBase::Shader subdivideSparseGridShader = RenderingBase::ShaderLoader::load("differentialRendering/upscale/subdivideSparseGrid.cp");
    RenderingBase::Shader upscale_tsdf_Shader = RenderingBase::ShaderLoader::load("differentialRendering/upscale/upscale_tsdf.cp");
    RenderingBase::Shader upscale_features_Shader = RenderingBase::ShaderLoader::load("differentialRendering/upscale/upscale_features.cp");
    RenderingBase::Shader upscale_angular_features_Shader = RenderingBase::ShaderLoader::load("differentialRendering/upscale/upscale_angular_features.cp");
    RenderingBase::Shader upscale_InOutFlags_Shader = RenderingBase::ShaderLoader::load("differentialRendering/upscale/upscale_InOutFlags.cp");

    // Compact
    RenderingBase::Shader moveOccupancyShader = RenderingBase::ShaderLoader::load("differentialRendering/compact/moveOccupancy.cp");
    RenderingBase::Shader moveVoxelsShader = RenderingBase::ShaderLoader::load("differentialRendering/compact/moveVoxels.cp");
    RenderingBase::Shader moveFeaturesShader = RenderingBase::ShaderLoader::load("differentialRendering/compact/moveFeatures.cp");
    RenderingBase::Shader moveAngularFeaturesShader = RenderingBase::ShaderLoader::load("differentialRendering/compact/moveAngularFeatures.cp");
    RenderingBase::Shader zeroUnusedFeaturesShader = RenderingBase::ShaderLoader::load("differentialRendering/zeroUnusedFeatures.cp");
    RenderingBase::Shader zeroUnusedVoxelsShader = RenderingBase::ShaderLoader::load("differentialRendering/zeroUnusedVoxels.cp");

    RenderingBase::Shader ddaTestShader = RenderingBase::ShaderLoader::load("ddaTest/dda.vs", "ddaTest/dda.fs");

    RenderingBase::Shader rasterMeshUVShader = RenderingBase::ShaderLoader::load("textureExtractor/rasterize_mesh_uvs.vs", "textureExtractor/rasterize_mesh_uvs.fs");
    RenderingBase::Shader resolveFBOShader = RenderingBase::ShaderLoader::load("textureExtractor/resolveFBO.cp");
    RenderingBase::Shader diffuseTexBordersShader = RenderingBase::ShaderLoader::load("textureExtractor/diffuseTexBorders.cp");

	int AllocateOrDelete = 0;// alternate between 0 and 1

	bool initialized = false;
	bool finished = false;
	std::chrono::system_clock::time_point startTime;
	std::chrono::system_clock::time_point endTime;
	std::chrono::milliseconds elapsedTime = std::chrono::milliseconds(0);

	std::vector<RenderingBase::QueryBuffer> timers;

	std::vector<double> pixel_errors;
	std::vector<double> elapsed_times;
	std::vector<Stats> stats;

	double lossDiff = 0;

	void manageCameraSettings();

	std::vector<float> per_cam_rmse;
	std::vector<float> per_cam_psnr;
    std::vector<int> per_cam_rays;
	void error_plot();

	void resetTexelBuffers(ImageLOD & imageLOD);
	bool allocateTexelBuffers(ImageLOD & imageLOD);

    RenderingBase::VAO quad;

    double totalTimeCPUms = 0.0f;
    std::chrono::nanoseconds stepTimeCPU = {};

};

#endif /* SRC_SEQUENCE_DIFFERENTIALRENDERING_H_ */
