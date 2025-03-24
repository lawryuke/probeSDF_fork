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

#ifndef SEQUENCE_DATAMANAGER_H_
#define SEQUENCE_DATAMANAGER_H_

#include "../../resources/shaders/common/GPUCommonTypes.h"
#include "CPUCommonTypes.h"
#include "../rendering_base/openglObjects.h"
#include "../rendering_base/BindlessTexture2DArray.h"
#include "../rendering_base/Texture3D.h"
#include "../rendering_base/TextureCube.h"

#include "../rendering_base/Parameters.h"
#include "cuda/helper_cuda.h"

#include "Epoch.h"

struct scene_params{
    int beginID;
    int endID;
    int timestamp;
    vec3 minCorner;
    float voxelSize;
    vec3 extent;
    float tsdfCutoff;
    float step_size;
    int currentLOD;
    int currentIteration;
    float sigma;
    float limitMultiplier;
    float densities[MAX_LODS];

    //SceneReferenceFrame
    float SceneScale;
    vec3 RotationEuler;
    vec3 Translation;
    mat4 ScaleMatrix;
    float exposure;
};

struct VisualHullBuffers{
	BindlessBuffer<TileDescriptor2D> tileDescriptors2D;
	BindlessBuffer<float> tiles_depth2D;
	BindlessBuffer<BorderPoint> borderPixels;

	BindlessBuffer<BVHNode> bvhNodes;
	BindlessBuffer<segment> segments;

    BindlessBuffer<VisualHullDataHandles> handles;

	std::vector<std::unique_ptr<RenderingBase::Texture2D>> occupancy;//Each texel is a pointer to the depth tile
	std::vector<std::unique_ptr<RenderingBase::Texture2D>> compressed_occupancy; // bitfield
};

struct BlockDescriptorLevel_CPU{
    BindlessBuffer<uint64_t> compressedOccupancy;
    BindlessBuffer<uint64_t> inoutFlags;
	std::unique_ptr<Texture3D> occupancy;	// invalid for the last one
	BindlessBuffer<BlockDescriptor> blocks; // invalid for the first one
	BindlessBuffer<int> free_blocks_array;	// invalid for the first one
	int* free_blocks_count=nullptr;            		// invalid for the first one
	int capacity=0;
	int compressedOccupancyTextureSide=0;     // side length of the compressed occupancy texture
    BlockDescriptorLevel toGL(int* free_blocks_count_ptr) const;
};

struct FeaturesCPU{
    BindlessBuffer<vec4> features[MAX_SURFACE_FEATURE_BANDS];      // 16x16 tiles of 2D features
    BindlessBuffer<f16vec4> features16f[MAX_SURFACE_FEATURE_BANDS];
    BindlessBuffer<vec4> features_adam_g1[MAX_SURFACE_FEATURE_BANDS];
    BindlessBuffer<vec4> features_adam_g2[MAX_SURFACE_FEATURE_BANDS];
    BindlessBuffer<f16vec4> features_grads[MAX_SURFACE_FEATURE_BANDS];

    FeaturesGPU toGL() const;
    void saveToDisk(std::basic_ostream<char> &ofstream, int feature_bands);
    void loadFromDisk(std::basic_istream<char> &ifstream, int feature_bands, bool makeResident, GLuint gpuBuffID);
    void makeResident(int feature_bands);
    void keepUpscaleData();
};

struct AngularFeaturesCPU{
    BindlessBuffer<vec4> features[MAX_ANGULAR_FEATURE_BANDS];
    BindlessBuffer<f16vec4> features16f[MAX_ANGULAR_FEATURE_BANDS];
    std::unique_ptr<Texture3D> packed_features16f[MAX_ANGULAR_FEATURE_BANDS];
    BindlessBuffer<vec4> features_adam_g1[MAX_ANGULAR_FEATURE_BANDS];
    BindlessBuffer<vec4> features_adam_g2[MAX_ANGULAR_FEATURE_BANDS];
    BindlessBuffer<f16vec4> features_grads[MAX_ANGULAR_FEATURE_BANDS];
    int a;

    AngularFeaturesGPU toGL() const;
    void saveToDisk(std::basic_ostream<char> &ofstream, int feature_bands);
    void loadFromDisk(std::basic_istream<char> &ifstream, int feature_bands, bool makeResident, GLuint gpuBuffID);
    void makeResident(int feature_bands);
    void keepUpscaleData();
};

class DataManager;

struct UpscaleData{
    std::unique_ptr<Texture3D> tsdf;
    std::unique_ptr<Texture3D> convolved_tsdf;
    std::unique_ptr<BlockDescriptorLevel_CPU> blockDescriptorLevel[3];
    std::unique_ptr<FeaturesCPU> features;
    std::unique_ptr<AngularFeaturesCPU> angular_features;
    BindlessBuffer<int> free_blocks_count_buffer;
    BindlessBuffer<uint64_t> compressedOccupancyInterpolation;

    ivec3 voxels_per_side;
    float voxel_size;
    vec3 minCorner;

    PreviousLODGPU toGL() const;
};

struct SparseGridCPU{
	bool initialized = false;

    std::vector<int> free_blocks_count_vector;
    BindlessBuffer<int> free_blocks_count_buffer;

    std::unique_ptr<BlockDescriptorLevel_CPU> blockDescriptorLevel[3];
    BindlessBuffer<uint64_t> compressedOccupancyInterpolation;  // Bitfield encoding whether a given voxels has enough neighbors to be interpolated
    BindlessBuffer<uint8_t> visibilityCounters;                 // Count the number of times a voxel has been seen in the current batch of cameras

    std::unique_ptr<Texture3D> fineOccupancyNeighbors1;         // direct neighbors of a voxel tile
    std::unique_ptr<Texture3D> fineOccupancyNeighbors2;

    std::unique_ptr<Texture3D> tsdf;                            // Truncated signed-distance function
    std::unique_ptr<Texture3D> convolved_tsdf;                  // Smoothed tsdf used for marching cubes and regularizations
    std::unique_ptr<Texture3D> convolved_tsdf2;                 // tsdf convolved twice

    ivec3 voxels_per_side;                                      // Number of voxels along each axis
    float voxel_size;                                           // Side length of a voxel

    std::unique_ptr<Texture3D> adam_g1;                         // ADAM first moment
    std::unique_ptr<Texture3D> adam_g2;                         // ADAM second moment

    std::unique_ptr<Texture3D> tsdf_grads;                      // Gradients with respect to convolved_tsdf
    std::unique_ptr<Texture3D> convolved_tsdf_grads;            // Convolution of tsdf_grads

    std::unique_ptr<Texture3D> voxels_colors;                   // Tuple (tsdf, predicted_colors)
    std::unique_ptr<Texture3D> convolved_voxels_colors;         // Convolution of voxels_colors
    BindlessBuffer<f16vec4> voxels_colors_grads_linear;         // Gradients with respect to voxels_colors

    std::unique_ptr<Texture3D> normals;                         // Normals of the convolved tsdf obtained with finite differences, roughness in the w component
    std::unique_ptr<Texture3D> normals_grads;                   // Gradients with respect to the normal

    int TotalVertices = 0;
    BindlessBuffer<Vertex> vertices;                  		    // Marching cubes output

    std::unique_ptr<FeaturesCPU> features = std::make_unique<FeaturesCPU>(); // Tensor factorization of the volume
    std::unique_ptr<AngularFeaturesCPU> angular_features = std::make_unique<AngularFeaturesCPU>(); // Tensor factorization of a neural reflection probe

	MLPCPU mlp;

	// counter to allocate and deallocate
	BindlessBuffer<int> voxels_to_change_counter;
    BindlessBuffer<ivec4> voxels_to_change;

    BindlessBuffer<uint32_t> frustumTileVisibility;             // 1 bit / tile encoding frustum visibility

	vec3 minCorner;
	vec3 volumeExtents;

	SparseGridCPU(){

	}

    UpscaleData* move2upscale();

    SparseGridGPU toGL(const int angular_features_sh_order);

	void readSparseGridInfo(){
		int* ptr = (int*)glMapNamedBuffer(free_blocks_count_buffer.getID(), GL_READ_ONLY);
		for(int i=0; i<3; i++){
			free_blocks_count_vector[i] = ptr[i];
		}
		glUnmapNamedBuffer(free_blocks_count_buffer.getID());
    }

	void writeSparseGridInfo(){
		free_blocks_count_buffer.storeData(
				free_blocks_count_vector.data(),
				free_blocks_count_vector.size(),
				GL_MAP_READ_BIT);
	}

	int getAllocatedVoxelBlocks(){
		return blockDescriptorLevel[2]->capacity;
	}
	int getAllocatedVoxels(){
		return getAllocatedVoxelBlocks() * 64;
	}
	int getActiveVoxelBlocks(){
		return (blockDescriptorLevel[2]->capacity - free_blocks_count_vector[2]);
	}
	int getActiveVoxels(){
		return activeVoxels;
	}
	int getAllocatedOccupancyBlocks(){
		return blockDescriptorLevel[1]->capacity;
	}
	int getActiveOccupancyBlocks(){
		return blockDescriptorLevel[1]->capacity - free_blocks_count_vector[1];
	}
    int getCompressedOccupancyTextureSide(int lvl){
        return blockDescriptorLevel[lvl]->compressedOccupancyTextureSide;
    }

    void setActiveVoxels(int activeVoxels){
        this->activeVoxels = activeVoxels;
    }

private:
    int activeVoxels = 0;

};

struct EncodingData{
	int imagePyramidLevels;
	int segmentationPyramidLevel;
	int PROJECTION_MODEL;
    int MLP_SURFACE_FEATURES;
    int MLP_ANGULAR_FEATURES;
    int ANGULAR_FEATURES_SH_ORDER;
};

class DataManager {
public:
	DataManager();
	virtual ~DataManager();

    void prepareHyperParameters();
    void prepareCameraDataUniforms(const std::vector<CameraData>& cams);
    void prepareUniformImageHandles();
	void prepareSceneUniforms(const std::vector<CameraData>& customCams = {});

	void prepareDebugBlock();
	bool checkErrors();

	int& getSelectedLOD();

	glm::vec3& getReconstructionVolumeMinCorner();
	glm::vec3 getReconstructionVolumeMaxCorner();
	glm::vec3& getReconstructionVolumeExtent();
	float& getReconstructionVoxelSize();

    float getLearningRate();
    float getBeta1();
    float getBeta2();
    float getMLPLearningRate();
    float getMLPbeta1();
    float getMLPbeta2();

    float getPhotometricLossWeight();
    float getPhotometricLossEpsilon();
    float getEikonalReg();
    float getTSDFSmoothingReg();
    float getColorSmoothingReg();
    float getSmoothNormalReg();
    float getBinarizationReg2D();
    float getBinarizationReg3D();
    float getMaskRegularization();
    float getMaskCarvingRegularization();
    float getNonStickRegularization();
    float getFeaturesLaplacianReg();
    float getColorCorrectSmoothnessReg();

	float getGaussianKernelSigma();
    void prepare_gaussian_weights(float* array);

    float getTransmittanceStep();
	float getMinStepSize();
    float getMaxStepSize();
	float getTSDFInverseSlope();
    float getLerpedDensity();

    float getAllocationLimitMultiplier();
    float getOutsideMaskLossWeight();

    float getAngularFeaturesSpatialSmoothness();
    float getAngularFeaturesAngularSmoothness();

    float getEnvmapSmoothness();
    float getEnvmapEikonal();

    int getTotalIterations();
    void resetIterations();
    void incrementIterationsAtCurrentLOD();
    int getIterationsAtCurrentLOD();
    int getMaxIterationsPerLOD();
    int getCamerasPerBatch();

	EncodingData encodingData;
	const int& imagePyramidLevels;
	const int& segmentationPyramidLevel;

	std::vector<ImageLOD> imageLODs = std::vector<ImageLOD>(imagePyramidLevels);
	VisualHullBuffers visualHullBuffers;
	Epoch epoch;

    std::unique_ptr<BindlessBuffer<vec4>> SpotsBuffer;
    BindlessBuffer<vec4> camera_metrics;

	SparseGridCPU sparseGridData;
    std::unique_ptr<EnvmapCPU> envmapData;

	int getNbCameras() const;
	int getCurrentLOD() const;
	void resetCurrentLOD();
	void nextLOD();

    int getMLP_Surface_Features() const;
    int getMLP_Surface_Feature_Bands() const;
    int getMLP_Angular_Features() const;
    int getMLP_Angular_Feature_Bands() const;

    int getAngularFeaturesSHOrder() const;

	ImageLOD& getCurrentImageLOD(){
		return imageLODs[getCurrentLOD()];
	}

	const ImageLOD& getCurrentImageLOD() const {
		return imageLODs[getCurrentLOD()];
	}

    int getPerCameraRays(int camIndex) const{
        if(useVisualHull()){
            return getCameraTilesCount(camIndex) * DEPTHMAP_TILE_SIZE;
        }else{
            auto& cam = getCurrentImageLOD().cameras[camIndex];
            return cam.width * cam.height;
        }
    }

	int getCameraTilesCount(int camIndex) const{
		return getCurrentImageLOD().depthTilesPerCameras.at(camIndex);
	}
	int getCameraTilesOffset(int camIndex) const{
		return getCurrentImageLOD().cumulatedDepthTilesPerCameras.at(camIndex);
	}

	void allocateVoxelTexture(bool useCudaGLinterop, ivec3 dims, int channels, int encodingSize,
                              std::unique_ptr<Texture3D>& tex, bool clear) const;
    void allocateVoxelsTextures(ivec3 dims);

	int currentLOD = imagePyramidLevels-1;
	int currentIteration = 0;

    const SceneUniforms& getSceneUniforms() const{
        return sceneUniforms;
    }
    const SparseGridGPU& getSparseGridUniforms() const{
        return sparseGridUniforms;
    }

    const std::vector<CameraData>& getPreparedCamData() const{
        return camData;
    }

    bool useVisualHull() const{
        return !params.getBool("Window#SkipVisualHull");
    }

    bool useBackgrounds() const{
        return params.getBool("Window#UseBackgrounds");
    }

    bool useEnvmap() const{
        return params.getBool("Envmap#OptimizeEnvmap");
    }

    bool trainBackgroundShadowMaps() const{
        return params.getBool("Window#TrainBackgroundShadowMaps");
    }

    bool& getOptimizePerCamLatentCode();
    bool& getOptimizeColorCorrection();
    bool& getOptimizePerChannelColorCorrection();
    bool& getOptimizeWithinLightSpots();
    bool& getIgnoreFresnelTerm();

    HyperParameterScheduling schedule = {};
    Hyperparameters hyperparameters = {};

    glm::vec4 getBaseBackgroundColor(); // constant color of the background in the images if no background image was provided

private:
	RenderingBase::Parameters params = RenderingBase::Parameters("DataManager");

    std::vector<CameraData> camData;
    BindlessBuffer<CameraData> camDataUniforms;

    std::vector<VisualHullDataHandles> visualHullHandlesVec;
    std::vector<ImageData> imageDataVec[MAX_LODS];
    BindlessBuffer<ImageData> imageDataUniforms[MAX_LODS];


    std::vector<int> iterations;

	SceneUniforms sceneUniforms;
	RenderingBase::VBO sceneUniformsUBO = RenderingBase::VBO(GL_UNIFORM_BUFFER);

	SparseGridGPU sparseGridUniforms;
	RenderingBase::VBO sparseGridUBO = RenderingBase::VBO(GL_UNIFORM_BUFFER);

    EnvmapGPU envmapUniforms;
    RenderingBase::VBO envmapUBO = RenderingBase::VBO(GL_UNIFORM_BUFFER);

	struct debugBlockLayout{
		uint32_t debugStructsCount;
		uint32_t debugStructsPadding0;
		uint32_t debugStructsPadding1;
		uint32_t debugStructsPadding2;
		ivec4 debugStructsPadding3;
		debugStruct debugStructsArray[128];
	};

	RenderingBase::VBO debugBlockVBO = RenderingBase::VBO(GL_UNIFORM_BUFFER);

};


#endif /* SEQUENCE_DATAMANAGER_H_ */
