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

#include "DataManager.h"

#include "SceneReferenceFrame.h"
#include "../glm/gtx/string_cast.hpp"
#include <random>
#include <numeric>

static EncodingData fillEncodingData(const RenderingBase::Parameters& params){
    EncodingData encodingData = {};
    encodingData.imagePyramidLevels = params.getInt("Window#imagePyramidLevels");
    encodingData.segmentationPyramidLevel = params.getInt("Window#segmentationPyramidLevel");
    encodingData.MLP_SURFACE_FEATURES = params.getInt("Window#MLP_SURFACE_FEATURES");
    encodingData.MLP_ANGULAR_FEATURES = params.getInt("Window#MLP_ANGULAR_FEATURES");
    encodingData.ANGULAR_FEATURES_SH_ORDER = params.getInt("Window#ANGULAR_FEATURES_SH_ORDER");
    return encodingData;
}

DataManager::DataManager() : encodingData(fillEncodingData(params)),
	imagePyramidLevels(encodingData.imagePyramidLevels),
	segmentationPyramidLevel(encodingData.segmentationPyramidLevel)
{

}

DataManager::~DataManager() {
}

void DataManager::prepareHyperParameters() {
    const int iteration = getIterationsAtCurrentLOD();

    hyperparameters.iteration = iteration;
    hyperparameters.LearningRate = getLearningRate();
    hyperparameters.MLPLearningRate = getMLPLearningRate();
    hyperparameters.PhotometricLossWeight = getPhotometricLossWeight();

    hyperparameters.beta = vec2(getBeta1(), getBeta2());
    hyperparameters.BiasCorrections = 1.0f / (1.0f - pow(hyperparameters.beta, vec2(iteration+1)));

    hyperparameters.MLPbeta = vec2(getMLPbeta1(), getMLPbeta2());
    hyperparameters.MLPBiasCorrections = 1.0f / (1.0f - pow(hyperparameters.MLPbeta, vec2(iteration+1)));

    hyperparameters.PhotometricLossEpsilon = getPhotometricLossEpsilon();
    hyperparameters.EikonalReg = getEikonalReg();
    hyperparameters.SmoothNormalReg = getSmoothNormalReg();
    hyperparameters.MaskRegularization = getMaskRegularization();

    hyperparameters.BinarizationReg2D = getBinarizationReg2D();
    hyperparameters.BinarizationReg3D = getBinarizationReg3D();
    hyperparameters.NonStickRegularization = getNonStickRegularization();
    hyperparameters.GaussianKernelSigma = getGaussianKernelSigma();

    hyperparameters.InvCamsInBatch = 0; // set at the end
    hyperparameters.TSDFSmoothingReg = getTSDFSmoothingReg();
    hyperparameters.ColorSmoothingReg = getColorSmoothingReg();
    hyperparameters.OutsideMaskLossWeight = getOutsideMaskLossWeight();

    hyperparameters.FeaturesLaplacianReg = getFeaturesLaplacianReg();
    hyperparameters.MLP_SURFACE_FEATURES = encodingData.MLP_SURFACE_FEATURES;
    hyperparameters.MLP_ANGULAR_FEATURES = encodingData.MLP_ANGULAR_FEATURES;
    hyperparameters.overall_iteration = std::reduce(iterations.begin(), iterations.end());

    hyperparameters.ColorCorrectSmoothnessReg = getColorCorrectSmoothnessReg();
    hyperparameters.MaskCarvingReg = getMaskCarvingRegularization();
    hyperparameters.Density = getLerpedDensity();
    hyperparameters.TSDFInverseSlope = getTSDFInverseSlope();

    hyperparameters.MinStepSize = getMinStepSize();
    hyperparameters.MaxStepSize = getMaxStepSize();
    hyperparameters.TransmittanceStep = getTransmittanceStep();
    hyperparameters.AngularFeaturesSpatialSmoothness = getAngularFeaturesSpatialSmoothness();

    hyperparameters.AngularFeaturesAngularSmoothness = getAngularFeaturesAngularSmoothness();
    hyperparameters.EnvmapSmoothness = getEnvmapSmoothness();
    hyperparameters.EnvmapEikonal = getEnvmapEikonal();

    prepare_gaussian_weights(&hyperparameters.gaussian_weights.x);

    if(!epoch.batches.empty()){
        const CamBatch& batch = epoch.getCurrentBatch();
        hyperparameters.InvCamsInBatch = 1.0f / batch.nbCams;

        memset(&hyperparameters.activeCameras, 0, sizeof(hyperparameters.activeCameras));
        for(int i : batch.cameras){
            setCameraActive(hyperparameters.activeCameras[i / 128], i % 128, true);
        }
    }

}

void DataManager::prepareCameraDataUniforms(const std::vector<CameraData>& cams){
    camData.clear();
    camData.reserve(cams.size());

    if(cams.size() > 0){
        for(int k=0; k < (int)cams.size(); k++){
            camData.push_back(cams[k]);
            sceneUniforms.cameraData[k] = cams[k];
        }
    }else{
        for(int k=0; k<getNbCameras(); k++){
            for(int i=0; i<imagePyramidLevels; i++){
                imageLODs[i].cameras[k].applyTransform(
                        SceneReferenceFrame::getSceneRotation(),
                        SceneReferenceFrame::getSceneTranslation(),
                        SceneReferenceFrame::getSceneScale(), i);
            }
            camData.push_back(imageLODs[0].cameras[k].toCameraData());
            sceneUniforms.cameraData[k] = imageLODs[0].cameras[k].toCameraData();
        }
    }

//    camDataUniforms.storeData(camData.data(), camData.size(), GL_MAP_READ_BIT);
}

void DataManager::prepareUniformImageHandles(){

    if(visualHullBuffers.occupancy.size() > 0){
        visualHullHandlesVec.clear();
        visualHullHandlesVec.reserve(visualHullBuffers.occupancy.size());

        for(int i=0; i<(int)visualHullBuffers.occupancy.size(); i++){
            auto& occ = visualHullBuffers.occupancy[i];
            auto& compressed_occ = visualHullBuffers.compressed_occupancy[i];
            VisualHullDataHandles handles;
            handles.occupancy = occ ? occ->getHandles() : texture_handle{};
            handles.compressed_occupancy = compressed_occ ? compressed_occ->getHandles() : texture_handle{};
            visualHullHandlesVec.push_back(handles);
        }

        visualHullBuffers.handles.storeData(visualHullHandlesVec.data(), visualHullBuffers.occupancy.size(), GL_MAP_READ_BIT);
    }

    for(int lod=0; lod < (int)imageLODs.size(); lod++){
        imageDataVec[lod].clear();
        imageDataVec[lod].reserve(getNbCameras());
        for(int i=0; i<getNbCameras(); i++){
            imageDataVec[lod].push_back(imageLODs[lod].cameras[i].toImageData());
        }
        imageDataUniforms[lod].storeData(imageDataVec[lod].data(), getNbCameras(), GL_MAP_READ_BIT);
    }
}

void DataManager::prepareSceneUniforms(const std::vector<CameraData>& customCams) {

	sceneUniforms = SceneUniforms{};

    prepareCameraDataUniforms(customCams);
//    sceneUniforms.cameraData = (CameraData*)camDataUniforms.getGPUptr();
    const bool useEnvmap = this->useEnvmap();

	for(int i=0; i<imagePyramidLevels; i++){
		auto& lod = sceneUniforms.lods[i];
		auto& imgLod = imageLODs[i];

        lod.imageData = (ImageData*)imageDataUniforms[i].getGPUptr();

		lod.tiles2D = imgLod.tiles2D.toBufferHandle();
		lod.tileDescriptors2D = imgLod.tileDescriptors2D.toBufferHandle();

		lod.NumTiles2D = imgLod.TotalDepthTiles;
		lod.Padd1 = 0;
		lod.Padd2 = 0;
		lod.Padd3 = 0;

		lod.rendered_color_transmittance = imgLod.rendered_color_transmittance.toBufferHandle();
		lod.cinf_transmittance = imgLod.cinf_transmittance.toBufferHandle();
        lod.dLoss_dCinf_transmittance = imgLod.dLoss_dCinf_transmittance.toBufferHandle();
	}

	sceneUniforms.NumCameras = customCams.size() > 0 ? customCams.size() : getNbCameras();
	sceneUniforms.CURRENT_LOD = getCurrentLOD();
	sceneUniforms.SELECTED_LOD = getSelectedLOD();
	sceneUniforms.CURRENT_MAX_LODs = imagePyramidLevels;

    sceneUniforms.PROJECTION_MODEL = encodingData.PROJECTION_MODEL;
    sceneUniforms.UsePerCamLatentCode = getOptimizePerCamLatentCode();

    sceneUniforms.spotsBuffer = SpotsBuffer ? SpotsBuffer->toBufferHandle() : buffer_handle{};

	VisualHullData& data = sceneUniforms.visualHullData;
	data.tileDescriptors2D = visualHullBuffers.tileDescriptors2D.toBufferHandle();
	data.tiles_depth2D = visualHullBuffers.tiles_depth2D.toBufferHandle();
	data.borderPixels = visualHullBuffers.borderPixels.toBufferHandle();

	data.bvhNodes = visualHullBuffers.bvhNodes.toBufferHandle();
	data.segments = visualHullBuffers.segments.toBufferHandle();
    data.handles = (VisualHullDataHandles*)visualHullBuffers.handles.getGPUptr();

    prepareHyperParameters();
    sceneUniforms.hyperparameters = hyperparameters;

	sceneUniformsUBO.storeData(&sceneUniforms, sizeof(SceneUniforms), GL_STATIC_DRAW);
	glBindBufferBase(GL_UNIFORM_BUFFER, 0, sceneUniformsUBO.getID());

    sparseGridUniforms = sparseGridData.toGL(getAngularFeaturesSHOrder());
	sparseGridUBO.storeData(&sparseGridUniforms, sizeof(SparseGridGPU), GL_STATIC_DRAW);
	glBindBufferBase(GL_UNIFORM_BUFFER, 1, sparseGridUBO.getID());

    if(useEnvmap && envmapData){
        envmapUniforms = envmapData->toGL();
        envmapUBO.storeData(&envmapUniforms, sizeof(EnvmapGPU), GL_STATIC_DRAW);
        glBindBufferBase(GL_UNIFORM_BUFFER, 2, envmapUBO.getID());
    }

}

void DataManager::prepareDebugBlock(){
#if BoundsCheckError
	debugBlockLayout z = debugBlockLayout{};
	debugBlockVBO.storeData(&z, sizeof(debugBlockLayout), GL_STATIC_DRAW);
	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 15, debugBlockVBO.getID());
#endif
}
int& DataManager::getSelectedLOD() {
	return params.getInt("Sequence#SelectedLOD");
}

int DataManager::getNbCameras() const {
	return imageLODs.at(0).getNBCameras();
}

float DataManager::getTransmittanceStep(){
    return schedule.getTransmittanceStep(currentLOD, currentIteration);
}
float DataManager::getMinStepSize() {
    return schedule.getMinStepSize(currentLOD, currentIteration);
}

float DataManager::getMaxStepSize() {
    return schedule.getMaxStepSize(currentLOD, currentIteration);
}

float DataManager::getTSDFInverseSlope() {
    return schedule.getTSDFInverseSlope(currentLOD, currentIteration);
}

float DataManager::getLerpedDensity(){
    return schedule.getDensity(currentLOD, currentIteration);
}

float DataManager::getAllocationLimitMultiplier(){
    return schedule.getAllocationLimit(currentLOD, currentIteration);
}

float DataManager::getOutsideMaskLossWeight(){
    return schedule.getOutsideMaskLossWeight(currentLOD, currentIteration);
}

float DataManager::getAngularFeaturesSpatialSmoothness(){
    return schedule.getAngularFeaturesSpatialSmoothness(currentLOD, currentIteration);
}

float DataManager::getAngularFeaturesAngularSmoothness(){
    return schedule.getAngularFeaturesAngularSmoothness(currentLOD, currentIteration);
}

float DataManager::getEnvmapSmoothness(){
    return schedule.getEnvmapSmoothness(currentLOD, currentIteration);
}
float DataManager::getEnvmapEikonal(){
    return schedule.getEnvmapEikonal(currentLOD, currentIteration);
}

int DataManager::getTotalIterations(){
    int s = 0;
    for(int i=0; i<(int)iterations.size(); i++){
        s += iterations.at(i);
    }
    return s;
}

void DataManager::resetIterations(){
    iterations = std::vector<int>(imagePyramidLevels, 0);
}

void DataManager::incrementIterationsAtCurrentLOD(){
    iterations.at(currentLOD)++;
}

int DataManager::getIterationsAtCurrentLOD(){
    return iterations.empty() ? 0 : iterations.at(currentLOD);
}

int DataManager::getMaxIterationsPerLOD(){
    return schedule.getIterations(currentLOD);
}
int DataManager::getCamerasPerBatch(){
    return clamp(schedule.getBatchSize(currentLOD), 1, getNbCameras());
}

glm::vec3& DataManager::getReconstructionVolumeMinCorner() {
	return params.getVec3("ReconstructionVolume#VolumeMinCorner");
}

glm::vec3 DataManager::getReconstructionVolumeMaxCorner() {
	return getReconstructionVolumeMinCorner() + getReconstructionVolumeExtent();
}

glm::vec3& DataManager::getReconstructionVolumeExtent() {
	return params.getVec3("ReconstructionVolume#VolumeExtent");
}

float& DataManager::getReconstructionVoxelSize() {
	return params.getFloat("ReconstructionVolume#VoxelSize");
}

vec4 DataManager::getBaseBackgroundColor() {
    return params.getVec4("Window#BackgroundColor");
}

float DataManager::getLearningRate(){
    return schedule.getLearningRate(currentLOD, currentIteration);
}
float DataManager::getBeta1(){
    return schedule.getBeta1(currentLOD, currentIteration);
}
float DataManager::getBeta2(){
    return schedule.getBeta2(currentLOD, currentIteration);
}
float DataManager::getMLPLearningRate(){
    return schedule.getMLPLearningRate(currentLOD, currentIteration);
}
float DataManager::getMLPbeta1(){
    return schedule.getMLPbeta1(currentLOD, currentIteration);
}
float DataManager::getMLPbeta2(){
    return schedule.getMLPbeta2(currentLOD, currentIteration);
}


float DataManager::getPhotometricLossWeight(){
    return schedule.getPhotometricLossWeight(currentLOD, currentIteration);
}
float DataManager::getPhotometricLossEpsilon(){
    return schedule.getPhotometricLossEpsilon(currentLOD, currentIteration);
}
float DataManager::getEikonalReg(){
    return schedule.getEikonalReg(currentLOD, currentIteration);
}
float DataManager::getTSDFSmoothingReg(){
    return schedule.getTSDFSmoothingReg(currentLOD, currentIteration);
}
float DataManager::getColorSmoothingReg(){
    return schedule.getColorSmoothingReg(currentLOD, currentIteration);
}
float DataManager::getSmoothNormalReg(){
    return schedule.getSmoothNormalReg(currentLOD, currentIteration);
}
float DataManager::getBinarizationReg2D(){
    return schedule.getBinarizationReg2D(currentLOD, currentIteration);
}
float DataManager::getBinarizationReg3D(){
    return schedule.getBinarizationReg3D(currentLOD, currentIteration);
}
float DataManager::getMaskRegularization(){
    return schedule.getMaskReg(currentLOD, currentIteration);
}
float DataManager::getMaskCarvingRegularization(){
    return schedule.getMaskCarvingReg(currentLOD, currentIteration);
}
float DataManager::getNonStickRegularization(){
    return schedule.getNonStickReg(currentLOD, currentIteration);
}
float DataManager::getGaussianKernelSigma(){
    return schedule.getGaussianSigma(currentLOD, currentIteration);
}
float DataManager::getFeaturesLaplacianReg(){
    return schedule.getFeaturesLaplacianReg(currentLOD, currentIteration);
}
float DataManager::getColorCorrectSmoothnessReg(){
    return schedule.getColorCorrectSmoothnessReg(currentLOD, currentIteration);
}

bool& DataManager::getOptimizePerCamLatentCode() {
    return params.getBool("DifferentialRendering#OptimizePerCamLatentCode");
}
bool& DataManager::getOptimizeColorCorrection() {
    return params.getBool("DifferentialRendering#OptimizeColorCorrection");
}
bool& DataManager::getOptimizePerChannelColorCorrection(){
    return params.getBool("DifferentialRendering#OptimizePerChannelColorCorrection");
}
bool& DataManager::getOptimizeWithinLightSpots(){
    return params.getBool("DifferentialRendering#OptimizeWithinLightSpots");
}
bool& DataManager::getIgnoreFresnelTerm() {
    return params.getBool("DifferentialRendering#IgnoreFresnelTerm");
}

void DataManager::prepare_gaussian_weights(float *array) {
    const float sigma = getGaussianKernelSigma();

    float w0 = exp(-0.5f * pow(float(0) / sigma, float(2.0f)));
    float w1 = exp(-0.5f * pow(float(1) / sigma, float(2.0f)));
    float w2 = exp(-0.5f * pow(float(2) / sigma, float(2.0f)));

    const float eps = 1.0E-3f;
    w0 = w0 < eps ? eps : w0;
    w1 = w1 < eps ? eps : w1;
    w2 = w2 < eps ? eps : w2;

    const float normalization = 1.0f / (w0 + 2*w1 + 2*w2);
    w0 *= normalization;
    w1 *= normalization;
    w2 *= normalization;

    array[0] = w0;
    array[1] = w1;
    array[2] = w2;
}

int DataManager::getCurrentLOD() const{
	return currentLOD;
}

void DataManager::nextLOD() {
	currentLOD--;
    currentIteration = 0;
}

void DataManager::resetCurrentLOD() {
	currentLOD = imagePyramidLevels-1;
}

int DataManager::getMLP_Surface_Features() const{
    return encodingData.MLP_SURFACE_FEATURES;
}
int DataManager::getMLP_Surface_Feature_Bands() const{
    return divUp(encodingData.MLP_SURFACE_FEATURES, 4);
}
int DataManager::getMLP_Angular_Features() const{
    return encodingData.MLP_ANGULAR_FEATURES;
}
int DataManager::getMLP_Angular_Feature_Bands() const{
    return divUp(encodingData.MLP_ANGULAR_FEATURES, 4);
}

int DataManager::getAngularFeaturesSHOrder() const{
    return encodingData.ANGULAR_FEATURES_SH_ORDER;
}

void DataManager::allocateVoxelTexture(bool useCudaGLinterop, ivec3 dims, int channels, int encodingSize,
                                       std::unique_ptr<Texture3D>& tex, bool clear) const {

    const ivec4 zero = ivec4(0);

    const int s = (int)log2((float)encodingSize);
    GLenum internalformat, format, type;
    if(channels == 4){
        internalformat = std::array<int, 3>{GL_RGBA8_SNORM, GL_RGBA16F, GL_RGBA32F}[s];
        format = GL_RGBA;
    }else if(channels == 2){
        internalformat = std::array<int, 3>{GL_RG8_SNORM, GL_RG16F, GL_RG32F}[s];
        format = GL_RG;
    }else if(channels == 1){
        internalformat = std::array<int, 3>{GL_R8_SNORM, GL_R16F, GL_R32F}[s];
        format = GL_RED;
    }
    type = std::array<int, 3>{GL_BYTE, GL_HALF_FLOAT, GL_FLOAT}[s];

    tex = std::make_unique<Texture3D>(dims.x, dims.y, dims.z,
                                      internalformat, format, type,
                                      clear,
                                      clear ? &zero : nullptr, useCudaGLinterop);
    tex->createBindlessHandles();
    tex->makeTextureHandleResident(true);
    tex->makeImageHandleResident(true, GL_READ_WRITE);

}


void DataManager::allocateVoxelsTextures(ivec3 dims){
    auto& f = sparseGridData;

    const int param_s = 4; // float32
    const int adam_s = 4; // float32

    allocateVoxelTexture(true, dims, 1, param_s, f.tsdf, true);
    allocateVoxelTexture(true, dims, 1, 2, f.convolved_tsdf, true);
    allocateVoxelTexture(true, dims, 1, 2, f.convolved_tsdf2, true);

    allocateVoxelTexture(true, dims, 1, adam_s, f.adam_g1, true);
    allocateVoxelTexture(true, dims, 1, adam_s, f.adam_g2, true);

    // opengl only supports single comp float atomics on r32 textures
    allocateVoxelTexture(true, dims, 1, 4, f.tsdf_grads, true);
    allocateVoxelTexture(true, dims, 1, 2, f.convolved_tsdf_grads, true);

    allocateVoxelTexture(true, dims, 4, 2, f.voxels_colors, true);
    allocateVoxelTexture(true, dims, 4, 2, f.convolved_voxels_colors, true);

    f.voxels_colors_grads_linear.storeData(nullptr, dims.x*dims.y*dims.z, 0, true, true, true);

    allocateVoxelTexture(true, dims, 4, 2, f.normals, true);
    allocateVoxelTexture(true, dims, 4, 2, f.normals_grads, true);

}

bool DataManager::checkErrors() {
	bool error = false;
#if BoundsCheckError
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
	debugBlockLayout* ptr = (debugBlockLayout*)glMapNamedBuffer(debugBlockVBO.getID(), GL_READ_ONLY);
	if(ptr->debugStructsCount > 0){
		std::cout <<"Found " <<ptr->debugStructsCount <<" errors in the debug buffer. " <<std::endl;
		for(uint i=0; i<min(ptr->debugStructsCount, 10u); i++){
			std::cout <<" Line: " <<ptr->debugStructsArray[i].line;
			std::cout <<" index: " <<ptr->debugStructsArray[i].index;
			std::cout <<" size: " <<ptr->debugStructsArray[i].size;
			int floatData = ptr->debugStructsArray[i].floatData;
			if(floatData == 1){
				std::cout <<"\n data: " <<glm::to_string(ptr->debugStructsArray[i].data);
			}else if(floatData == 2){
				std::cout <<"\n data: " <<glm::to_string(intBitsToFloat(ptr->debugStructsArray[i].data));
			}
			std::cout <<std::endl;
		}
		error = true;
	}
	glUnmapNamedBuffer(debugBlockVBO.getID());
	prepareDebugBlock();
#endif
	return error;
}

FeaturesGPU FeaturesCPU::toGL() const{
    FeaturesGPU f = {};
    for(int i=0; i<MAX_SURFACE_FEATURE_BANDS; i++){
        f.features[i] = features[i].toBufferHandle();
        f.features16f[i] = features16f[i].toBufferHandle();
        f.features_adam_g1[i] = features_adam_g1[i].toBufferHandle();
        f.features_adam_g2[i] = features_adam_g2[i].toBufferHandle();
        f.features_grads[i] = features_grads[i].toBufferHandle();
    }
    return f;
}
void FeaturesCPU::saveToDisk(std::basic_ostream<char>&f, int feature_bands) {
    for(int i=0; i<feature_bands; i++){
        features16f[i].saveToDisk(f);
    }
}
void FeaturesCPU::loadFromDisk(std::basic_istream<char> &f, int feature_bands, bool makeResident, GLuint gpuBuffID) {
    for(int i=0; i<feature_bands; i++){
        features16f[i].updateFromDisk(f, makeResident, gpuBuffID);
    }
}
void FeaturesCPU::makeResident(int feature_bands) {
    for(int i=0; i<feature_bands; i++){
        features16f[i].makeBufferResident(GL_READ_WRITE, true);
    }
}
void FeaturesCPU::keepUpscaleData(){
    for(int i=0; i<MAX_SURFACE_FEATURE_BANDS; i++) {
        features[i].reset();
        features_adam_g1[i].reset();
        features_adam_g2[i].reset();
        features_grads[i].reset();
    }
}

AngularFeaturesGPU AngularFeaturesCPU::toGL() const{
    AngularFeaturesGPU f = {};
    for(int i=0; i<MAX_ANGULAR_FEATURE_BANDS; i++){
        f.features[i] = features[i].toBufferHandle();
        f.features16f[i] = features16f[i].toBufferHandle();
        f.packed_features16f[i] = packed_features16f[i] ? packed_features16f[i]->getHandles() : texture_handle{};
        f.features_adam_g1[i] = features_adam_g1[i].toBufferHandle();
        f.features_adam_g2[i] = features_adam_g2[i].toBufferHandle();
        f.features_grads[i] = features_grads[i].toBufferHandle();
    }
    return f;
}
void AngularFeaturesCPU::saveToDisk(std::basic_ostream<char>&f, int feature_bands) {
    for(int i=0; i<feature_bands; i++){
        features16f[i].saveToDisk(f);
        packed_features16f[i]->saveToDisk(f);
    }
}
void AngularFeaturesCPU::loadFromDisk(std::basic_istream<char> &f, int feature_bands, bool makeResident, GLuint gpuBuffID) {
    for(int i=0; i<feature_bands; i++){
        features16f[i].updateFromDisk(f, makeResident, gpuBuffID);
        Texture3D::fillOrCreate(packed_features16f[i], f, true, gpuBuffID!=-1);
    }
}
void AngularFeaturesCPU::makeResident(int feature_bands) {
    for(int i=0; i<feature_bands; i++){
        features16f[i].makeBufferResident(GL_READ_WRITE, true);
        packed_features16f[i]->makeTextureHandleResident(true, true);
        packed_features16f[i]->makeImageHandleResident(true, GL_READ_WRITE, true);
    }
}
void AngularFeaturesCPU::keepUpscaleData(){
    for(int i=0; i<MAX_ANGULAR_FEATURE_BANDS; i++) {
        features[i].reset();
        features_adam_g1[i].reset();
        features_adam_g2[i].reset();
        features_grads[i].reset();
    }
}

BlockDescriptorLevel BlockDescriptorLevel_CPU::toGL(int* free_blocks_count_ptr) const{
    BlockDescriptorLevel f = {};

    f.compressedOccupancy = compressedOccupancy.toBufferHandle();
    f.inoutFlags = inoutFlags.toBufferHandle();
    f.occupancy = occupancy ? occupancy->getHandles() : texture_handle{};
    f.blocks = blocks.toBufferHandle();
    f.free_blocks_array = free_blocks_array.toBufferHandle();
    f.free_blocks_count = free_blocks_count_ptr;
    f.capacity = capacity;
    f.compressedOccupancyTextureSide = compressedOccupancyTextureSide;

    return f;
}

SparseGridGPU SparseGridCPU::toGL(const int angular_features_sh_order) {

    SparseGridGPU f = {};

    for(int i=0; i<3; i++){
        f.blockDescriptorLevel[i] = blockDescriptorLevel[i]->toGL((int*)free_blocks_count_buffer.getGPUptr() + i);
    }
    f.compressedOccupancyInterpolation = compressedOccupancyInterpolation.toBufferHandle();
    f.visibilityCounters = visibilityCounters.toBufferHandle();

    f.fineOccupancyNeighbors1 = fineOccupancyNeighbors1 ? fineOccupancyNeighbors1->getHandles() : texture_handle{};
    f.fineOccupancyNeighbors2 = fineOccupancyNeighbors2 ? fineOccupancyNeighbors2->getHandles() : texture_handle{};

    f.tsdf = tsdf ? tsdf->getHandles() : texture_handle{};
    f.convolved_tsdf = convolved_tsdf ? convolved_tsdf->getHandles() : texture_handle{};
    f.convolved_tsdf2 = convolved_tsdf2 ? convolved_tsdf2->getHandles() : texture_handle{};

    f.voxels_per_side = voxels_per_side;
    f.voxel_size = voxel_size;

    f.adam_g1 = adam_g1 ? adam_g1->getHandles() : texture_handle{};
    f.adam_g2 = adam_g2 ? adam_g2->getHandles() : texture_handle{};

    f.tsdf_grads = tsdf_grads ? tsdf_grads->getHandles() : texture_handle{};
    f.convolved_tsdf_grads = convolved_tsdf_grads ? convolved_tsdf_grads->getHandles() : texture_handle{};

    f.voxels_colors = voxels_colors ? voxels_colors->getHandles() : texture_handle{};
    f.convolved_voxels_colors = convolved_voxels_colors ? convolved_voxels_colors->getHandles() : texture_handle{};
    f.voxels_colors_grads_linear = voxels_colors_grads_linear.toBufferHandle();

    f.normals = normals ? normals->getHandles() : texture_handle{};
    f.normals_grads = normals_grads ? normals_grads->getHandles() : texture_handle{};

    f.vertices = vertices.toBufferHandle();
    f.features = features->toGL();
    f.angular_features = angular_features->toGL();
    f.mlp = mlp.mlp_buffer.toBufferHandle();
    f.perCamLatentCode = mlp.camera_latent_codes_buffer.toBufferHandle();
    f.frustumTileVisibility = frustumTileVisibility.toBufferHandle();

    f.minCorner = minCorner;
    f.volumeExtents = volumeExtents;

    f.AngularFeaturesSHCoeffs = angular_features_sh_order*angular_features_sh_order;
    // Take the expected size instead of the actual size of the texture
    f.packedAngularFeaturesTexHalfWidth = ceil(sqrt(blockDescriptorLevel[1]->capacity));

    return f;
}

UpscaleData* SparseGridCPU::move2upscale() {
    return new UpscaleData{
            std::move(tsdf),
            std::move(convolved_tsdf),
            {
                    std::move(blockDescriptorLevel[0]),
                    std::move(blockDescriptorLevel[1]),
                    std::move(blockDescriptorLevel[2])
            },
            std::move(features),
            std::move(angular_features),
            std::move(free_blocks_count_buffer),
            std::move(compressedOccupancyInterpolation),
            voxels_per_side,
            voxel_size,
            minCorner
    };
}

PreviousLODGPU UpscaleData::toGL() const{
    PreviousLODGPU d = {};
    for(int i=0; i<3; i++){
        d.blockDescriptorLevel[i] = this->blockDescriptorLevel[i]->toGL((int*)free_blocks_count_buffer.getGPUptr() + i);
    }
    d.compressedOccupancyInterpolation = compressedOccupancyInterpolation.toBufferHandle();
    d.tsdf = tsdf ? tsdf->getHandles() : texture_handle{};
    d.convolved_tsdf = convolved_tsdf->getHandles();
    d.features = features->toGL();
    d.angular_features = angular_features->toGL();

    d.voxels_per_side = voxels_per_side;
    d.voxel_size = voxel_size;
    d.minCorner = minCorner;

    return d;
}
