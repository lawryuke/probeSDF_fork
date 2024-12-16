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

#ifndef MYPROJECT_HYPERPARAMETERSCHEDULING_H
#define MYPROJECT_HYPERPARAMETERSCHEDULING_H

#include <string>
#include <vector>
#include <memory>
#include "../glm/glm.hpp"

struct HyperParamsSchedule{
    std::vector<float> LearningRate; // features and tsdf learning rates
    std::vector<float> Beta1;        // adam's first moment
    std::vector<float> Beta2;        // adam's second moment

    std::vector<float> MLPLearningRate; // mlp weights and color correction curves learning rates
    std::vector<float> MLPbeta1;
    std::vector<float> MLPbeta2;

    std::vector<float> PhotometricLossWeight;
    std::vector<float> PhotometricLossEpsilon;
    std::vector<float> EikonalReg;
    std::vector<float> TSDFSmoothingReg;
    std::vector<float> FeaturesLaplacianReg;
    std::vector<float> ColorSmoothingReg;
    std::vector<float> SmoothNormalReg;
    std::vector<float> ColorCorrectSmoothnessReg;
    std::vector<float> MaskReg;
    std::vector<float> MaskCarvingReg;
    std::vector<float> NonStickReg;
    std::vector<float> BinarizationReg2D;
    std::vector<float> BinarizationReg3D;

    int batch_size;             // number of cameras per batch
    int iterations;             // number of iterations for that lod
    std::vector<float> density; // neus' density values

    std::vector<float> GaussianSigma;
    std::vector<float> TSDFInverseSlope;
    std::vector<float> MinStepSize;
    std::vector<float> MaxStepSize;
    std::vector<float> TransmittanceStep;
    std::vector<float> AllocationLimit;
    std::vector<float> OutsideMaskLossWeight;

    std::vector<float> AngularFeaturesSpatialSmoothness;
    std::vector<float> AngularFeaturesAngularSmoothness;

    std::vector<float> EnvmapSmoothness;
    std::vector<float> EnvmapEikonal;

};

struct ImGuiInputTextCallbackData;

class HyperParameterScheduling {
public:
    HyperParameterScheduling();
    ~HyperParameterScheduling();

    bool updateUI();
    void read(const std::string& path);
    std::vector<HyperParamsSchedule> parse(const std::string& contents);

    float getLearningRate(int lod, int iteration);
    float getBeta1(int lod, int iteration);
    float getBeta2(int lod, int iteration);

    float getMLPLearningRate(int lod, int iteration);
    float getMLPbeta1(int lod, int iteration);
    float getMLPbeta2(int lod, int iteration);

    float getPhotometricLossWeight(int lod, int iteration);
    float getPhotometricLossEpsilon(int lod, int iteration);
    float getEikonalReg(int lod, int iteration);
    float getTSDFSmoothingReg(int lod, int iteration);
    float getFeaturesLaplacianReg(int lod, int iteration);
    float getColorSmoothingReg(int lod, int iteration);
    float getSmoothNormalReg(int lod, int iteration);
    float getColorCorrectSmoothnessReg(int lod, int iteration);
    float getMaskReg(int lod, int iteration);
    float getMaskCarvingReg(int lod, int iteration);
    float getNonStickReg(int lod, int iteration);
    float getBinarizationReg2D(int lod, int iteration);
    float getBinarizationReg3D(int lod, int iteration);

    int getBatchSize(int lod);
    int getIterations(int lod);
    float getDensity(int lod, int iteration);
    float getGaussianSigma(int lod, int iteration);
    float getTSDFInverseSlope(int lod, int iteration);
    float getMinStepSize(int lod, int iteration);
    float getMaxStepSize(int lod, int iteration);
    float getTransmittanceStep(int lod, int iteration);
    float getAllocationLimit(int lod, int iteration);
    float getOutsideMaskLossWeight(int lod, int iteration);

    float getAngularFeaturesSpatialSmoothness(int lod, int iteration);
    float getAngularFeaturesAngularSmoothness(int lod, int iteration);

    float getEnvmapSmoothness(int lod, int iteration);
    float getEnvmapEikonal(int lod, int iteration);

private:
    std::vector<HyperParamsSchedule> schedules; // one schedule per lod
    std::string path;
    std::string contents;
    bool contentsNotSaved=false;

    const int buff_size = 1024 * 1024;
    std::vector<char> buff = std::vector<char>(buff_size, '\0');
    std::string lastErrorMSG="";
};


#endif //MYPROJECT_HYPERPARAMETERSCHEDULING_H
