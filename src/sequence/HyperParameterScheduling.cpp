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

#include "HyperParameterScheduling.h"

#include "../imgui/imgui.h"
#include "../json/json.hpp"

#include <fstream>
#include <iostream>
#include <memory>

using json = nlohmann::json;

#define safe_read(key, json, prev, cur) \
    if(json.contains(#key)){            \
        json.at(#key).get_to(cur.key);  \
    }else if(prev != nullptr){          \
        cur.key = prev->key;            \
    }else{                              \
        throw std::invalid_argument("missing key detected: " #key); \
    }                                   \

#define safe_read_vec(key, json, prev, cur) \
    if(json.contains(#key)){                \
        if(json.at(#key).is_array()){       \
            json.at(#key).get_to(cur.key);  \
        }else{                              \
           cur.key = {};                    \
           cur.key.push_back(json.at(#key).get<float>());\
        }                                   \
    }else if(prev != nullptr){          \
        cur.key = prev->key;            \
    }else{                              \
        throw std::invalid_argument("missing key detected: " #key); \
    }                                   \
    if(cur.key.empty()){                \
        throw std::invalid_argument("key to empty vector: " #key); \
    }   \


int textCallback(ImGuiInputTextCallbackData* data){
    return 0;
}

bool HyperParameterScheduling::updateUI(){

    ImGui::PushID("Parse");
    if(ImGui::Button(contentsNotSaved ? "Parse*" : "Parse")){
        try{
            std::string contents(buff.data());
            std::vector<HyperParamsSchedule> schedules = parse(contents);
            this->schedules = schedules;
            lastErrorMSG = "";
            this->contents = contents;
            contentsNotSaved = false;
        }catch(std::exception& e){
            lastErrorMSG = e.what();
            std::cout <<e.what() <<std::endl;
        }
    }
    ImGui::PopID();

    ImGui::SameLine();
    if(ImGui::Button("Reset")){
        for(int i=0; i<contents.size(); i++){
            buff[i] = contents[i];
        }
        lastErrorMSG = "";
        contentsNotSaved = false;
    }
    ImGui::SameLine();
    if(ImGui::Button("Reload")){
        read(path);
    }

    if(lastErrorMSG != ""){
        ImGui::TextColored(ImVec4(1, 0, 1, 1), "%s", lastErrorMSG.c_str());
    }

    bool edited = ImGui::InputTextMultiline("##HyperParameterScheduling", buff.data(), buff.size(),
                              ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() * 32),
                              ImGuiInputTextFlags_AllowTabInput,
                              nullptr, nullptr);
    contentsNotSaved |= edited;

    return edited;
}


void HyperParameterScheduling::read(const std::string& path){
    this->path = path;

    std::ifstream f(path);
    f.seekg(0, std::ios::end);
    size_t size = f.tellg();
    contents = std::string(size, ' ');
    f.seekg(0);
    f.read(&contents[0], size);

    std::vector<HyperParamsSchedule> schedules = parse(contents);
    this->schedules = schedules;
    for(int i=0; i<contents.size(); i++){
        buff[i] = contents[i];
    }
    buff[contents.size()] = '\0';
}

std::vector<HyperParamsSchedule> HyperParameterScheduling::parse(const std::string &contents) {
    json data = json::parse(contents);

    int num_lods;
    data.at("num_lods").get_to(num_lods);

    std::vector<HyperParamsSchedule> schedules;
    schedules.clear();
    schedules.reserve(num_lods);
    for(int lod = num_lods-1; lod>=0; lod--){
        schedules.insert(schedules.begin(), HyperParamsSchedule{});
        HyperParamsSchedule* prevSchedule = lod == num_lods - 1 ? nullptr : &schedules[1];
        auto& schedule = schedules[0];

        bool exists = data.find("LOD" + std::to_string(lod)) != data.end();
        if(!exists){
            if(lod = num_lods-1){
                throw std::invalid_argument("At least one lod must be defined.");
            }else{
                break;
            }
        }

        auto& lod_data = data.at("LOD" + std::to_string(lod));

        safe_read_vec(LearningRate, lod_data, prevSchedule, schedule);
        safe_read_vec(Beta1, lod_data, prevSchedule, schedule);
        safe_read_vec(Beta2, lod_data, prevSchedule, schedule);

        safe_read_vec(MLPLearningRate, lod_data, prevSchedule, schedule);
        safe_read_vec(MLPbeta1, lod_data, prevSchedule, schedule);
        safe_read_vec(MLPbeta2, lod_data, prevSchedule, schedule);

        safe_read_vec(PhotometricLossWeight, lod_data, prevSchedule, schedule);
        safe_read_vec(PhotometricLossEpsilon, lod_data, prevSchedule, schedule);
        safe_read_vec(EikonalReg, lod_data, prevSchedule, schedule);
        safe_read_vec(TSDFSmoothingReg, lod_data, prevSchedule, schedule);
        safe_read_vec(FeaturesLaplacianReg, lod_data, prevSchedule, schedule);
        safe_read_vec(ColorSmoothingReg, lod_data, prevSchedule, schedule);
        safe_read_vec(SmoothNormalReg, lod_data, prevSchedule, schedule);
        safe_read_vec(ColorCorrectSmoothnessReg, lod_data, prevSchedule, schedule);

        safe_read_vec(MaskReg, lod_data, prevSchedule, schedule);
        safe_read_vec(MaskCarvingReg, lod_data, prevSchedule, schedule);
        safe_read_vec(NonStickReg, lod_data, prevSchedule, schedule);
        safe_read_vec(BinarizationReg2D, lod_data, prevSchedule, schedule);
        safe_read_vec(BinarizationReg3D, lod_data, prevSchedule, schedule);

        safe_read(batch_size, lod_data, prevSchedule, schedule);
        safe_read(iterations, lod_data, prevSchedule, schedule);
        safe_read_vec(density, lod_data, prevSchedule, schedule);

        safe_read_vec(GaussianSigma, lod_data, prevSchedule, schedule);
        safe_read_vec(TSDFInverseSlope, lod_data, prevSchedule, schedule);
        safe_read_vec(MinStepSize, lod_data, prevSchedule, schedule);
        safe_read_vec(MaxStepSize, lod_data, prevSchedule, schedule);
        safe_read_vec(TransmittanceStep, lod_data, prevSchedule, schedule);
        safe_read_vec(AllocationLimit, lod_data, prevSchedule, schedule);
        safe_read_vec(OutsideMaskLossWeight, lod_data, prevSchedule, schedule);

        safe_read_vec(AngularFeaturesSpatialSmoothness, lod_data, prevSchedule, schedule);
        safe_read_vec(AngularFeaturesAngularSmoothness, lod_data, prevSchedule, schedule);

        safe_read_vec(EnvmapSmoothness, lod_data, prevSchedule, schedule);
        safe_read_vec(EnvmapEikonal, lod_data, prevSchedule, schedule);

        if(schedule.batch_size >= 256){
            throw std::invalid_argument("batch_size must be < 256");
        }

    }

    return schedules;
}

float getLerpedVal(const std::vector<float>& vec, const int iteration, const int iterations){
    const int N = (int)vec.size();
    if(N == 0){
        throw std::invalid_argument("empty vector!");
    }else if(N == 1){
        return vec.at(0);
    }else{
        float f = iteration / float(iterations-1);
        if(f >= 1.0f){
            return vec.at(N-1);
        }
        for(int i=0; i<N-1; i++){
            if(f < (i+1) / float(N-1)){
                float a = vec.at(i);
                float b = vec.at(i+1);
                float fa = i / float(N-1);
                float fb = (i+1) / float(N-1);
                return a + (f - fa) / (fb - fa) * (b - a);
            }
        }
    }
    throw std::invalid_argument("should not happen");
}

float HyperParameterScheduling::getLearningRate(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).LearningRate, iteration, getIterations(lod));
}
float HyperParameterScheduling::getBeta1(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).Beta1, iteration, getIterations(lod));
}
float HyperParameterScheduling::getBeta2(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).Beta2, iteration, getIterations(lod));
}
float HyperParameterScheduling::getMLPLearningRate(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).MLPLearningRate, iteration, getIterations(lod));
}
float HyperParameterScheduling::getMLPbeta1(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).MLPbeta1, iteration, getIterations(lod));
}
float HyperParameterScheduling::getMLPbeta2(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).MLPbeta2, iteration, getIterations(lod));
}
float HyperParameterScheduling::getPhotometricLossWeight(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).PhotometricLossWeight, iteration, getIterations(lod));
}
float HyperParameterScheduling::getPhotometricLossEpsilon(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).PhotometricLossEpsilon, iteration, getIterations(lod));
}
float HyperParameterScheduling::getEikonalReg(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).EikonalReg, iteration, getIterations(lod));
}
float HyperParameterScheduling::getTSDFSmoothingReg(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).TSDFSmoothingReg, iteration, getIterations(lod));
}
float HyperParameterScheduling::getFeaturesLaplacianReg(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).FeaturesLaplacianReg, iteration, getIterations(lod));
}
float HyperParameterScheduling::getColorSmoothingReg(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).ColorSmoothingReg, iteration, getIterations(lod));
}
float HyperParameterScheduling::getSmoothNormalReg(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).SmoothNormalReg, iteration, getIterations(lod));
}
float HyperParameterScheduling::getColorCorrectSmoothnessReg(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).ColorCorrectSmoothnessReg, iteration, getIterations(lod));
}
int HyperParameterScheduling::getBatchSize(int lod) {
    return schedules.at(lod).batch_size;
}
int HyperParameterScheduling::getIterations(int lod) {
    return schedules.at(lod).iterations;
}
float HyperParameterScheduling::getDensity(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).density, iteration, getIterations(lod));
}
float HyperParameterScheduling::getGaussianSigma(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).GaussianSigma, iteration, getIterations(lod));
}
float HyperParameterScheduling::getTSDFInverseSlope(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).TSDFInverseSlope, iteration, getIterations(lod));
}
float HyperParameterScheduling::getMinStepSize(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).MinStepSize, iteration, getIterations(lod));
}
float HyperParameterScheduling::getMaxStepSize(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).MaxStepSize, iteration, getIterations(lod));
}
float HyperParameterScheduling::getTransmittanceStep(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).TransmittanceStep, iteration, getIterations(lod));
}
float HyperParameterScheduling::getAllocationLimit(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).AllocationLimit, iteration, getIterations(lod));
}
float HyperParameterScheduling::getOutsideMaskLossWeight(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).OutsideMaskLossWeight, iteration, getIterations(lod));
}
float HyperParameterScheduling::getMaskReg(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).MaskReg, iteration, getIterations(lod));
}
float HyperParameterScheduling::getMaskCarvingReg(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).MaskCarvingReg, iteration, getIterations(lod));
}
float HyperParameterScheduling::getNonStickReg(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).NonStickReg, iteration, getIterations(lod));
}
float HyperParameterScheduling::getBinarizationReg2D(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).BinarizationReg2D, iteration, getIterations(lod));
}
float HyperParameterScheduling::getBinarizationReg3D(int lod, int iteration) {
    return getLerpedVal(schedules.at(lod).BinarizationReg3D, iteration, getIterations(lod));
}

float HyperParameterScheduling::getAngularFeaturesSpatialSmoothness(int lod, int iteration){
    return getLerpedVal(schedules.at(lod).AngularFeaturesSpatialSmoothness, iteration, getIterations(lod));
}
float HyperParameterScheduling::getAngularFeaturesAngularSmoothness(int lod, int iteration){
    return getLerpedVal(schedules.at(lod).AngularFeaturesAngularSmoothness, iteration, getIterations(lod));
}


float HyperParameterScheduling::getEnvmapSmoothness(int lod, int iteration){
    return getLerpedVal(schedules.at(lod).EnvmapSmoothness, iteration, getIterations(lod));
}
float HyperParameterScheduling::getEnvmapEikonal(int lod, int iteration){
    return getLerpedVal(schedules.at(lod).EnvmapEikonal, iteration, getIterations(lod));
}

HyperParameterScheduling::~HyperParameterScheduling() {
    std::cout <<"Writing " <<path <<std::endl;
    std::ofstream f(path.c_str());
    f.write(contents.c_str(), contents.size());
}

HyperParameterScheduling::HyperParameterScheduling(){

}
