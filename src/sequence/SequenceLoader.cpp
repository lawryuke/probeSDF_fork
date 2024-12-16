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

#include "SequenceLoader.h"

#include "../tinyxml2/tinyxml2.h"
using namespace tinyxml2;

#include <regex>
#include <fstream>
#include <cstring>

#include "SceneReferenceFrame.h"
#include "SparseGrid.h"
#include "HyperParameterScheduling.h"

#include "../minizip/zip.h"
#include "../minizip/unzip.h"

static inline std::string writeVec3(vec3 v) {
	std::stringstream ss;
	ss <<v.x <<" " <<v.y <<" " <<v.z;
	return ss.str();
}
static inline std::string writeMat3(mat3 m) {
	std::stringstream ss;
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			ss << m[j][i] <<" ";
		}
	}
	return ss.str();
}

static inline glm::vec3 readVec3(const char *str) {
	std::stringstream ss(str);
	glm::vec3 v;
	ss >> v.x >> v.y >> v.z;
	return v;
}
static inline glm::mat3 readMat3(const char *str) {
	std::stringstream ss(str);
	glm::mat3 m;
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			ss >> m[j][i];
		}
	}
	return m;
}

SequenceInfo SequenceLoader::load(
		const std::string &sceneConfigFilepath,
		std::string sequencefilepath,
        std::string calibrationfilepath,
        std::string schedulefilepath,
        RenderingBase::Parameters& params) {

	const auto folder = std::filesystem::path(sceneConfigFilepath).parent_path();

	if(std::filesystem::path(sequencefilepath).is_relative()){
		sequencefilepath = folder.string() + "/" + sequencefilepath;
	}
    if(std::filesystem::path(calibrationfilepath).is_relative()){
        calibrationfilepath = folder.string() + "/" + calibrationfilepath;
    }
    if(std::filesystem::path(schedulefilepath).is_relative()){
        schedulefilepath = folder.string() + "/" + schedulefilepath;
    }

	SequenceInfo sequenceInfo;

	{
		XMLDocument doc;
		doc.LoadFile(sequencefilepath.c_str());

		const XMLElement *video = doc.RootElement();

		if (!video) {
			throw "Couldn't read " + sequencefilepath;
		}

		const XMLElement *information = video->FirstChildElement("Information");

		sequenceInfo.nbCameras = std::atoi(information->Attribute("nbCamera"));
		sequenceInfo.record_fps = std::atof(information->Attribute("fps"));
		sequenceInfo.beginId = std::atoi(information->Attribute("beginId"));
		sequenceInfo.endId = std::atoi(information->Attribute("endId"));

		sequenceInfo.cameras.reserve(sequenceInfo.nbCameras);

		const XMLElement *camera = information->NextSiblingElement("Camera");
		while (camera) {
			int id = std::atoi(camera->Attribute("id"));
			std::string path = camera->Attribute("path");
			std::string fileNameFormat = camera->Attribute("fileNameFormat");
			std::string silhouettePath = path;
            std::string maskPath = camera->Attribute("mask_path") ? camera->Attribute("mask_path") : "";
            std::string maskFormat = camera->Attribute("maskFileNameFormat") ? camera->Attribute("maskFileNameFormat") : "Unkown_maskFileNameFormat";
            sequenceInfo.cameras.emplace_back(CameraInfo{id, path, fileNameFormat, silhouettePath, maskPath, maskFormat,
				sequenceInfo.beginId, sequenceInfo.endId});
			camera = camera->NextSiblingElement("Camera");
		}

		std::cout << "Read sequence file " << sequencefilepath << " with "
				<< sequenceInfo.nbCameras << " cameras." << std::endl;

		if(sequenceInfo.nbCameras > MAX_CAMERAS){
			throw "Error, at most " + std::to_string(MAX_CAMERAS) + " cameras are supported.";
		}

		sequenceInfo.sequenceDir =
				std::filesystem::path(sequencefilepath).parent_path().string();
		sequenceInfo.silhouettesDir = std::filesystem::path(sequenceInfo.sequenceDir).parent_path().string() + "/MaskedSilhouettes";

		sequenceInfo.hasSilhouettes = std::filesystem::exists(sequenceInfo.silhouettesDir);
		if(sequenceInfo.hasSilhouettes){
			std::cout <<"Silhouettes dir detected: " <<sequenceInfo.silhouettesDir <<std::endl;
		}

        sequenceInfo.hasMasks = params.getBool("Window#UseMasks");

	}

	{
		XMLDocument doc;
		doc.LoadFile(calibrationfilepath.c_str());
		const XMLElement *CalibrationResult = doc.RootElement();
		if (!CalibrationResult) {
			throw "Couldn't read " + calibrationfilepath;
		}

		const XMLElement *information = CalibrationResult->FirstChildElement(
				"Information");

		bool error = false;
		error |= sequenceInfo.nbCameras != std::atoi(information->Attribute("nbCamera"));
//		if (information->FindAttribute("units") != nullptr) {
//			error |= std::string("mm") != information->Attribute("units");
//		} else {
//			std::cout << "No units were specified, assuming mm" << std::endl;
//		}
//		if (information->FindAttribute("up") != nullptr) {
//			error |= std::string("+z") != information->Attribute("up");
//		} else {
//			std::cout << "No up vector given, assuming up == +z." << std::endl;
//		}
		if (error) {
			throw std::string("Error while reading ") + sequencefilepath;
		}
		const XMLElement *camera = information->NextSiblingElement("Camera");
		int n = 0;
		while (camera) {
			CameraInfo &camInfo = sequenceInfo.cameras.at(n);

			int id = std::atoi(camera->Attribute("id"));
			if (id != camInfo.ID) {
				throw std::string("Error while reading ") + sequencefilepath;
			}

			camInfo.width = std::atoi(camera->Attribute("width"));
			camInfo.height = std::atoi(camera->Attribute("height"));

			const XMLElement *eK = camera->FirstChildElement("K");
			const XMLElement *eDistortion = camera->FirstChildElement(
					"Distortion");
			const XMLElement *eR = camera->FirstChildElement("R");
			const XMLElement *eT = camera->FirstChildElement("T");

			const XMLAttribute* attribModel = eDistortion->FindAttribute("model");
			if(attribModel == nullptr){
//				std::cout <<"No projection model given, defaulting to 4dview" <<std::endl;
				camInfo.projection_model = PROJECTION_TYPE::PROJECTION_FOURDVIEW;
			}else{
				std::string distortionModel = attribModel->Value();
//				std::cout <<distortionModel <<std::endl;

				if(distortionModel == "opencv"){
					camInfo.projection_model = PROJECTION_TYPE::PROJECTION_OPENCV;
				}else if(distortionModel == "4dview"){
					camInfo.projection_model = PROJECTION_TYPE::PROJECTION_FOURDVIEW;
				}else{
					throw std::string(
							"Only 'opencv' and '4dview' are accepted distortion models for now");
				}
			}

			camInfo.distortion.push_back(
					std::atof(eDistortion->Attribute("K1")));
			camInfo.distortion.push_back(
					std::atof(eDistortion->Attribute("K2")));

			if(camInfo.projection_model == PROJECTION_TYPE::PROJECTION_FOURDVIEW){
				camInfo.distortion.push_back(
						std::atof(eDistortion->Attribute("Cx")));
				camInfo.distortion.push_back(
						std::atof(eDistortion->Attribute("Cy")));
			}else{
				camInfo.distortion.push_back(0);
				camInfo.distortion.push_back(0);
			}
			//camInfo.distortion.push_back(std::atof(eDistortion->Attribute("K3")));
			//ignore K3
			camInfo.distortion.push_back(0);
			//ignore P1 and P2 as well

			camInfo.K_backup = camInfo.K = readMat3(eK->GetText());
			camInfo.R_backup = camInfo.R = readMat3(eR->GetText());
			camInfo.T_backup = camInfo.T = readVec3(eT->GetText());
			camInfo.distortion_backup = camInfo.distortion;

            // load the light spots locations
            const XMLElement *eSpots = camera->FirstChildElement("Spots");
            if(eSpots){
                int numSpots = std::atoi(eSpots->Attribute("num"));
                camInfo.spots.reserve(numSpots);
                const XMLElement *spot = eSpots->FirstChildElement("Spot");
                for(int i=0; i<numSpots; i++){
                    float x = std::atof(spot->Attribute("x"));
                    float y = std::atof(spot->Attribute("y"));
                    float r = std::atof(spot->Attribute("r"));

                    camInfo.spots.push_back(vec4(x, y, r, 0.0f));

                    spot = spot->NextSiblingElement("Spot");
                }
            }

			camera = camera->NextSiblingElement("Camera");
			n++;
		}

		std::cout << "Read calibration file " << calibrationfilepath << " with "
				<< sequenceInfo.nbCameras << " cameras." << std::endl;
	}

    sequenceInfo.numSpots = 0;
    for(int i=0; i<(int)sequenceInfo.cameras.size(); i++){
        sequenceInfo.cameras[i].firstSpot = sequenceInfo.numSpots;
        sequenceInfo.numSpots += (int)sequenceInfo.cameras[i].spots.size();
    }

	sequenceInfo.projection_model = sequenceInfo.cameras.at(0).projection_model;
	for(CameraInfo& cam : sequenceInfo.cameras){
		if(cam.projection_model != sequenceInfo.projection_model){
			throw "All cameras must use the same projection model";
		}
	}

    sequenceInfo.schedule_file = schedulefilepath;

	return sequenceInfo;
}

void SequenceLoader::save(SequenceInfo& sequenceInfo,
		const std::string &sequencefilepath,
		const std::string &calibrationfilepath){
	{
		XMLDocument doc;

		XMLElement *video = doc.NewElement("Video");
		doc.InsertFirstChild(video);

		XMLElement *information = video->InsertNewChildElement("Information");
		information->SetAttribute("nbCamera", sequenceInfo.nbCameras);
		information->SetAttribute("fps", sequenceInfo.record_fps);
		information->SetAttribute("beginId", sequenceInfo.beginId);
		information->SetAttribute("endId", sequenceInfo.endId);

		for(const CameraInfo& camInfo : sequenceInfo.cameras){
			XMLElement *camera = video->InsertNewChildElement("Camera");
			camera->SetAttribute("id", camInfo.ID);
			camera->SetAttribute("path", camInfo.path.c_str());
			camera->SetAttribute("fileNameFormat", camInfo.fileformat.c_str());
		}

		doc.SaveFile(sequencefilepath.c_str());
	}

	{
		XMLDocument doc;

		XMLElement *CalibrationResult = doc.NewElement("CalibrationResult");
		doc.InsertFirstChild(CalibrationResult);

		XMLElement *information = CalibrationResult->InsertNewChildElement(
				"Information");
		information->SetAttribute("nbCamera", sequenceInfo.nbCameras);

		for(const CameraInfo& camInfo : sequenceInfo.cameras){
			XMLElement *camera = CalibrationResult->InsertNewChildElement("Camera");
			camera->SetAttribute("id", camInfo.ID);
			camera->SetAttribute("width", camInfo.width);
			camera->SetAttribute("height", camInfo.height);

			XMLElement *eK = camera->InsertNewChildElement("K");
			eK->SetText(writeMat3(camInfo.K_backup).c_str());

			XMLElement *eDistortion = camera->InsertNewChildElement(
					"Distortion");
			eDistortion->SetAttribute("model", "opencv");
			eDistortion->SetAttribute("K1", camInfo.distortion_backup.at(0));
			eDistortion->SetAttribute("K2", camInfo.distortion_backup.at(1));
			if(camInfo.projection_model == PROJECTION_TYPE::PROJECTION_FOURDVIEW){
				eDistortion->SetAttribute("Cx", camInfo.distortion_backup.at(2));
				eDistortion->SetAttribute("Cy", camInfo.distortion_backup.at(3));
			}else{
				eDistortion->SetAttribute("P1", 0);
				eDistortion->SetAttribute("P2", 0);
			}
			eDistortion->SetAttribute("K3", 0);

			XMLElement *eR = camera->InsertNewChildElement("R");
			eR->SetText(writeMat3(camInfo.R_backup).c_str());

			XMLElement *eT = camera->InsertNewChildElement("T");
			eT->SetText(writeVec3(camInfo.T_backup).c_str());
		}

		doc.SaveFile(calibrationfilepath.c_str());
	}
}


bool SequenceLoader::loadHeaders(
		const std::function<void(std::unordered_map<std::string, std::string>&)>& replacements) {
	std::unordered_map<std::string, std::string> m;

	replacements(m);

	// glsl syntax hacks
	m["___flat"] = "flat";
	m["___out"] = "out";
	m["___in"] = "in";
	m["___inout"] = "inout";
	m["___discard"] = "discard";
	m["//--"] = "";
	m["/\\*--"] = "";
	m["--\\*/"] = "";

	m["#include"] = "";
	m["\\bstatic\\b"] = "";
	m["\\binline\\b"] = "";
	m["__UNKOWN_SIZE"] = "";


	std::string regex_str = "";
	for(const auto& [s, d] : m){
		if(regex_str.size() > 0){
			regex_str += "|" + s;
		}else{
			regex_str += s;
		}
	}

	std::regex re = std::regex(regex_str);

	std::vector<std::string> headers;

	headers.push_back("resources/shaders/common/GLSLDefines.h");
	headers.push_back("resources/shaders/common/HandleTypes.h");
    headers.push_back("resources/shaders/common/MLP_Defines.h");
	headers.push_back("resources/shaders/common/GPUCommonTypes.h");
	headers.push_back("resources/shaders/common/constants.h");
	headers.push_back("resources/shaders/common/SceneUniforms.h");
	headers.push_back("resources/shaders/common/SparseGridCommon.h");
	headers.push_back("resources/shaders/common/SDF.h");
	headers.push_back("resources/shaders/common/rayVSBox.h");
	headers.push_back("resources/shaders/common/Exposure.h");
	headers.push_back("resources/shaders/common/projection.h");
	headers.push_back("resources/shaders/common/sampling3D.h");
	headers.push_back("resources/shaders/common/rayCommon.h");
    headers.push_back("resources/shaders/common/PrevLOD.h");
    headers.push_back("resources/shaders/common/normals.h");
    headers.push_back("resources/shaders/common/SparseGridUpdate.h");

	RenderingBase::ShaderLoader::instance->loadHeaders(headers, m, re);

	return true;
}

