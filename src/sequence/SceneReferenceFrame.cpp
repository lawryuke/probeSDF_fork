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

#include "SceneReferenceFrame.h"

#include "../imgui/imgui.h"

#include "../rendering_base/Parameters.h"
#include "../glm/mat3x3.hpp"
#include "../glm/gtc/matrix_transform.hpp"
#include "../glm/gtx/euler_angles.hpp"
#include <numbers>

struct values{
	RenderingBase::Parameters params = RenderingBase::Parameters("SceneReferenceFrame");
	float& exposure = params.getFloat("GlobalExposure");
	float& sceneScale = params.getFloat("SceneScale");
	float& frustumsLength = params.getFloat("FrustumsLength");

	glm::vec3& euler_angles = params.getVec3("SceneRotation");
	glm::vec3& translation = params.getVec3("SceneTranslation");

	bool exposureUpdated = true;
	bool sceneScaleUpdated = true;
	bool frustumsLengthUpdated = true;
	bool frameTransformUpdated = true;
};

std::unique_ptr<values> values;

static struct values& getValues(){
	if(!values){
		values = std::make_unique<struct values>();
	}
	return *values;
}

static float toRads(float angle){
	return angle / 180.0f * (float)(std::numbers::pi);
}

void SceneReferenceFrame::updateMainMenu() {

	if (ImGui::BeginMenu("Scene reference frame")) {

		getValues().exposureUpdated = ImGui::SliderFloat("Global Exposure", &getValues().exposure, 1.0E-3f, 10.0f, "%.4f", ImGuiSliderFlags_Logarithmic);

		getValues().sceneScaleUpdated = ImGui::SliderFloat("Scene scale", &getValues().sceneScale, 1.0E-3f, 10.0f, "%.4f", ImGuiSliderFlags_Logarithmic);
		getValues().frustumsLengthUpdated = ImGui::SliderFloat("Frustums length", &getValues().frustumsLength, 0, 1.0f);

		getValues().frameTransformUpdated |= ImGui::SliderFloat("Scene rotation X", &getValues().euler_angles.x, -180.0f, 180.0f);
		getValues().frameTransformUpdated |= ImGui::SliderFloat("Scene rotation Y", &getValues().euler_angles.y, -180.0f, 180.0f);
        getValues().frameTransformUpdated |= ImGui::SliderFloat("Scene rotation Z", &getValues().euler_angles.z, -180.0f, 180.0f);
        getValues().frameTransformUpdated |= ImGui::SliderFloat("Scene translation X", &getValues().translation.x, -10, 10);
		getValues().frameTransformUpdated |= ImGui::SliderFloat("Scene translation Y", &getValues().translation.y, -10, 10);
		getValues().frameTransformUpdated |= ImGui::SliderFloat("Scene translation Z", &getValues().translation.z, -10, 10);

		ImGui::EndMenu();
	}

}

glm::mat4 SceneReferenceFrame::getScaleMatrix(){
	//Hack for dtu
	glm::mat4 m = glm::mat4(1.0);
	m[0] = getValues().params.getVec4("ScaleMatrixRow0");
	m[1] = getValues().params.getVec4("ScaleMatrixRow1");
	m[2] = getValues().params.getVec4("ScaleMatrixRow2");
	m[3] = getValues().params.getVec4("ScaleMatrixRow3");
	m = glm::transpose(m);
	return m;
}

glm::mat3 SceneReferenceFrame::getSceneRotation() {
	return glm::eulerAngleXZY(toRads(getValues().euler_angles.x), toRads(getValues().euler_angles.z), toRads(getValues().euler_angles.y));
}

glm::vec3 SceneReferenceFrame::getSceneRotationEuler(){
	return getValues().euler_angles;
}

glm::vec3 SceneReferenceFrame::getSceneTranslation() {
	return getValues().translation;
}

float SceneReferenceFrame::getSceneScale() {
	return getValues().sceneScale;
}

float SceneReferenceFrame::getFrustumsLength() {
	return getValues().frustumsLength;
}

void SceneReferenceFrame::setAll(glm::mat4 scaleMatrix, glm::vec3 rotationEuler,
		glm::vec3 translation, float sceneScale, float exposure) {
	getValues().params.getFloat("GlobalExposure") = exposure;
	getValues().params.getFloat("SceneScale") = sceneScale;
	getValues().params.getVec3("Rotation") = rotationEuler;
	getValues().params.getVec3("Translation") = translation;
	getValues().params.getVec4("ScaleMatrixRow0") = scaleMatrix[0];
	getValues().params.getVec4("ScaleMatrixRow1") = scaleMatrix[1];
	getValues().params.getVec4("ScaleMatrixRow2") = scaleMatrix[2];
	getValues().params.getVec4("ScaleMatrixRow3") = scaleMatrix[3];
}

glm::mat4 SceneReferenceFrame::getSceneTransform() {
	glm::mat4 transform = glm::mat4(1.0);
	glm::mat3 R = SceneReferenceFrame::getSceneRotation();
	glm::vec3 T = SceneReferenceFrame::getSceneTranslation();
	float s = SceneReferenceFrame::getSceneScale();

	transform = glm::mat4(R * s);
	transform[3] = glm::vec4(T, 1.0);
	return transform;
}

float& SceneReferenceFrame::getRenderExposure() {
	return getValues().exposure;
}
