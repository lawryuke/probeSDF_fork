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

#ifndef SEQUENCE_SCENEREFERENCEFRAME_H_
#define SEQUENCE_SCENEREFERENCEFRAME_H_

#include "../glm/mat3x3.hpp"
#include "../glm/mat4x4.hpp"

class SceneReferenceFrame {
public:
	static void updateMainMenu();

	static void setAll(glm::mat4 scaleMatrix, glm::vec3 rotationEuler, glm::vec3 translation, float sceneScale, float exposure);
	static float getSceneScale();
	static glm::mat4 getScaleMatrix();
	static glm::mat3 getSceneRotation();
	static glm::vec3 getSceneRotationEuler();
	static glm::vec3 getSceneTranslation();
	static float getFrustumsLength();
	static glm::mat4 getSceneTransform();
	static float& getRenderExposure();

};
#endif /* SEQUENCE_SCENEREFERENCEFRAME_H_ */
