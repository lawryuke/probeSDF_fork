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

#ifndef SRC_CAMERA_H_
#define SRC_CAMERA_H_

#include "../opengl_loader/glad/glad.h"//include glad before every inclusion of glfw
#include "GLFW/glfw3.h"

#include "../glm/vec2.hpp"
#include "../glm/vec3.hpp"
#include "../glm/vec4.hpp"
#include "../glm/mat4x4.hpp"

#include <functional>
#define _USE_MATH_DEFINES
#include <cmath>
#include <numbers>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include "../imgui/imgui.h"

namespace RenderingBase {

class Camera {
public:
	Camera();
	virtual ~Camera();

	void updateView(GLFWwindow *window, bool windowHovered, float scroll);

	void setVsync(bool vsync);

    float getFovY() const;
	glm::mat4 getProjectionMatrix() const;
	glm::mat4 getViewMatrix() const;
    glm::mat4& getViewMatrix();
	glm::mat4 getInvViewMatrix() const;
	glm::mat4 getViewMatrixNoTranslation() const;
	glm::mat4 getProjectionViewMatrix() const;
    glm::mat4& getProjectionViewMatrix();
	glm::vec3 getCameraPos() const;
	glm::vec3& getCameraPos();
	glm::vec3 getCameraDir() const;
	glm::vec3 getPrevCameraPos() const;
	glm::vec3 getPrevCameraDir() const;

	float getNearPlane() const {
		return nearPlane;
	}
	float getFarPlane() const {
		return farPlane;
	}

	float getScroll() const{
		return scroll;
	}

	bool isGUIHovered() const{
		return windowHovered;
	}
	glm::vec2 getMouseCoords() const {
		return mouseFramebufferCoords;
	}
	glm::vec2 getMouseNDC() const {
		return mouseNDC;
	}
	glm::vec2 getMouseNDCPrev() const {
		return mouseNDCPrev;
	}

	bool is_ctrl_pressed() const {
		return ctrlKey;
	}

	bool is_alt_pressed() const {
		return altKey;
	}

	bool is_shift_pressed() const {
		return shiftKey;
	}

	bool is_lmb_pressed() const {
		return lmbPressed;
	}

	bool is_rmb_pressed() const {
		return rmbPressed;
	}

	bool is_cmb_pressed() const {
		return cmbPressed;
	}

	glm::vec3 getCamRight() const {
		return camRight;
	}

	glm::vec3 getCamUp() const {
		return camUp;
	}

	glm::vec2 getWindowSize() const {
		return window_size;
	}

	bool canSee(glm::vec3 position, float radius) const;

	const std::vector<glm::vec4>& getFrustumCorners() const {
		return frustum_corners;
	}

	const std::vector<unsigned int>& getFrustumEdgesIndices() const {
		return frustum_edges_indices;
	}

	const glm::mat4& getInvProjView() const {
		return invProjView;
	}

	const glm::mat4& getInvProj() const {
		return invProj;
	}


	GLFWwindow* getWindow() const {
		return window;
	}

	void setMovementsEnabled(bool b){
		movementsEnabled = b;
	}

    void setRotateCam(bool rotateCam = false) {
        this->rotateCam = rotateCam;
    }

    bool isRotateCam() const {
        return rotateCam;
    }

    void setConeMovement(bool coneMovement) {
        this->coneMovement = coneMovement;
    }

    bool isConeMovement() const {
        return coneMovement;
    }

	float& getTheta() {
		return theta;
	}

    float& getPhi() {
        return phi;
    }

	int getThetaRotationSteps() const{
		return thetaRotationSteps;
	}

	glm::vec3& getCamLookPos(){
		return lookPos;
	}

	void setMenubarSize(ImVec2 menubarSize) {
		this->menubarSize = glm::vec2(menubarSize.x, menubarSize.y);
	}

	glm::vec2 getMenubarSize() const{
		return menubarSize;
	}

    bool isFreeCam() const{
        return freeCam;
    }

    void setFreeCam(bool freeCam) {
        this->freeCam = freeCam;
    }

    void setAnglesFromDir() {
        phi = asin(-camDir.y);
        theta = atan2( -camDir.x / cos(phi),  -camDir.z / cos(phi));
    }

    bool IsWindowHovered(){
        return windowHovered;
    }

    float getDt(){
        return dt;
    }

private:
	int thetaRotationSteps = 360;
	float d = 3;
	float theta = 0;
	float phi = 0;

	float nearPlane = 0.001f;
	float farPlane = 80.0f;

	float camSpeed = 0.25f * 1.0f / 60.0f;
    float fovY = (float) std::numbers::pi / 4.0f;

	glm::mat4 viewMat;
	glm::mat4 invViewMat;
	glm::mat4 viewMatNoTranslation;
	glm::mat4 projMat;
	glm::mat4 projView;
	glm::mat4 invProj;
	glm::mat4 invProjView;
	glm::vec3 camPos = glm::vec3(0, 0, 0);
	glm::vec3 lookPos = glm::vec3(0, 1, 0);
	glm::vec3 camDir;
	glm::vec3 camUp;
	glm::vec3 camRight;
	glm::vec3 prevCamPos = glm::vec3(0.0f);
	glm::vec3 prevCamDir = glm::vec3(1.0f);

	glm::vec2 mouseFramebufferCoords;
	glm::vec2 mouseNDC;
	glm::vec2 mouseNDCPrev;
	glm::vec2 window_size;
	glm::ivec2 menubarSize;

	glm::vec4 frustum_planes[6];
	std::vector<glm::vec4> frustum_corners = std::vector<glm::vec4>(8);//Frustum corners in world-space
	const std::vector<unsigned int> frustum_edges_indices = {
			0, 1, 	2, 3,	4, 5,	6, 7,
			0, 2,	1, 3,	4, 6,	5, 7,
			0, 4,	1, 5,	2, 6,	3, 7
	};

    bool coneMovement = false;
	bool freeCam = false;
	bool rotateCam = false;
	bool ctrlKey = false;
	bool altKey = false;
	bool shiftKey = false;
	bool lmbPressed = false;
	bool rmbPressed = false;
	bool cmbPressed = false;

	bool windowHovered = false;
	float scroll = 0;
	bool movementsEnabled = true;

	GLFWwindow *window = nullptr;

	int64_t lastTime = 0;
    float dt = 0.0f; // elapsed time since last frame in seconds

};

}

#endif /* SRC_CAMERA_H_ */
