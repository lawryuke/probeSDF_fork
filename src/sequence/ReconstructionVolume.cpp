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

#include "ReconstructionVolume.h"

#include <assimp/Importer.hpp>
#include <assimp/Exporter.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>
#include <assimp/Logger.hpp>
#include <assimp/DefaultLogger.hpp>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <random>
#include "../glm/gtx/hash.hpp"

#include "../tinyply/tinyply.h"

#include "Morton.h"
#include "../rendering_base/AsyncLoader.h"
#include "SceneReferenceFrame.h"

#include <cstddef>
#include<fstream>

ReconstructionVolume::ReconstructionVolume(DataManager& dataManager) : dataManager(dataManager), marchingCubes(dataManager) {

    reserveAllVoxelsShader.init_uniforms({"AllocateBlocks"});
	reserveVoxelsShader.init_uniforms({"RemoveOutsideFOV", "UnreliableVisualHullMode", "AllocateBlocks"});
	initDepthmapsShader.init_uniforms({"segmentationPyramidLevel"});
	fillVoxelsShader.init_uniforms({});
    fillVoxelsEllipsoidShader.init_uniforms({});
	volumeBoxShader.init_uniforms({"projectionView", "transform", "minCorner", "maxCorner", "color",
		"PROJECTION_TYPE", "canvas_transform", "selectedCamIndex", "RemoveDistortion"});
	meshShader.init_uniforms({"projection", "view", "transform", "camPos",
		"useColors", "PROJECTION_TYPE", "canvas_transform", "selectedCamIndex", "RemoveDistortion", "clipEquation"});
	planeCutShader.init_uniforms({"projectionView", "transform",
		"PlaneCutMode",
		"PlaneCutType", "mousePos",
		"ConvolvedValues", "FeatureBand", "SelectedAxis", "SelectedSHCoeff"});

    envmapPlaneCutShader.init_uniforms({"projectionView", "transform", "SelectedAxis",
                                        "SelectedFace", "PlaneCutMode", "PlaneCutType",
                                        "mousePos", "SelectedSHCoeff", "LerpedValues", "PlaneCutOffset", "camCenter"});

	timers.reserve(NUM_OPS);
	for(int i=0; i<NUM_OPS; i++){
		timers.emplace_back(GL_TIME_ELAPSED);
	}

	quad.bind();
	float positions[] = { -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f };
	quad.createFloatAttribute(0, positions, 8, 2, 0, GL_STATIC_DRAW);
	quad.unbind();
}

ReconstructionVolume::~ReconstructionVolume() {
}

float ReconstructionVolume::getTimerMs(OPS op, bool total){
    if(total){
        return timers.at(op).getTotal()*1.0E-6f;
    }else{
	    return timers.at(op).getLastResult(true)*1.0E-6f;
    }
}

bool ReconstructionVolume::displayStatusMsg(SparseGrid* octree){
	static bool overflow = false;
	int TotalVertices = dataManager.sparseGridData.TotalVertices;

	overflow = TotalVertices > params.getFloat("MaxVertices")*1000.0f;

	if(overflow)ImGui::SetNextItemOpen(true, ImGuiCond_Always);
	if(ImGui::TreeNode("Reconstruction volume status")){
		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Reserve Voxels: %.3f ms", timers.at(RESERVE_VOXELS).getLastResult(true)*1.0E-6f);
		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Init Voxels: %.3f ms", timers.at(INIT_VOXELS).getLastResult(true)*1.0E-6f);
		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Marching cubes: %.3f ms", timers.at(MARCHING_CUBES).getLastResult(true)*1.0E-6f);
		ImGui::TextColored(ImVec4(1, 0, 1, 1), "Total vertices: %.3fK ", TotalVertices*1.0E-3f);
		if(overflow){
			ImGui::SameLine(0.0f, -1.0f);
			ImGui::TextColored(ImVec4(0, 1, 0, 1), "Overflow!");
		}

		ImGui::TreePop();
	}
	return overflow;
}

void ReconstructionVolume::updateGUI(SparseGrid* sparseGrid, bool readOnly) {
	bool change = false;

	if(!readOnly){
		ImGui::Separator();
		ImGui::SliderFloat3("Volume Min Corner (m)", &dataManager.getReconstructionVolumeMinCorner().x, -10, 10, "%.3f");
		ImGui::SliderFloat3("Volume Extent (m)", &dataManager.getReconstructionVolumeExtent().x, 1, 20, "%.3f");
		ImGui::SliderFloat("Voxel size (mm)", &dataManager.getReconstructionVoxelSize(), 0.5f, 40.0f, "%.3f", ImGuiSliderFlags_Logarithmic);

		const ivec3 voxelsPerAxis = ivec3(round(params.getVec3("VolumeExtent") / (params.getFloat("VoxelSize")*0.001f)));

		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Voxels per axis: %d x %d x %d", voxelsPerAxis.x, voxelsPerAxis.y, voxelsPerAxis.z);

		ImGui::Checkbox("Remove voxels outside field of view", &params.getBool("DifferentialRendering#RemoveOutsideFOV"));
        HelpMarker("Voxels outside of the field of view of the cameras won't be created. \nUse this if you know the object is fully encompassed in the field of view of all the cameras.");
        ImGui::Checkbox("Unreliable visual hull mode", &params.getBool("DifferentialRendering#UnreliableVisualHullMode"));
        HelpMarker("Use this if the visual hull can't be trusted due to too few cameras.\n-All voxels will be instantiated\n-A regularization is applied so that the tsdf doesn't stick to the sides");
	}

	ImGui::Separator();
	if(ImGui::TreeNode("Marching Cubes")){
		ImGui::Checkbox("Render Mesh", &params.getBool("RenderMesh"));
		if(params.getBool("RenderMesh")){
			ImGui::SameLine();
			ImGui::Checkbox("Use colors", &params.getBool("useColors"));
		}
        ImGui::Checkbox("Remove Ground", &params.getBool("RemoveGround"));
        if(params.getBool("RemoveGround")){
            ImGui::SliderFloat("Ground Height", &params.getFloat("GroundHeight"), -2.0f, 2.0f, "%.3f");
        }

		ImGui::SliderFloat("Max Vertices", &params.getFloat("MaxVertices"), 1, 20000, "%.0fK");
		change |= ImGui::SliderFloat("Isosurface offset", &params.getFloat("SDF_OFFSET"), -1.0f, 1.0f, "%.3f");

		if(ImGui::Button("Extract Mesh") || change){
			extractMesh();
		}
		ImGui::SameLine();
		if(ImGui::Button("Export Mesh to temp")){
			exportMeshToTemp();
		}
		ImGui::TreePop();
	}
	ImGui::Separator();

	displayStatusMsg(sparseGrid);

    ImGui::Checkbox("Plane cut", &IsPlaneCutActive);
    if(dataManager.envmapData){
        ImGui::Checkbox("Envmap Plane cut", &IsEnvmapPlaneCutActive);
    }
}

void ReconstructionVolume::showPlaneCutWindow(){
	if(!IsPlaneCutActive){
		return;
	}
	ImGui::Begin("Plane Cut", &IsPlaneCutActive);

    int& axis = params.getInt("PlaneCutAxis");
	ImGui::Text("Plane: ");
	ImGui::SameLine();
	ImGui::RadioButton("x", &axis, 0);
	ImGui::SameLine();
	ImGui::RadioButton("y", &axis, 1);
	ImGui::SameLine();
	ImGui::RadioButton("z", &axis, 2);
	ImGui::SameLine();
	ImGui::Checkbox("Flip plane", &params.getBool("PlaneCutFlipped"));
    ImGui::SliderFloat("Plane Cut Offset", &params.getFloat("PlaneCutOffset"), -1, 1);

	ImGui::Checkbox("Draw plane cut", &params.getBool("DrawPlaneCut"));
	if(params.getBool("DrawPlaneCut")){

		ImGui::Separator();
		ImGui::Text("Type:");

        int& type = params.getInt("PlaneCutType");

		ImGui::RadioButton("Values", &type, 0);
		ImGui::SameLine();
		ImGui::RadioButton("ADAM", &type, 1);
		ImGui::SameLine();
		ImGui::RadioButton("ADAM G1", &type, 2);
		ImGui::SameLine();
		ImGui::RadioButton("ADAM G2", &type, 3);
		ImGui::SameLine();
		ImGui::RadioButton("Gradients", &type, 4);
		HelpMarker("Derivatives of the photometric loss,\nwritten by the rays during the backward pass");
        ImGui::SameLine();
        ImGui::RadioButton("Visibility", &type, 5);
        HelpMarker("Number of cameras that contributed to a voxel's gradients");

        int& PlaneCutMode = params.getInt("PlaneCutMode");
        ImGui::Separator();
        ImGui::Text("Component:");
        ImGui::RadioButton("TSDF", &PlaneCutMode, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Normal", &PlaneCutMode, 1);
        ImGui::RadioButton("Predicted Color", &PlaneCutMode, 2);
        ImGui::SameLine();
        ImGui::RadioButton("Features", &PlaneCutMode, 3);
        ImGui::SameLine();
        ImGui::RadioButton("Angular Features", &PlaneCutMode, 4);

        ImGui::Separator();
        ImGui::Checkbox("Convolved Values", &params.getBool("PlaneCutConvolvedValues"));
        if(PlaneCutMode == 3 || PlaneCutMode == 4){
            const int bands = PlaneCutMode == 3 ? dataManager.getMLP_Surface_Feature_Bands() : dataManager.getMLP_Angular_Feature_Bands();
            int& band = params.getInt("PlaneCutFeatureBand");
            if(bands > 1){
                ImGui::SliderInt("Feature Band", &band, 0, bands-1);
            }
            band = clamp(band, 0, bands-1);
        }
        if(PlaneCutMode == 4){
            const int order = dataManager.getAngularFeaturesSHOrder();
            ImGui::SliderInt("Selected SH Coeff", &params.getInt("PlaneCutSelectedSHCoeff"), 0, order*order-1);
        }

        ImGui::Separator();

        if(params.getBool("DrawPlaneCut")){
            ImGui::TextColored(ImVec4(0, 1, 0, 1), "Cursor Value: %.8f %.8f %.8f %.8f",
					planeCutValueUnderMouseCursor.x,
					planeCutValueUnderMouseCursor.y,
					planeCutValueUnderMouseCursor.z,
					planeCutValueUnderMouseCursor.w);
        }
    }

    ImGui::End();
}

void ReconstructionVolume::showEnvmapPlaneCutWindow(){
    if(!IsEnvmapPlaneCutActive || !dataManager.envmapData){
        return;
    }
    ImGui::Begin("Envmap Plane Cut", &IsEnvmapPlaneCutActive);

    int& axis = params.getInt("EnvmapPlaneCutAxis");
    ImGui::Text("Plane: ");
    ImGui::SameLine();
    ImGui::RadioButton("x", &axis, 0);
    ImGui::SameLine();
    ImGui::RadioButton("y", &axis, 1);
    ImGui::SameLine();
    ImGui::RadioButton("z", &axis, 2);
    ImGui::SliderFloat("Plane Cut Offset", &params.getFloat("EnvmapPlaneCutOffset"), -1, 1);
    int& frustum_selection = params.getInt("EnvmapPlaneCutFace");
    ImGui::Text("Frustum selection: ");
    frustum_selection ^= ImGui::RadioButton("+X", (frustum_selection>>0)&1) << 0; ImGui::SameLine();
    frustum_selection ^= ImGui::RadioButton("-X", (frustum_selection>>1)&1) << 1; ImGui::SameLine();
    frustum_selection ^= ImGui::RadioButton("+Y", (frustum_selection>>2)&1) << 2; ImGui::SameLine();
    frustum_selection ^= ImGui::RadioButton("-Y", (frustum_selection>>3)&1) << 3; ImGui::SameLine();
    frustum_selection ^= ImGui::RadioButton("+Z", (frustum_selection>>4)&1) << 4; ImGui::SameLine();
    frustum_selection ^= ImGui::RadioButton("-Z", (frustum_selection>>5)&1) << 5; ImGui::SameLine();
    bool& DrawEnvmapPlaneCut = params.getBool("DrawEnvmapPlaneCut");
    ImGui::Checkbox("Draw plane cut", &DrawEnvmapPlaneCut);
    if(DrawEnvmapPlaneCut){

        ImGui::Separator();
        ImGui::Text("Type:");

        int& type = params.getInt("EnvmapPlaneCutType");
        ImGui::RadioButton("Values", &type, 0);
        ImGui::SameLine();
        ImGui::RadioButton("ADAM", &type, 1);
        ImGui::SameLine();
        ImGui::RadioButton("ADAM G1", &type, 2);
        ImGui::SameLine();
        ImGui::RadioButton("ADAM G2", &type, 3);
        ImGui::SameLine();
        ImGui::RadioButton("Gradients", &type, 4);
        HelpMarker("Derivatives of the photometric loss,\nwritten by the rays during the backward pass");
        ImGui::SameLine();
        ImGui::RadioButton("Visibility", &type, 5);
        HelpMarker("Number of cameras that contributed to a voxel's gradients");

        int& mode = params.getInt("EnvmapPlaneCutMode");
        ImGui::Separator();
        ImGui::Text("Component:");
        ImGui::RadioButton("TSDFs", &mode, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Features", &mode, 1);
        ImGui::RadioButton("Predicted Color", &mode, 2);
        ImGui::SameLine();
        ImGui::RadioButton("Predicted Color grads", &mode, 3);
        ImGui::SameLine();
        ImGui::RadioButton("Angular Features", &mode, 4);

        ImGui::Separator();
        ImGui::Checkbox("Lerped Angular Features", &params.getBool("EnvmapPlaneCutLerpedValues"));
        if(mode == 4){
            const int SH_Order = dataManager.envmapData->SH_Order;
            ImGui::SliderInt("Selected SH Coeff", &params.getInt("EnvmapPlaneCutSelectedSHCoeff"), -1, SH_Order*SH_Order-1);
        }

        ImGui::Separator();

        if(params.getBool("DrawEnvmapPlaneCut")){
            ImGui::TextColored(ImVec4(0, 1, 0, 1), "Cursor Value: %.8f %.8f %.8f %.8f",
                               planeCutValueUnderMouseCursor.x,
                               planeCutValueUnderMouseCursor.y,
                               planeCutValueUnderMouseCursor.z,
                               planeCutValueUnderMouseCursor.w);
        }
    }



    ImGui::End();
}

void ReconstructionVolume::render(int selectedCameraIndex, const RenderingBase::Camera &camera,
		bool RenderMeshAlone, bool SideBySideViews, bool NoVolumeLines) {

	glm::mat4 transform = glm::mat4(1.0);

	const glm::ivec2 mousePos = glm::ivec2(camera.getMouseCoords().x, camera.getMouseCoords().y);

	if(!NoVolumeLines){
		//Reconstruction volume
		volumeBoxShader.start();
		volumeBoxShader.loadInt("PROJECTION_TYPE", RENDER_PROJECTION_TYPE::PROJECT_ON_3D_CANVAS);
		volumeBoxShader.loadMat4("projectionView", camera.getProjectionViewMatrix());
		volumeBoxShader.loadMat4("transform", transform);
		volumeBoxShader.loadInt("selectedCamIndex", selectedCameraIndex);
		volumeBoxShader.loadVec3("minCorner", dataManager.getReconstructionVolumeMinCorner());
		volumeBoxShader.loadVec3("maxCorner", dataManager.getReconstructionVolumeMaxCorner());
		volumeBoxShader.loadVec4("color", glm::vec4(0, 1, 1, 1));
		RenderingBase::VAO gridVolume;
		gridVolume.bind();
		glm::ivec4 data = glm::ivec4(0);
		gridVolume.createIntAttribute(0, &data.x, 4, 4, 0, GL_STATIC_DRAW, 0);
		gridVolume.bindAttribute(0);
		glLineWidth(1.0f);
		glDrawArrays(GL_POINTS, 0, 1);
		gridVolume.unbindAttribute(0);
		gridVolume.unbind();
		volumeBoxShader.stop();
	}

    const bool DrawPlaneCut = IsPlaneCutActive && params.getBool("DrawPlaneCut");
    const bool DrawEnvmapPlaneCut = IsEnvmapPlaneCutActive && params.getBool("DrawEnvmapPlaneCut");

    RenderingBase::VBO buffer = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);
    if(DrawPlaneCut || DrawEnvmapPlaneCut){
        buffer.storeData(&planeCutValueUnderMouseCursor, sizeof(glm::vec4), GL_STATIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer.getID());
    }

	if(IsPlaneCutActive){

        const int axis = params.getInt("PlaneCutAxis");
		glm::vec3 a = (dataManager.getReconstructionVolumeMaxCorner() - dataManager.getReconstructionVolumeMinCorner()) * 0.5f;
		glm::vec3 b = (dataManager.getReconstructionVolumeMaxCorner() + dataManager.getReconstructionVolumeMinCorner()) * 0.5f;
        const float offset = (b + params.getFloat("PlaneCutOffset") * a)[axis];

		glm::mat4 transform = glm::mat4();
		transform[0][0] = a.x;
		transform[1][1] = a.y;
		transform[2][2] = a.z;
		transform[3] = glm::vec4(b, 1.0);
		transform[3][axis] = offset;

		if(axis == 0){
			transform = transform * glm::rotate(glm::mat4(1.0f), (float)std::numbers::pi / 2.0f, glm::vec3(0, 1, 0));
		}else if(axis == 1){
			transform = transform * glm::rotate(glm::mat4(1.0f), (float)std::numbers::pi / 2.0f, glm::vec3(1, 0, 0));
		}
		clipEquation = glm::vec4(0.0);
		clipEquation[axis] = 1;
		clipEquation.w = -offset;
		if(params.getBool("PlaneCutFlipped")){
			clipEquation *= -1.0f;
		}

        if(DrawPlaneCut){
			dataManager.prepareSceneUniforms();
			dataManager.prepareDebugBlock();

			planeCutShader.start();
			planeCutShader.loadMat4("transform", transform);
			planeCutShader.loadMat4("projectionView", camera.getProjectionViewMatrix());
			planeCutShader.loadInt("PlaneCutMode", params.getInt("PlaneCutMode"));
			planeCutShader.loadInt("PlaneCutType", params.getInt("PlaneCutType"));
			planeCutShader.loadInt("ConvolvedValues", params.getBool("PlaneCutConvolvedValues"));
			planeCutShader.loadiVec2("mousePos", mousePos);
            planeCutShader.loadInt("FeatureBand", params.getInt("PlaneCutFeatureBand"));
            planeCutShader.loadInt("SelectedAxis", axis);
            planeCutShader.loadInt("SelectedSHCoeff", params.getInt("PlaneCutSelectedSHCoeff"));

			quad.bind();
			quad.bindAttribute(0);
			glDisable(GL_CULL_FACE);
			glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
			glEnable(GL_CULL_FACE);
			quad.unbindAttribute(0);
			quad.unbind();

            planeCutShader.stop();
		}

	}else{
		clipEquation = glm::vec4(0.0);
	}

    if(IsEnvmapPlaneCutActive){
        const int axis = params.getInt("EnvmapPlaneCutAxis");
        glm::vec3 a = (vec3(+1) - vec3(-1)) * 0.5f;
        glm::vec3 b = (vec3(+1) + vec3(-1)) * 0.5f;
        const float offset = (b + params.getFloat("EnvmapPlaneCutOffset") * a)[axis];

        glm::mat4 transform = glm::mat4();
        transform[0][0] = a.x;
        transform[1][1] = a.y;
        transform[2][2] = a.z;
        transform[3] = glm::vec4(b, 1.0);
        transform[3][axis] = offset;

        if(axis == 0){
            transform = transform * glm::rotate(glm::mat4(1.0f), (float)std::numbers::pi / 2.0f, glm::vec3(0, 1, 0));
        }else if(axis == 1){
            transform = transform * glm::rotate(glm::mat4(1.0f), (float)std::numbers::pi / 2.0f, glm::vec3(1, 0, 0));
        }
        if(DrawEnvmapPlaneCut){
            dataManager.prepareSceneUniforms();
            dataManager.prepareDebugBlock();
            int& frustum_selection = params.getInt("EnvmapPlaneCutFace");

            envmapPlaneCutShader.start();
            envmapPlaneCutShader.loadMat4("projectionView", camera.getProjectionViewMatrix());
            envmapPlaneCutShader.loadMat4("transform", transform);
            envmapPlaneCutShader.loadInt("SelectedAxis", axis);
            envmapPlaneCutShader.loadInt("PlaneCutMode", params.getInt("EnvmapPlaneCutMode"));
            envmapPlaneCutShader.loadInt("PlaneCutType", params.getInt("EnvmapPlaneCutType"));
            envmapPlaneCutShader.loadiVec2("mousePos", mousePos);
            envmapPlaneCutShader.loadInt("SelectedSHCoeff", params.getInt("EnvmapPlaneCutSelectedSHCoeff"));
            envmapPlaneCutShader.loadInt("LerpedValues", params.getBool("EnvmapPlaneCutLerpedValues"));
            envmapPlaneCutShader.loadFloat("PlaneCutOffset", params.getFloat("EnvmapPlaneCutOffset"));
            envmapPlaneCutShader.loadVec3("camCenter", camera.getCameraPos());
            quad.bind();
            quad.bindAttribute(0);
            glDisable(GL_CULL_FACE);
            for(int i=0; i<6; i++){
                if((frustum_selection >> i) & 1){
                    envmapPlaneCutShader.loadInt("SelectedFace", i);
                    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                }
            }

            glEnable(GL_CULL_FACE);
            quad.unbindAttribute(0);
            quad.unbind();
            envmapPlaneCutShader.stop();
        }

    }

    if(DrawPlaneCut || DrawEnvmapPlaneCut){
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
        dataManager.checkErrors();
        planeCutValueUnderMouseCursor = *(glm::vec4*)glMapNamedBuffer(buffer.getID(), GL_READ_ONLY);
        glUnmapNamedBuffer(buffer.getID());
    }


	const auto renderMesh = [this, &camera, &mousePos](bool useColors, glm::mat4 transform){
		if(dataManager.sparseGridData.TotalVertices == 0 || dataManager.sparseGridData.vertices.getSize() == 0){
			return;
		}

		meshShader.start();
		meshShader.loadMat4("projection", camera.getProjectionMatrix());
		meshShader.loadMat4("view", camera.getViewMatrix());
		meshShader.loadMat4("transform", transform);
		meshShader.loadVec3("camPos", camera.getCameraPos());
		meshShader.loadInt("useColors", useColors);
		meshShader.loadInt("PROJECTION_TYPE", RENDER_PROJECTION_TYPE::PROJECT_ON_3D_CANVAS);
		meshShader.loadVec4("clipEquation", clipEquation);

		RenderingBase::VAO vao;
		vao.bind();
		dataManager.sparseGridData.vertices.bindAs(GL_ARRAY_BUFFER);
		glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0);
		glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)16);
		dataManager.sparseGridData.vertices.unbindAs(GL_ARRAY_BUFFER);
		vao.bindAttributes({0, 1});

		glEnable(GL_DEPTH_TEST);
		glDisable(GL_CULL_FACE);
		glDrawArrays(GL_TRIANGLES, 0, dataManager.sparseGridData.TotalVertices);
		glEnable(GL_CULL_FACE);

		vao.unbindAttributes({0, 1});
		vao.unbind();

		meshShader.stop();

	};

	transform = SceneReferenceFrame::getSceneTransform();
	transform = glm::inverse(transform);

	if(!RenderMeshAlone || !SideBySideViews){
		if(params.getBool("RenderMesh")){
			renderMesh(params.getBool("useColors"), transform);
		}
	}else if(RenderMeshAlone){
		glm::vec3 offset = glm::vec3(dataManager.getReconstructionVolumeExtent().x, 0, 0);
		renderMesh(true, transform);
		renderMesh(false, glm::translate(transform, -offset * SceneReferenceFrame::getSceneScale()));
	}

}

void ReconstructionVolume::render(int selectedCameraIndex, const glm::mat4& canvas_transform, bool RemoveDistortion,
		bool RenderMesh, bool NoVolumeLines){

	if(!NoVolumeLines){
		//Reconstruction volume

		volumeBoxShader.start();
		volumeBoxShader.loadInt("PROJECTION_TYPE", RENDER_PROJECTION_TYPE::PROJECT_ON_2D_CANVAS);
		volumeBoxShader.loadMat4("canvas_transform", canvas_transform);
		volumeBoxShader.loadInt("selectedCamIndex", selectedCameraIndex);
		volumeBoxShader.loadInt("RemoveDistortion", RemoveDistortion);
		volumeBoxShader.loadVec3("minCorner", dataManager.getReconstructionVolumeMinCorner());
		volumeBoxShader.loadVec3("maxCorner", dataManager.getReconstructionVolumeMaxCorner());
		volumeBoxShader.loadVec4("color", glm::vec4(0, 1, 1, 1));
		RenderingBase::VAO gridVolume;
		gridVolume.bind();
		glm::ivec4 data = glm::ivec4(0);
		gridVolume.createIntAttribute(0, &data.x, 4, 4, 0, GL_STATIC_DRAW, 0);
		gridVolume.bindAttribute(0);
		glLineWidth(1.0f);
		glDrawArrays(GL_POINTS, 0, 1);
		gridVolume.unbindAttribute(0);
		gridVolume.unbind();
		volumeBoxShader.stop();
	}



	if(RenderMesh && dataManager.sparseGridData.TotalVertices > 0){
		renderTestCamera(selectedCameraIndex, canvas_transform, getCurrentImageLOD().cameras, false);
	}

}

void ReconstructionVolume::renderTestCamera(int selectedCameraIndex, const glm::mat4& canvas_transform,
		const std::vector<CameraInfo>& cameras, bool useColors){

	glm::mat4 transform = SceneReferenceFrame::getSceneTransform();
	transform = glm::inverse(transform);

	meshShader.start();
	meshShader.loadMat4("transform", transform);
	meshShader.loadVec3("camPos", cameras.at(selectedCameraIndex).center());
	meshShader.loadInt("useColors", useColors);
	meshShader.loadInt("PROJECTION_TYPE", RENDER_PROJECTION_TYPE::PROJECT_ON_2D_CANVAS);
	meshShader.loadMat4("canvas_transform", canvas_transform);
	meshShader.loadInt("selectedCamIndex", selectedCameraIndex);
	meshShader.loadInt("RemoveDistortion", true);

	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);

	RenderingBase::VAO vao;
	vao.bind();
	dataManager.sparseGridData.vertices.bindAs(GL_ARRAY_BUFFER);
	glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0);
	glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)16);
	dataManager.sparseGridData.vertices.unbindAs(GL_ARRAY_BUFFER);
	vao.bindAttributes({0, 1});

	glDrawArrays(GL_TRIANGLES, 0, dataManager.sparseGridData.TotalVertices);

	vao.unbindAttributes({0, 1});
	vao.unbind();
	glDisable(GL_DEPTH_TEST);

	meshShader.stop();
}

bool ReconstructionVolume::build(SparseGrid& grid, PrepareCudaData& prepareCudaData){

	dataManager.resetCurrentLOD();
	grid.DisplayedGridLevel = params.getInt("Sequence#SelectedLOD") = dataManager.getCurrentLOD();

	reserveVoxels(grid, prepareCudaData);

	return false;
}

void ReconstructionVolume::extractMesh(){
	auto& sparseGridData = dataManager.sparseGridData;

    const float minVertices = 10*1000;
	const float maxVertices = params.getFloat("MaxVertices")*1000;

	auto& q = timers.at(MARCHING_CUBES).push_back();
	q.begin();

    int allocatedVertices = (int)sparseGridData.vertices.getSize();
    if((sparseGridData.TotalVertices > allocatedVertices && allocatedVertices < maxVertices) ||
            (sparseGridData.TotalVertices < 0.8f * allocatedVertices && sparseGridData.TotalVertices > minVertices)){
        allocatedVertices = (int)std::min(std::max(sparseGridData.TotalVertices * 1.1f, minVertices), maxVertices);
        sparseGridData.vertices.storeData(nullptr, allocatedVertices, GL_MAP_READ_BIT, true);
        std::cout <<"Creating vertices buffer with " <<allocatedVertices <<" vertices." <<std::endl;
    }


	while(true){
		dataManager.prepareSceneUniforms();
		dataManager.prepareDebugBlock();
		sparseGridData.TotalVertices = marchingCubes.extractMesh(
				params.getFloat("SDF_OFFSET"),
				SceneReferenceFrame::getSceneTransform(),
                params.getBool("RemoveGround"),
                params.getFloat("GroundHeight"));

        // check if we need a larger buffer but that we are still smaller than the max amount
		if((sparseGridData.TotalVertices > allocatedVertices && allocatedVertices < maxVertices) ||
                (sparseGridData.TotalVertices < 0.8f * allocatedVertices && sparseGridData.TotalVertices > minVertices)){
            allocatedVertices = (int)std::min(std::max(sparseGridData.TotalVertices * 1.1f, minVertices), maxVertices);
			sparseGridData.vertices.storeData(nullptr, allocatedVertices, GL_MAP_READ_BIT, true);
            std::cout <<"Creating vertices buffer with " <<allocatedVertices <<" vertices." <<std::endl;
		}else{
            break;
        }

	}

	q.end();

}

struct vert{
	vec3 p;
	uint n;
};

struct vertHash{
	uint operator()(const struct vert &v) const {
		return std::hash<vec3>()(v.p);
	}
};
struct vertEqu{
	bool operator()(const struct vert& v1, const struct vert& v2) const{
    	   return v1.p == v2.p;
    }
};


std::function<void()> ReconstructionVolume::exportMeshTo(const std::string& path,
		const std::string& format){
	auto& sparseGridData = dataManager.sparseGridData;
	const unsigned int N = (unsigned int)std::min(sparseGridData.TotalVertices, int(params.getFloat("MaxVertices")*1000));

	if(N==0){
		return [](){
		};//No vertices at all
	}

	glm::mat4 transform = SceneReferenceFrame::getScaleMatrix();

	const uint32_t data_size = (uint32_t)(N * sizeof(Vertex));

	RenderingBase::VBO TransferBuffer = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);
	TransferBuffer.storeData(nullptr, data_size, GL_STATIC_DRAW);
	glCopyNamedBufferSubData(sparseGridData.vertices.getID(), TransferBuffer.getID(), 0, 0, data_size);

	const float* mappedPtr = (const float*)glMapNamedBuffer(TransferBuffer.getID(), GL_READ_ONLY);
	std::vector<Vertex> rawData = std::vector<Vertex>(N);
	std::memcpy(rawData.data(), mappedPtr, data_size);
	glUnmapNamedBuffer(TransferBuffer.getID());

//	//this is executed by a normal worker thread
	return [path, rawData=std::move(rawData), N, format, transform](){

		if(format != "plyb"){
			aiScene scene;
			scene.mRootNode = new aiNode();
			aiMesh* mesh = new aiMesh();
			scene.mNumMeshes = 1;
			scene.mMeshes = new aiMesh*[1]{mesh};
			mesh->mNumVertices = N;
			mesh->mNumFaces = N/3;

			scene.mMaterials = new aiMaterial*[ 1 ];
			scene.mMaterials[ 0 ] = nullptr;
			scene.mNumMaterials = 1;
			scene.mMaterials[ 0 ] = new aiMaterial();

			scene.mMeshes[ 0 ]->mMaterialIndex = 0;

			scene.mRootNode->mMeshes = new unsigned int[ 1 ];
			scene.mRootNode->mMeshes[ 0 ] = 0;
			scene.mRootNode->mNumMeshes = 1;

			aiVector3D* vertices = new aiVector3D[N];
			aiFace* faces = new aiFace[N/3];
			mesh->mVertices = vertices;
			mesh->mFaces = faces;

			aiColor4D* colors = new aiColor4D[N];
			mesh->mColors[0] = colors;

			for(unsigned int i=0; i<N; i++){
				glm::vec4 p = glm::vec4(glm::vec3(rawData[i].p), 1.0);
				p = transform * p;
				vertices[i].x = p.x;
				vertices[i].y = p.y;
				vertices[i].z = p.z;

				glm::vec4 s = glm::unpackUnorm4x8(glm::floatBitsToUint(rawData[i].n.w));
				colors[i] = aiColor4D(s.x, s.y, s.z, s.w);

			}

			for(unsigned int i=0; i<N/3; i++){
				faces[i].mIndices = new unsigned int[3]{3*i+0, 3*i+1, 3*i+2};
				faces[i].mNumIndices = 3;
			}

			std::string fullpath = path + "." + format;

	//			Assimp::DefaultLogger::create(ASSIMP_DEFAULT_LOG_NAME, Assimp::Logger::NORMAL);
	//			Assimp::DefaultLogger::get()->attachStream(Assimp::LogStream::createDefaultStream(aiDefaultLogStream_STDOUT), Assimp::Logger::NORMAL);
			Assimp::Exporter exporter;
			aiReturn ret = exporter.Export(&scene, format, fullpath, aiProcess_JoinIdenticalVertices);

			delete mesh;
			delete[] scene.mMeshes;
			scene.mMeshes = nullptr;

			if(ret == aiReturn_SUCCESS){
				std::cout << "Finished exporting " <<fullpath << std::endl;
			}else if(ret == aiReturn_FAILURE){
				std::cout << "FAILURE" << std::endl;
				std::cout << exporter.GetErrorString() << std::endl;
			}else if(ret == aiReturn_OUTOFMEMORY){
				std::cout << "OUTOFMEMORY" << std::endl;
			}

		}else{
			std::unordered_set<vert, vertHash, vertEqu> myset;

			const auto data = rawData.data();
			std::vector<vec3> vertices;
			std::vector<vec3> normals;
			std::vector<uint> colors;
			std::vector<uint> indices;
			vertices.reserve(N);
			normals.reserve(N);
			colors.reserve(N);
			indices.reserve(N);

			for(unsigned int i=0; i<N; i++){
                glm::vec4 p = glm::vec4(glm::vec3(rawData[i].p), 1.0);
				p = transform * p;
				glm::vec4 n = normalize(transform * glm::vec4(glm::vec3(rawData[i].n), 0.0f));

				vert v = vert{vec3(p), (uint)myset.size()};
				auto myvert = myset.find(v);

				if(myvert == myset.end()){
					vertices.push_back(vec3(p));
					normals.push_back(n);
					colors.push_back(glm::floatBitsToUint(rawData[i].n.w));
					indices.push_back(myset.size());
					myset.insert(v);
				}else{
					indices.push_back(myvert->n);
				}

			}

			uint vertexCount = (uint)myset.size();
			uint indexCount = (uint)indices.size();

			tinyply::PlyFile f;
			f.add_properties_to_element("vertex", { "x", "y", "z" },
					tinyply::Type::FLOAT32, vertexCount, reinterpret_cast<uint8_t*>(vertices.data()), tinyply::Type::INVALID, 0);

			f.add_properties_to_element("vertex", { "nx", "ny", "nz" },
					tinyply::Type::FLOAT32, vertexCount, reinterpret_cast<uint8_t*>(normals.data()), tinyply::Type::INVALID, 0);

			f.add_properties_to_element("vertex", { "red", "green", "blue", "alpha" },
					tinyply::Type::UINT8, vertexCount, reinterpret_cast<uint8_t*>(colors.data()), tinyply::Type::INVALID, 0);

			f.add_properties_to_element("face", { "vertex_indices" },
					tinyply::Type::UINT32, indexCount / 3, reinterpret_cast<uint8_t*>(indices.data()), tinyply::Type::UINT8, 3);


			//use miniply
			std::string fullpath = path + ".ply";

			std::filebuf fb_binary;
			fb_binary.open(fullpath, std::ios::out | std::ios::binary);
			std::ostream outstream_binary(&fb_binary);
			if (outstream_binary.fail()) throw std::runtime_error("failed to open " + fullpath);


			f.write(outstream_binary, true);

			std::cout << "Finished exporting " <<fullpath << std::endl;


		}

	};

}

void ReconstructionVolume::exportMeshToTemp(){
	auto time = std::time(nullptr);
	std::stringstream ss;
	ss << std::put_time(std::localtime(&time), "%Y-%m-%d_%H-%M-%S"); // ISO 8601 without timezone information.
	auto s = ss.str();
	std::replace(s.begin(), s.end(), ':', '-');
	std::string path =  "/tmp/" + ss.str();

	std::function<void()> f = exportMeshTo(path, exportFileFormat);
	f();
}


void ReconstructionVolume::reserveVoxels(SparseGrid& sparseGrid, PrepareCudaData& prepareCudaData) {

	auto& q1 = timers.at(RESERVE_VOXELS).push_back();
	q1.begin();

	const float lod_scale_factor = (1<<(dataManager.imagePyramidLevels-1));

	sparseGrid.init(
			dataManager.getReconstructionVolumeMinCorner(),
			dataManager.getReconstructionVolumeExtent(),
			dataManager.getReconstructionVoxelSize() * 0.001f * lod_scale_factor);
	auto& imageLOD =  dataManager.getCurrentImageLOD();

    RenderingBase::VBO depthVBO = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);

    if(dataManager.useVisualHull()){
        // Start by averaging the visual hull depthmaps into the depthmaps of the current lod
        depthVBO.storeData(nullptr, imageLOD.TotalDepthTiles * DEPTHMAP_TILE_SIZE * sizeof(float), GL_STATIC_DRAW);

        dataManager.prepareSceneUniforms();
        dataManager.prepareDebugBlock();
        initDepthmapsShader.start();
        initDepthmapsShader.loadInt("segmentationPyramidLevel", dataManager.segmentationPyramidLevel);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, depthVBO.getID());
        glDispatchCompute(imageLOD.TotalDepthTiles, 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        initDepthmapsShader.stop();
        dataManager.checkErrors();
    }

	auto& sparseGridData = dataManager.sparseGridData;

	RenderingBase::VBO AtomicsVBO = RenderingBase::VBO(GL_SHADER_STORAGE_BUFFER);
	const ivec4 zeros = ivec4(0);
	const ivec3 groups = divUp(sparseGridData.voxels_per_side, 16);

    const auto callReserveVoxels = [this, groups](const bool AllocateBlocks){
        dataManager.prepareSceneUniforms();
        dataManager.prepareDebugBlock();
        if(dataManager.useVisualHull()){
            reserveVoxelsShader.start();
            reserveVoxelsShader.loadInt("RemoveOutsideFOV", params.getBool("DifferentialRendering#RemoveOutsideFOV"));
            reserveVoxelsShader.loadInt("UnreliableVisualHullMode", params.getBool("DifferentialRendering#UnreliableVisualHullMode"));
            reserveVoxelsShader.loadInt("AllocateBlocks", AllocateBlocks);
            glDispatchCompute(groups.x, groups.y, groups.z);
            glMemoryBarrier(GL_ALL_BARRIER_BITS);
            reserveVoxelsShader.stop();
        }else{
            reserveAllVoxelsShader.start();
            reserveAllVoxelsShader.loadInt("AllocateBlocks", AllocateBlocks);
            glDispatchCompute(groups.x, groups.y, groups.z);
            glMemoryBarrier(GL_ALL_BARRIER_BITS);
            reserveAllVoxelsShader.stop();
        }
        dataManager.checkErrors();
    };

	// step 1: count
	AtomicsVBO.storeData(&zeros, sizeof(ivec4), GL_STATIC_DRAW);
	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, AtomicsVBO.getID());

    callReserveVoxels(false);

	const ivec4 blocks = *(ivec4*)glMapNamedBuffer(AtomicsVBO.getID(), GL_READ_ONLY);
	glUnmapNamedBuffer(AtomicsVBO.getID());

	std::cout <<"Coarse Blocks: " <<blocks.x <<std::endl;
	std::cout <<"Fine Blocks: " <<blocks.y <<std::endl;

	const ivec3 voxels_per_side = dataManager.sparseGridData.voxels_per_side;
	int coarseBlocks = blocks.x;
	int fineBlocks = blocks.y;
	const ivec3 voxelDims = ivec3(ceil(cbrt(fineBlocks))) * 4;

	sparseGrid.allocateOccupancy(voxels_per_side, coarseBlocks, fineBlocks);

	// step 2: allocate
	AtomicsVBO.storeData(&zeros, sizeof(ivec4), GL_STATIC_DRAW);
	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, AtomicsVBO.getID());

    callReserveVoxels(true);

	q1.end();

	dataManager.sparseGridData.initialized = true;

	std::cout <<"Allocating Voxel Atlas: " <<voxelDims.x <<"x" <<voxelDims.y <<"x" <<voxelDims.z <<" | ";
	std::cout <<"Compressed Voxel Occupancy: " <<divUp(voxelDims.x, 4) <<"x" <<divUp(voxelDims.y, 4) <<"x" <<divUp(voxelDims.z, 4) <<" " <<std::endl;

    dataManager.allocateVoxelsTextures(voxelDims);

    sparseGrid.allocateFeatures(true);

	sparseGridData.mlp.init(dataManager.getNbCameras(),
                            dataManager.getMLP_Surface_Features(),
                            dataManager.getMLP_Angular_Features(),
                            dataManager.getOptimizePerCamLatentCode(),
                            dataManager.getIgnoreFresnelTerm());

    if(dataManager.useEnvmap()){

        const vec3 minCorner = dataManager.sparseGridData.minCorner;
        const vec3 extents = dataManager.sparseGridData.volumeExtents;
        const vec3 center = minCorner + extents * 0.5f;

        const float resFactor = params.getFloat("Envmap#ResolutionFactor");
        const ivec3 resolutions = ivec3(vec3(dataManager.sparseGridData.voxels_per_side) * resFactor);
        const vec3 corrected_extents = dataManager.sparseGridData.voxel_size * vec3(resolutions) / resFactor;

        const float overlap_factor = 0.95f;

        dataManager.envmapData = std::make_unique<EnvmapCPU>();
        dataManager.envmapData->init(center,
                                     corrected_extents * 0.5f * overlap_factor,
                                     resolutions,
                                     params.getInt("Envmap#DepthVoxels"),
                                     params.getFloat("Envmap#FarPlane"),
                                     params.getInt("Envmap#SHOrder"));

    }

	dataManager.prepareSceneUniforms();
	dataManager.prepareDebugBlock();

	auto& q2 = timers.at(INIT_VOXELS).push_back();
	q2.begin();

    if(dataManager.useVisualHull()){
	    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, depthVBO.getID());
        fillVoxelsShader.start();
        glDispatchCompute(sparseGridData.blockDescriptorLevel[2]->capacity, 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        fillVoxelsShader.stop();
	    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
    }else{
        fillVoxelsEllipsoidShader.start();
        glDispatchCompute(sparseGridData.blockDescriptorLevel[2]->capacity, 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        fillVoxelsEllipsoidShader.stop();
    }

	dataManager.checkErrors();
	q2.end();

	dataManager.sparseGridData.readSparseGridInfo();

}
