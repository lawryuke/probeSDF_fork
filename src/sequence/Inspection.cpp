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

#include "Inspection.h"

#include <fstream>

#include "../imgui/imgui.h"

#include "../glm/vec2.hpp"
#include "../glm/gtc/packing.hpp"
#include <bitset>
#include <sstream>
#include <inttypes.h>

#define GLT_IMPORTS
#include "../GLText/gltext.h"

#include "glsl_type_set.h"

std::string type_to_str(int type){
	if(type_set.contains(type)){
		return type_set.find(type)->second;
	}
	std::stringstream stream;
	stream <<"0x" << std::hex << type;
	return stream.str();
}

std::string printUniform(GLint program, GLint location, int type, void* data){
	std::stringstream stream;
	switch(type){
		case GL_FLOAT:
		{
			float v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformfv(program, location, &v);
			}
			stream <<v;
			break;
		}
		case GL_FLOAT_VEC2:
		{
			glm::vec2 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformfv(program, location, &v.x);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_FLOAT_VEC3:
		{
			glm::vec3 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformfv(program, location, &v.x);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_FLOAT_VEC4:
		{
			glm::vec4 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformfv(program, location, &v.x);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_INT:
		{
			int v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformiv(program, location, &v);
			}
			stream <<v;
			break;
		}
		case GL_INT_VEC2:
		{
			glm::ivec2 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformiv(program, location, &v.x);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_INT_VEC3:
		{
			glm::ivec3 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformiv(program, location, &v.x);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_INT_VEC4:
		{
			glm::ivec4 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformiv(program, location, &v.x);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_UNSIGNED_INT:
		{
			GLuint v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformuiv(program, location, &v);
			}
			stream <<v;
			break;
		}
		case GL_UNSIGNED_INT_VEC2:
		{
			glm::uvec2 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformuiv(program, location, &v.x);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_UNSIGNED_INT_VEC3:
		{
			glm::uvec3 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformuiv(program, location, &v.x);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_UNSIGNED_INT_VEC4:
		{
			glm::uvec4 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformuiv(program, location, &v.x);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_FLOAT_MAT4:
		{
			glm::mat4 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformfv(program, location, &v[0][0]);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_UNSIGNED_INT64_VEC2_NV:
		{
			glm::u64vec2 v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformui64vNV(program, location, &v.x);
			}
			stream <<glm::to_string(v);
			break;
		}
		case GL_UNSIGNED_INT64_NV:
		{
			uint64_t v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformui64vNV(program, location, &v);
			}
			stream <<v;
			break;
		}
		case GL_INT64_NV:
		{
			int64_t v;
			if(data){
				memcpy(&v, data, sizeof(v));
			}else{
				glGetUniformi64vNV(program, location, &v);
			}
			stream <<v;
			break;
		}
		default:
			stream <<"not supported";
	}
	return stream.str();
}

Inspection::Inspection() {

	shader.init_uniforms({"transform", "layer", "dataBand",
		"handle", "type", "multiplier", "mousePos", "squaredGrads", "ViewMatrix", "selectedCam"});
    envmap_shader.init_uniforms({"transform", "face", "layer", "shCoeff", "type", "handle", "multiplier", "mousePos"});

	buffer.storeData(nullptr, sizeof(glm::vec4), GL_STATIC_DRAW);

//	raySampleShader.init_uniforms({"projectionView", "depth", "PROJECTION_TYPE",
//	 	 	 	 	 "canvas_transform", "selectedCamIndex", "RemoveDistortion", "selectedTile"});
}

Inspection::~Inspection() {
}

ImGuiTableFlags table_flags =
		ImGuiTableFlags_ScrollY |
		ImGuiTableFlags_RowBg |
		ImGuiTableFlags_BordersOuter |
		ImGuiTableFlags_BordersV |
		ImGuiTableFlags_Resizable |
		ImGuiTableFlags_Hideable |
		ImGuiTableFlags_SizingFixedFit;

template<typename T>
void makeTable(const char* table, const std::vector<const char*>& columns,
		const BindlessBuffer<T>& vbo,
		int64_t N,
		std::function<void(void*, int, int)> printField){
	const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;

	int nElems = N == -1 ? (int)vbo.getSize() : N;
	if(nElems == 0 || vbo.getSize() == 0){
		ImGui::Text("Not allocated");
	}else{
		ImGui::Text("%d elements", nElems);

		static int firstElement = 0;
		ImGui::PushButtonRepeat(true);
		if (ImGui::ArrowButton("##left", ImGuiDir_Left))firstElement -= 100;
		ImGui::SameLine(0.0f, spacing);
		if (ImGui::ArrowButton("##right", ImGuiDir_Right))firstElement += 100;
		ImGui::PopButtonRepeat();
		ImGui::SameLine();
		ImGui::SliderInt("Element", &firstElement, 0, nElems-1);
		firstElement = std::max(0, std::min(firstElement, nElems-1));

		void* ptr = (void*)glMapNamedBuffer(vbo.getID(), GL_READ_ONLY);


	    const float TEXT_BASE_HEIGHT = ImGui::GetTextLineHeightWithSpacing();
        ImVec2 outer_size = ImVec2(0.0f, TEXT_BASE_HEIGHT * 17);
		if (ImGui::BeginTable(table, 1+(int)columns.size(), table_flags, outer_size)){
            ImGui::TableSetupScrollFreeze(0, 1); // Make top row always visible
            ImGui::TableSetupColumn("index", ImGuiTableColumnFlags_None);
			for(int i=0; i<(int)columns.size(); i++){
	            ImGui::TableSetupColumn(columns.at(i), ImGuiTableColumnFlags_None);
			}
            ImGui::TableHeadersRow();

            ImGuiListClipper clipper;
			clipper.Begin(100);
			while (clipper.Step())
			{
				for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; row++)
				{
					ImGui::TableNextRow();
					if(firstElement+row < nElems){
						ImGui::TableSetColumnIndex(0);
						ImGui::Text("%d", firstElement+row);
						for(int i=0; i<(int)columns.size(); i++){
							ImGui::TableSetColumnIndex(1+i);
							printField(ptr, firstElement+row, i);
						}
					}
				}
			}

			ImGui::EndTable();
		}

		glUnmapNamedBuffer(vbo.getID());

	}
}

void makeTable2(const char* table, const std::vector<const char*>& columns,
		const int vboID,
		int nElems,
		std::function<void(void*, int, int)> printField){
	const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;

	if(nElems == 0){
		ImGui::Text("Not allocated");
	}else{
		ImGui::Text("%d elements", nElems);

		static int firstElement = 0;
		ImGui::PushButtonRepeat(true);
		if (ImGui::ArrowButton("##left", ImGuiDir_Left))firstElement -= 100;
		ImGui::SameLine(0.0f, spacing);
		if (ImGui::ArrowButton("##right", ImGuiDir_Right))firstElement += 100;
		ImGui::PopButtonRepeat();
		ImGui::SameLine();
		ImGui::SliderInt("Element", &firstElement, 0, nElems-1);
		firstElement = std::max(0, std::min(firstElement, nElems-1));

		void* ptr = (void*)glMapNamedBuffer(vboID, GL_READ_ONLY);


	    const float TEXT_BASE_HEIGHT = ImGui::GetTextLineHeightWithSpacing();
        ImVec2 outer_size = ImVec2(0.0f, TEXT_BASE_HEIGHT * 17);
		if (ImGui::BeginTable(table, 1+(int)columns.size(), table_flags, outer_size)){
            ImGui::TableSetupScrollFreeze(0, 1); // Make top row always visible
            ImGui::TableSetupColumn("index", ImGuiTableColumnFlags_None);
			for(int i=0; i<(int)columns.size(); i++){
	            ImGui::TableSetupColumn(columns.at(i), ImGuiTableColumnFlags_None);
			}
            ImGui::TableHeadersRow();

            ImGuiListClipper clipper;
			clipper.Begin(100);
			while (clipper.Step())
			{
				for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; row++)
				{
					ImGui::TableNextRow();
					if(firstElement+row < nElems){
						ImGui::TableSetColumnIndex(0);
						ImGui::Text("%d", firstElement+row);
						for(int i=0; i<(int)columns.size(); i++){
							ImGui::TableSetColumnIndex(1+i);
							printField(ptr, firstElement+row, i);
						}
					}
				}
			}

			ImGui::EndTable();
		}

		glUnmapNamedBuffer(vboID);

	}
}

void makeTable3(const char* table, const std::vector<const char*>& columns,
		void* ptr,
		int rows,
		std::function<void(void*, int, int)> printField){
	static int firstElement = 0;
	firstElement = std::max(0, std::min(firstElement, rows-1));


	const float TEXT_BASE_HEIGHT = ImGui::GetTextLineHeightWithSpacing();
	ImVec2 outer_size = ImVec2(0.0f, TEXT_BASE_HEIGHT * 17);
	if (ImGui::BeginTable(table, 1+(int)columns.size(), table_flags, outer_size)){
		ImGui::TableSetupScrollFreeze(0, 1); // Make top row always visible
		ImGui::TableSetupColumn("index", ImGuiTableColumnFlags_None);
		for(int i=0; i<(int)columns.size(); i++){
			ImGui::TableSetupColumn(columns.at(i), ImGuiTableColumnFlags_None);
		}
		ImGui::TableHeadersRow();

		ImGuiListClipper clipper;
		clipper.Begin(rows);
		while (clipper.Step())
		{
			for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; row++)
			{
				ImGui::TableNextRow();
				if(firstElement+row < rows){
					ImGui::TableSetColumnIndex(0);
					ImGui::Text("%d", firstElement+row);
					for(int i=0; i<(int)columns.size(); i++){
						ImGui::TableSetColumnIndex(1+i);
						printField(ptr, firstElement+row, i);
					}
				}
			}
		}

		ImGui::EndTable();
	}

}

void Inspection::updateGUI(DataManager& dataManager) {


	const char * texModes[] = {
			"NONE",
			"VISUAL_HULL_OCCUPANCY_2D",
			"VISUAL_HULL_COMPRESSED_OCCUPANCY_2D",
			"TILE_OCCUPANCY_2D",
			"VOXELS_TSDF",
            "VOXELS_CURRENT_COLOR",
			"COARSE_OCCUPANCY",
			"FINE_OCCUPANCY",
			"OCTREE_COARSE_AND_FINE_OCCUPANCY",
			"MLP_A",
			"MLP_B",
            "MLP_C",
            "ENVMAP"
	};
	ImGui::Combo("Texture", (int*)&selection, texModes, TexSelection::TEX_SELECTION_COUNT, TexSelection::TEX_SELECTION_COUNT);

	if(selection != TexSelection::NONE){
		ImGui::SliderFloat("Render size", &renderWidth, 0.0f, 1.0f);
	}

	ImGui::SliderFloat("Multiplier", &multiplier, 0.0f, 10.0f);
	selectedHandle = 0;

	auto& imgLod = dataManager.imageLODs.at(dataManager.getSelectedLOD());

	auto& grid = dataManager.sparseGridData;

	static int lod = 0;
	switch(selection){
	case TexSelection::NONE:
		break;
	case TexSelection::VISUAL_HULL_OCCUPANCY_2D:
	{
		ImGui::SliderInt("Camera", &layer, 0, dataManager.getNbCameras()-1);

		if(!dataManager.visualHullBuffers.occupancy.at(layer)){
			ImGui::Text("Not allocated");
			selectedHandle = 0;
		}else{
			RenderingBase::Texture2D& tex = *dataManager.visualHullBuffers.occupancy.at(layer);
			ImGui::Text("Dims: %d x %d", tex.getWidth(), tex.getHeight());
			ImGui::Text("Handles %" PRIu64 " | %" PRIu64, tex.getTextureHandle(), tex.getImageHandle());
			selectedHandle = tex.getImageHandle();
			textureSize = glm::ivec2(tex.getWidth(), tex.getHeight());
		}
	}
		break;
	case TexSelection::VISUAL_HULL_COMPRESSED_OCCUPANCY_2D:
	{
		ImGui::SliderInt("Camera", &layer, 0, dataManager.getNbCameras()-1);

		if(!dataManager.visualHullBuffers.compressed_occupancy.at(layer)){
			ImGui::Text("Not allocated");
			selectedHandle = 0;
		}else{
			RenderingBase::Texture2D& tex = *dataManager.visualHullBuffers.compressed_occupancy.at(layer);
			ImGui::Text("Dims: %d x %d", tex.getWidth(), tex.getHeight());
			ImGui::Text("Handles %" PRIu64 " | %" PRIu64, tex.getTextureHandle(), tex.getImageHandle());
			selectedHandle = tex.getImageHandle();
			textureSize = glm::ivec2(tex.getWidth(), tex.getHeight());
		}
	}
		break;
	case TexSelection::TILE_OCCUPANCY_2D:
	{
		const int nbCameras = dataManager.getNbCameras();
		if(nbCameras == 0){
			ImGui::Text("Not allocated");
			selectedHandle = 0;
		}else{
			layer = clamp(layer, 0, nbCameras-1);
			ImGui::SliderInt("Camera", &layer, 0, nbCameras-1);
			auto& occupancy = imgLod.cameras.at(layer).occupancy;
			if(!occupancy){
				ImGui::Text("Not allocated");
				selectedHandle = 0;
			}else{
				RenderingBase::Texture2D& tex = *occupancy;
				ImGui::Text("Dims: %d x %d", tex.getWidth(), tex.getHeight());
				ImGui::Text("Handles %" PRIu64 " | %" PRIu64, tex.getTextureHandle(), tex.getImageHandle());
				selectedHandle = tex.getImageHandle();
				textureSize = glm::ivec2(tex.getWidth(), tex.getHeight());
			}
		}
	}
		break;
        case TexSelection::VOXELS_TSDF:
        {
            if(!grid.tsdf){
                ImGui::Text("Not allocated");
            }else{
                auto& tex = *grid.tsdf;
                ImGui::SliderInt("layer", &layer, 0, tex.getDepth()-1);
                ImGui::Text("Dims: %d x %d x %d", tex.getWidth(), tex.getHeight(), tex.getDepth());
                ImGui::Text("Handles %" PRIu64 " | %" PRIu64, tex.getTextureHandle(), tex.getImageHandle());
                textureSize = glm::ivec2(tex.getWidth(), tex.getHeight());
            }
        }
            break;
        case TexSelection::VOXELS_CURRENT_COLOR:
        {
            if(!grid.voxels_colors){
                ImGui::Text("Not allocated");
            }else{
                auto& tex = *grid.voxels_colors;
                ImGui::SliderInt("layer", &layer, 0, tex.getDepth()-1);
                ImGui::Text("Dims: %d x %d x %d", tex.getWidth(), tex.getHeight(), tex.getDepth());
                ImGui::Text("Handles %" PRIu64 " | %" PRIu64, tex.getTextureHandle(), tex.getImageHandle());
                textureSize = glm::ivec2(tex.getWidth(), tex.getHeight());
            }
        }
            break;
	case TexSelection::COARSE_OCCUPANCY:
	{
		if(!grid.blockDescriptorLevel[0]->occupancy){
			ImGui::Text("Not allocated");
			selectedHandle = 0;
		}else{
			Texture3D& tex = *grid.blockDescriptorLevel[0]->occupancy;
			ImGui::Text("Dims: %d x %d x %d", tex.getWidth(), tex.getHeight(), tex.getDepth());
			ImGui::Text("Handles %" PRIu64 " | %" PRIu64, tex.getTextureHandle(), tex.getImageHandle());
			ImGui::SliderInt("layer", &layer, 0, tex.getDepth()-1);
			textureSize = glm::ivec2(tex.getWidth(), tex.getHeight());
		}
	}
		break;
	case TexSelection::FINE_OCCUPANCY:
	{
		if(!grid.blockDescriptorLevel[1]->occupancy){
			ImGui::Text("Not allocated");
			selectedHandle = 0;
		}else{
			Texture3D& tex = *grid.blockDescriptorLevel[1]->occupancy;
			ImGui::Text("Dims: %d x %d x %d", tex.getWidth(), tex.getHeight(), tex.getDepth());
			ImGui::Text("Handles %" PRIu64 " | %" PRIu64, tex.getTextureHandle(), tex.getImageHandle());
			ImGui::SliderInt("layer", &layer, 0, tex.getDepth()-1);
			textureSize = glm::ivec2(tex.getWidth(), tex.getHeight());
		}
	}
		break;
	case TexSelection::OCTREE_COARSE_AND_FINE_OCCUPANCY:
	{
		if(!grid.blockDescriptorLevel[0]->occupancy || !grid.blockDescriptorLevel[1]->occupancy){
			ImGui::Text("Not allocated");
			selectedHandle = 0;
		}else{
			Texture3D& tex = *grid.blockDescriptorLevel[0]->occupancy;
			Texture3D& tex2 = *grid.blockDescriptorLevel[1]->occupancy;
			const int K = 2;
			ImGui::SliderInt("layer", &layer, 0, tex.getDepth()*(1<<K)-1);
			textureSize = glm::ivec2(tex.getWidth()*(1<<K), tex.getHeight()*(1<<K));
		}
	}
		break;
	case TexSelection::MLP_A:
	case TexSelection::MLP_B:
    case TexSelection::MLP_C:
    {

		const ivec2 sizeA = ivec2(MLP_Input_size, NEURONS);
		const ivec2 sizeB = ivec2(NEURONS, NEURONS);
        const ivec2 sizeC = ivec2(NEURONS, MLP_Output_size);
		if(selection == TexSelection::MLP_A){
			textureSize = sizeA;
		}else if(selection == TexSelection::MLP_B){
			textureSize = sizeB;
		}else if(selection == TexSelection::MLP_C){
			textureSize = sizeC;
        }

		if(ImGui::RadioButton("Values", layer==0))layer=0;
		ImGui::SameLine();
		if(ImGui::RadioButton("Adam1", layer==1))layer=1;
		ImGui::SameLine();
		if(ImGui::RadioButton("Adam2", layer==2))layer=2;
		ImGui::SameLine();
		if(ImGui::RadioButton("Grads", layer==3))layer=3;

		layer = min(layer, 3);

    }
		break;
    case TexSelection::ENVMAP:
    {
        const char * texModes[] = {
                "OPACITY",
                "OPACITY_ADAM",
                "OPACITY_ADAM_G1",
                "OPACITY_ADAM_G2",
                "OPACITY_GRADS",
                "FEATURES",
                "FEATURES_ADAM",
                "FEATURES_ADAM_G1",
                "FEATURES_ADAM_G2",
                "FEATURES_GRADS",
                "PREDICTIONS",
                "PREDICTIONS_GRADS",
                "OCCUPANCY",
                "VISIBILITY",
                "MLP_COEFFS",
                "MLP_COEFFS_ADAM",
                "MLP_COEFFS_ADAM_G1",
                "MLP_COEFFS_ADAM_G2",
                "MLP_COEFFS_GRADS"
        };
        ImGui::Combo("Type", (int*)&envmapSelectionType, texModes, 19, 19);
        if(envmapSelectionType <= 13){
            ImGui::SliderInt("Face", &envmapFace, 0, 5);
            const ivec4 dims = ivec4(dataManager.envmapData->frustum_voxel_res[envmapFace]);
            const ivec4 dims_fine = ivec4(dataManager.envmapData->frustum_fine_res[envmapFace]);
            const ivec4 dims_coarse = ivec4(dataManager.envmapData->frustum_coarse_res[envmapFace]);
            const int sh_order = dataManager.envmapData->SH_Order;
            ImGui::SliderInt("Layer", &envmapLayer, 0, dims.z-1);
            ImGui::SliderInt("SHCoeff", &envmapSHCoeff, 0, sh_order*sh_order-1);
            ImGui::Text("Size: [%d x %d] | [%d x %d] | [%d x %d]", dims.x, dims.y, dims_fine.x, dims_fine.y, dims_coarse.x, dims_coarse.y);
            textureSize = ivec2(dims);
        }else{
            textureSize = ivec2(50, 16);
        }

    }
        break;
	}

	const char * buffModes[] = {
			"NO_BUFFER",
			"VISUAL_HULL_TILE_DESCRIPTORS",
			"VISUAL_HULL_DEPTH",
			"BORDER_PIXELS",
			"BVH_NODES",
			"SEGMENTS",
			"TILE2D_DESCRIPTORS",
			"TILES_2D",
			"FINE_BLOCKS_DESCRIPTORS",
			"FINE_BLOCKS_FREE_STACK",
			"VOXEL_BLOCKS_DESCRIPTORS",
			"VOXEL_BLOCKS_FREE_STACK",
			"VOXELS_TO_CHANGE"
	};

	ImGui::Combo("Buffer", (int*)&buffSelection, buffModes, BufferSelection::COUNT, BufferSelection::COUNT);

	auto& imageLOD = dataManager.imageLODs[dataManager.getSelectedLOD()];
	switch(buffSelection){
	case BufferSelection::NO_BUFFER:
		break;
		case BufferSelection::VISUAL_HULL_TILE_DESCRIPTORS:
			{
				const BindlessBuffer<TileDescriptor2D>& buff = dataManager.visualHullBuffers.tileDescriptors2D;
				makeTable("visualHullBuffer.tileDescriptors2D",
					{"tileCoords", "foregroundPixelCount", "camIndex"}, buff, -1,
					[](void* ptr, int n, int i){
					TileDescriptor2D d = ((TileDescriptor2D*)ptr)[n];
						if(i==0)ImGui::Text("%d %d", d.tileCoords.x, d.tileCoords.y);
						if(i==1)ImGui::Text("%d", d.foregroundPixelCount);
						if(i==2)ImGui::Text("%d", d.camIndex);
					});
			}
			break;
		case BufferSelection::VISUAL_HULL_DEPTH:
			{
				const BindlessBuffer<float>& buff = dataManager.visualHullBuffers.tiles_depth2D;
				makeTable("visualHullBuffer.tiles_depth2D",
					{"depth"}, buff, -1,
					[](void* ptr, int n, int i){
					float d = ((float*)ptr)[n];
						if(i==0)ImGui::Text("%f", d);
					});
			}
			break;
		case BufferSelection::BORDER_PIXELS:
			{
				const BindlessBuffer<BorderPoint>& buff = dataManager.visualHullBuffers.borderPixels;
				makeTable("visualHullBuffer.borderPixels",
					{"uv", "viewpoint", "type"}, buff, -1,
					[](void* ptr, int n, int i){
					BorderPoint d = ((BorderPoint*)ptr)[n];
						if(i==0)ImGui::Text("%f %f", d.uv_viewpoint_type.x, d.uv_viewpoint_type.y);
						if(i==1)ImGui::Text("%f", d.uv_viewpoint_type.z);
						if(i==2)ImGui::Text("%f", d.uv_viewpoint_type.w);
					});
			}
			break;
		case BufferSelection::BVH_NODES:
			{
				const BindlessBuffer<BVHNode>& buff = dataManager.visualHullBuffers.bvhNodes;
				makeTable("visualHullBuffer.borderPixels",
					{"minCorner", "maxCorner", "childL", "childR", "parent", "handle"}, buff, -1,
					[](void* ptr, int n, int i){
					BVHNode d = ((BVHNode*)ptr)[n];
						if(i==0)ImGui::Text("%f %f", d.bounds.minCorner.x, d.bounds.minCorner.y);
						if(i==1)ImGui::Text("%d", d.childL);
						if(i==2)ImGui::Text("%d", d.childR);
						if(i==3)ImGui::Text("%d", d.parent);
						if(i==4)ImGui::Text("%d", d.handle);
					});
			}
			break;
		case BufferSelection::SEGMENTS:
			{
				const BindlessBuffer<segment>& buff = dataManager.visualHullBuffers.segments;
				makeTable("visualHullBuffer.borderPixels",
					{"A", "B"}, buff, -1,
					[](void* ptr, int n, int i){
					segment d = ((segment*)ptr)[n];
						if(i==0)ImGui::Text("%f %f", d.a.x, d.a.y);
						if(i==1)ImGui::Text("%f %f", d.b.x, d.b.y);
					});
			}
			break;
	case BufferSelection::TILE2D_DESCRIPTORS:
		{
			const BindlessBuffer<TileDescriptor2D>& buff = imageLOD.tileDescriptors2D;
			makeTable("imageLOD.tileDescriptors2D",
				{"tileCoords", "foregroundPixelCount", "camIndex"}, buff, imageLOD.TotalDepthTiles,
				[](void* ptr, int n, int i){
					TileDescriptor2D d = ((TileDescriptor2D*)ptr)[n];
					if(i==0)ImGui::Text("%d %d", d.tileCoords.x, d.tileCoords.y);
					if(i==1)ImGui::Text("%d", d.foregroundPixelCount);
					if(i==2)ImGui::Text("%d", d.camIndex);
				});
		}
		break;
	case BufferSelection::TILES_2D:
		{
			const BindlessBuffer<f16vec4>& buff = imageLOD.tiles2D;
			makeTable("imageLOD.tiles2D",
				{"rgba"}, buff, -1,
				[](void* ptr, int n, int i){
				vec4 d = (vec4)((f16vec4*)ptr)[n];
					if(i==0)ImGui::Text("%f %f %f %f", d.x, d.y, d.z, d.w);
				});
		}
		break;
	case BufferSelection::FINE_BLOCKS_DESCRIPTORS:
		{
			const BindlessBuffer<BlockDescriptor>& buff = grid.blockDescriptorLevel[1]->blocks;
			makeTable("fine block descriptors",
				{"globalCoords", "allocated"}, buff, -1,
				[](void* ptr, int n, int i){
				BlockDescriptor d = ((BlockDescriptor*)ptr)[n];
				if(i==0)ImGui::Text("%d %d %d", d.globalCoords.x, d.globalCoords.y, d.globalCoords.z);
				if(i==1)ImGui::Text("%d", d.allocated);
				});
		}
		break;
	case BufferSelection::FINE_BLOCKS_FREE_STACK:
		{
			const BindlessBuffer<int>& buff = grid.blockDescriptorLevel[1]->free_blocks_array;
			makeTable("fine block free stack",
				{"index"}, buff, -1,
				[](void* ptr, int n, int i){
				int d = ((int*)ptr)[n];
				if(i==0)ImGui::Text("%d", d);
				});
		}
		break;
	case BufferSelection::VOXEL_BLOCKS_DESCRIPTORS:
		{
			const BindlessBuffer<BlockDescriptor>& buff = grid.blockDescriptorLevel[2]->blocks;
			makeTable("fine block descriptors",
				{"globalCoords", "allocated"}, buff, -1,
				[](void* ptr, int n, int i){
				BlockDescriptor d = ((BlockDescriptor*)ptr)[n];
				if(i==0)ImGui::Text("%d %d %d", d.globalCoords.x, d.globalCoords.y, d.globalCoords.z);
				if(i==1)ImGui::Text("%d", d.allocated);
				});
		}
		break;
	case BufferSelection::VOXEL_BLOCKS_FREE_STACK:
		{
			const BindlessBuffer<int>& buff = grid.blockDescriptorLevel[2]->free_blocks_array;
			makeTable("fine block free stack",
				{"index"}, buff, -1,
				[](void* ptr, int n, int i){
				int d = ((int*)ptr)[n];
				if(i==0)ImGui::Text("%d", d);
				});
		}
		break;
	case BufferSelection::VOXELS_TO_CHANGE:
		{
			const BindlessBuffer<ivec4>& buff = dataManager.sparseGridData.voxels_to_change;
			makeTable2("voxels to change (allocate or delete)",
				{"gridCoord", "tsdf"}, buff.getID(), (int)(buff.getDataSize() / sizeof(ivec4)),
				[](void* ptr, int n, int i){
				ivec4 d = ((ivec4*)ptr)[n];
				if(i==0)ImGui::Text("%d %d %d", d.x, d.y, d.z);
				if(i==1)ImGui::Text("%f", intBitsToFloat(d.w));
				});
		}
		break;
	}

	const auto& map = RenderingBase::ShaderLoader::instance->getAllShaders();

	typedef std::vector<std::pair<std::string, RenderingBase::Shader*>> vec;
	vec shaders;
	shaders.assign(map.begin(), map.end());
	std::sort(shaders.begin(), shaders.end());

	ImGui::Combo("Shaders", &selectedShader,
			[](void* data, int n, const char** s){
				if(n == 0){
					*s = "NONE";
				}else{
					*s = ((vec*)data)->at(n-1).first.c_str();
				}
				return true;
			},
			&shaders,
			map.size()+1,
			10);

	if(selectedShader > 0){
		RenderingBase::Shader& s = *shaders.at(selectedShader-1).second;


		bool doIt = false;
		doIt |= ImGui::Button("View binary");
		ImGui::SameLine();
		static bool lineNumbers = false;
		doIt |= ImGui::Checkbox("Line numbers", &lineNumbers);

		if(doIt){
			const size_t MAX_SIZE = 1<<24;
			prog_binary = std::vector<char>(MAX_SIZE);
			GLenum format;
			GLint length;
			glGetProgramBinary(s.getProgramID(), MAX_SIZE, &length, &format, prog_binary.data());
//			std::ofstream binaryfile("programBin.txt");
//			binaryfile.write(binary, length);
//			delete[] binary;

			const char* prefix = "!!NV";
			const char* suffix = "END\n";

			const auto find = [](const std::vector<char>& v, const char* s, int start, int length){
				int s_length = strlen(s);
				for(int i=start; i+s_length < length; i++){
					for(int j=0; j<s_length; j++){
						if(v.at(i+j) != s[j]){
							break;
						}else if(j+1 == s_length){
							return i;
						}
					}
				}
				return -1;
			};

			std::vector<char> cleaned_output;

			int part = 0;
			for(int i=0; i<length; i++){

				int start = find(prog_binary, prefix, i, length);

				if(start == -1){//not found
					break;
				}
				int stop = find(prog_binary, suffix, start, length);
				if(stop == -1){//not found
					break;
				}
				stop += strlen(suffix);

				std::string header = "###### PART n° " + std::to_string(part++) + "\n";
				cleaned_output.insert(cleaned_output.end(), header.begin(), header.end());
				cleaned_output.insert(cleaned_output.end(), prog_binary.begin() + start, prog_binary.begin() + stop);
				cleaned_output.push_back('\n');
				cleaned_output.push_back('\n');
				i = stop;
			}
			cleaned_output.push_back('\0');

			std::vector<std::string> all_lines;
			std::stringstream ss(std::string(cleaned_output.begin(), cleaned_output.end()));
			std::string line;
			while (std::getline(ss, line)) {
				all_lines.push_back(line);
			}

			prog_binary.clear();
			int l = 0;
			int indentations = 0;
			for(std::string line : all_lines){

				bool moreIdents = line.starts_with("IF") || line.starts_with("REP");
				bool lessIdents = line.starts_with("ENDIF") || line.starts_with("ENDREP");
				bool isElse = line.starts_with("ELSE");

				indentations -= lessIdents;

				line = std::string(indentations-isElse, '\t') + line;
				if(lineNumbers){
					line = std::to_string(l++) + ": " + line;
				}
				prog_binary.insert(prog_binary.end(), line.begin(), line.end());
				prog_binary.push_back('\n');

				indentations += moreIdents;

			}
		}

		if(prog_binary.size() > 0){
			if(ImGui::Button("Close")){
				prog_binary = std::vector<char>();
			}else{
				ImGui::InputTextMultiline("##source", prog_binary.data(), prog_binary.capacity(), ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() * 16), ImGuiInputTextFlags_AllowTabInput);
			}
		}


		GLint numUniforms = 0;
		glGetProgramInterfaceiv(s.getProgramID(), GL_UNIFORM, GL_ACTIVE_RESOURCES, &numUniforms);

		if(numUniforms == 0){
			ImGui::Text("No uniforms");
		}else{
			GLint prog = s.getProgramID();

			if(ImGui::TreeNodeEx("uniforms", ImGuiTreeNodeFlags_None, "%d uniforms in total", numUniforms)){
				for(int i = 0; i < numUniforms; i++) {
					GLint values[4];
					const GLenum properties[4] = {GL_BLOCK_INDEX, GL_TYPE, GL_NAME_LENGTH, GL_LOCATION};
					glGetProgramResourceiv(prog, GL_UNIFORM, i, 4, properties, 4, NULL, values);

					// Skip any uniforms that are in a block.
					if(values[0] != -1)
						continue;

					// Get the name. Must use a std::vector rather than a std::string for C++03 standards issues.
					// C++11 would let you use a std::string directly.
					std::vector<char> nameData(values[2]);
					glGetProgramResourceName(prog, GL_UNIFORM, i, nameData.size(), NULL, &nameData[0]);
					std::string name(nameData.begin(), nameData.end() - 1);

					std::string v = printUniform(prog, values[3], values[1], nullptr);
					ImGui::Text("%d %s %s %s", values[3], type_to_str(values[1]).c_str(), name.c_str(), v.c_str());
				}
				ImGui::TreePop();
			}

			GLint numBlocks = 0;
			glGetProgramInterfaceiv(prog, GL_UNIFORM_BLOCK, GL_ACTIVE_RESOURCES, &numBlocks);
			const GLenum blockProperties[2] = {GL_NUM_ACTIVE_VARIABLES, GL_BUFFER_BINDING};
			const GLenum activeUnifProp[1] = {GL_ACTIVE_VARIABLES};
			const GLenum unifProperties[5] = {GL_NAME_LENGTH, GL_TYPE, GL_OFFSET, GL_ARRAY_STRIDE, GL_ARRAY_SIZE};

			if(ImGui::TreeNodeEx("uniform blocks", ImGuiTreeNodeFlags_None, "%d uniform blocks", numBlocks)){
				for(int blockIx = 0; blockIx < numBlocks; ++blockIx) {
					GLint blockValues[2];
					glGetProgramResourceiv(prog, GL_UNIFORM_BLOCK, blockIx, 2, blockProperties, 2, NULL, &blockValues[0]);

					ImGui::PushID(blockValues[1]);
					if(ImGui::TreeNodeEx("uniform block", ImGuiTreeNodeFlags_None, "uniform block %d", blockValues[1])){


						GLint buff;
						glGetIntegeri_v(GL_UNIFORM_BUFFER_BINDING, blockValues[1], &buff);

						char* data = nullptr;
						if(!buff){
							ImGui::Text("No buffer bound");
						}else{
							data = (char*)glMapNamedBuffer(buff, GL_READ_ONLY);
						}
						ImGui::Text("%d active variables", blockValues[0]);
						if(!blockValues[0])
							continue;

						std::vector<GLint> blockUnifs(blockValues[0]);
						glGetProgramResourceiv(prog, GL_UNIFORM_BLOCK, blockIx, 1, activeUnifProp, blockValues[0], NULL, &blockUnifs[0]);

						std::vector<std::array<GLint, 6>> all_values;
						all_values.reserve(blockValues[0]);
						for(int i=0; i<blockValues[0]; i++){
							std::array<GLint, 6> values;
							glGetProgramResourceiv(prog, GL_UNIFORM, blockUnifs[i], 5, unifProperties, 5, NULL, &values[0]);
							values[5] = blockUnifs[i];
							all_values.push_back(values);
						}
						std::sort(all_values.begin(), all_values.end(), [](const auto& a, const auto& b){
							return a[2] < b[2];
						});

						makeTable3("uniform buffer", {"type", "name", "offset", "stride", "array size", "value"},
								data,
								blockValues[0],
								[&](void* ptr, int n, int col){
									std::array<GLint, 6> values = all_values[n];
									if(col == 0) ImGui::Text("%s", type_to_str(values[1]).c_str());
									if(col == 1) {
										std::vector<char> nameData(values[0]);
										glGetProgramResourceName(prog, GL_UNIFORM, values[5], (int)nameData.size(), nullptr, &nameData[0]);
										std::string name = std::string(nameData.begin(), nameData.end() - 1);
										ImGui::Text("%s", name.c_str());
									}
									if(col == 2) ImGui::Text("%d", values[2]);
									if(col == 3) ImGui::Text("%d", values[3]);
									if(col == 4) ImGui::Text("%d", values[4]);
									if(col == 5) {
										std::string v = data ? printUniform(prog, 0, values[1], data + values[2]) : "";
										ImGui::Text("%s", v.c_str());
									}
							});

						if(buff){
							glUnmapNamedBuffer(buff);
						}

						ImGui::TreePop();
					}
					ImGui::PopID();
				}
				ImGui::TreePop();
			}
		}

	}

//	jacobianGUI(sparseGrid, differentialRendering);

	if(selection != TexSelection::NONE){
		ImGui::Text("Mouse: %d %d", mousePos.x, mousePos.y);
		ImGui::Text("Data: %f %f %f %f", pixel_data.x, pixel_data.y, pixel_data.z, pixel_data.w);
		ImGui::Text("Data: %i %i %i %i",
				floatBitsToInt(pixel_data.x),
				floatBitsToInt(pixel_data.y),
				floatBitsToInt(pixel_data.z),
				floatBitsToInt(pixel_data.w));
	}

}

void Inspection::render(DataManager& dataManager, const RenderingBase::Camera& camera, const int selectedCam) {
	if(selection == TexSelection::NONE){
		return;
	}

	glm::ivec2 window = glm::ivec2(camera.getWindowSize());
	float w = window.x * renderWidth;
	float h = (float)textureSize.y / textureSize.x * w;

//    float h = window.y * renderWidth;
//    float w = (float)textureSize.x / textureSize.y * h;

	mousePos = glm::vec2(camera.getMouseCoords().x - window.x + w,
                         window.y - camera.getMouseCoords().y) / glm::vec2(w, h) * glm::vec2(textureSize);

	pixel_data = *(glm::vec4*)glMapNamedBuffer(buffer.getID(), GL_READ_ONLY);
	glUnmapNamedBuffer(buffer.getID());


	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	gltViewport(0, 0, window.x, window.y);
	GLTtext *text = gltCreateText();
	gltBeginDraw();
	std::stringstream ss;
	ss <<"Mouse: " <<mousePos.x <<" " <<mousePos.y <<"\n";
	ss  <<floatBitsToInt(pixel_data.x) <<" "
		<<floatBitsToInt(pixel_data.y) <<" "
		<<floatBitsToInt(pixel_data.z) <<" "
		<<floatBitsToInt(pixel_data.w) <<"\n";
	ss <<pixel_data.x <<" "<<pixel_data.y <<" "<<pixel_data.z <<" "<<pixel_data.w;


	gltSetText(text, ss.str().c_str());
	gltColor(1.0f, 1.0f, 1.0f, 1.0f);
	gltDrawText2D(text, window.x - w, window.y - h - 100, 1.5f);
	gltEndDraw();
	gltDeleteText(text);
	glDisable(GL_BLEND);

	mousePos = glm::ivec2(camera.getMouseCoords());

	dataManager.prepareSceneUniforms();

    glm::mat4 transform = glm::mat4(1.0f);
    transform[0][0] = w / window.x;
    transform[1][1] = h / window.y;
    transform[3][0] = 1.0f - w / window.x;
    transform[3][1] = -1.0f + h / window.y;
    if(selection != TexSelection::ENVMAP){
        shader.start();
        shader.loadInt("layer", layer);
        shader.loadInt("dataBand", dataBand);
        shader.loadInt("type", selection);
        shader.loadFloat("multiplier", multiplier);
        shader.loadInt("squaredGrads", squaredGrads);

        shader.loadUInt64("handle", selectedHandle);
        shader.loadMat4("transform", transform);
        shader.loadiVec2("mousePos", mousePos);
        shader.loadMat4("ViewMatrix", camera.getViewMatrix());
        shader.loadInt("selectedCam", selectedCam);
    }else{
        envmap_shader.start();
        envmap_shader.loadInt("face", envmapFace);
        envmap_shader.loadInt("layer", envmapLayer);
        envmap_shader.loadInt("shCoeff", envmapSHCoeff);
        envmap_shader.loadInt("type", envmapSelectionType);
        envmap_shader.loadFloat("multiplier", multiplier);
        envmap_shader.loadiVec2("mousePos", mousePos);
        envmap_shader.loadMat4("transform", transform);
    }

	RenderingBase::VAO quad;
	quad.bind();
	float positions[] = { -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f };
	quad.createFloatAttribute(0, positions, 8, 2, 0, GL_STATIC_DRAW);
	quad.unbind();

	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer.getID());

	quad.bind();
	quad.bindAttribute(0);
	glDisable(GL_DEPTH_TEST);
	glDisable(GL_CULL_FACE);
	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	glEnable(GL_CULL_FACE);
	glEnable(GL_DEPTH_TEST);
	quad.unbindAttribute(0);
	quad.unbind();

	glMemoryBarrier(GL_ALL_BARRIER_BITS);
	glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);

	shader.stop();

	dataManager.checkErrors();
}

//void Inspection::jacobianGUI(SparseGrid& sparseGrid, DifferentialRendering& differentialRendering) {
//
//	if(ImGui::TreeNode("Proj Jacobians")){
//		const auto& images = sparseGrid.getImageLoDs().at(sparseGrid.getCurrentLOD());
//
//		int camIndex = params.getInt("Sequence#SelectedCamera");
//		const auto& cam = images.cameras.at(camIndex);
//		ImGui::SliderInt("tile x", &x, 0, cam.width / DEPTHMAP_TILE_WIDTH);
//		ImGui::SliderInt("tile y", &y, 0, cam.height / DEPTHMAP_TILE_WIDTH);
//		ImGui::SliderFloat("depth", &depth, 0, 10);
//
//		glm::vec2 tileCoords = glm::vec2(x, y);
//
//		float eps = 0.025f;
//
//		glm::vec2 ndcCenter = cam.toNDC((tileCoords+glm::vec2(0.5f)) * float(DEPTHMAP_TILE_WIDTH));
//
//		glm::vec2 ndcCorners[4] = {
//				cam.toNDC((tileCoords+glm::vec2(eps, eps))     * float(DEPTHMAP_TILE_WIDTH)),
//				cam.toNDC((tileCoords+glm::vec2(1-eps, eps))   * float(DEPTHMAP_TILE_WIDTH)),
//				cam.toNDC((tileCoords+glm::vec2(eps, 1-eps))   * float(DEPTHMAP_TILE_WIDTH)),
//				cam.toNDC((tileCoords+glm::vec2(1-eps, 1-eps)) * float(DEPTHMAP_TILE_WIDTH))
//		};
//
//		float depths[4] = {
//			depth / sqrt(glm::dot(ndcCorners[0], ndcCorners[0]) + 1.0f),
//			depth / sqrt(glm::dot(ndcCorners[1], ndcCorners[1]) + 1.0f),
//			depth / sqrt(glm::dot(ndcCorners[2], ndcCorners[2]) + 1.0f),
//			depth / sqrt(glm::dot(ndcCorners[3], ndcCorners[3]) + 1.0f)
//		};
//
//		float Z = depth / sqrt(dot(ndcCenter, ndcCenter) + 1.0f);
//		const float fx = cam.K[0][0];
//		float deltaZ = 1.0f/fx * DEPTHMAP_TILE_WIDTH;
//
//		glm::vec3 wsCorners[8] = {
//			cam.unproject(ndcCorners[0], depths[0]),
//			cam.unproject(ndcCorners[1], depths[1]),
//			cam.unproject(ndcCorners[2], depths[2]),
//			cam.unproject(ndcCorners[3], depths[3]),
//			cam.unproject(ndcCorners[0], depths[0] * (1.0f + deltaZ)),
//			cam.unproject(ndcCorners[1], depths[1] * (1.0f + deltaZ)),
//			cam.unproject(ndcCorners[2], depths[2] * (1.0f + deltaZ)),
//			cam.unproject(ndcCorners[3], depths[3] * (1.0f + deltaZ))
//		};
//
//		float dX = distance(wsCorners[0], wsCorners[1]);
//		float dY = distance(wsCorners[0], wsCorners[2]);
//		float dZ = Z * deltaZ;
//
//		float S1 = dX * dY;
//		float S2 = S1 * (1.0f + deltaZ) * (1.0f + deltaZ);
//
//		float Vol = dZ * (S1 + S2 + sqrt(S1*S2)) / 3.0f; //volume of the frustum
//
//		float Det = glm::determinant(glm::mat3(
//				wsCorners[1] - wsCorners[0],
//				wsCorners[2] - wsCorners[0],
//				wsCorners[4] - wsCorners[0]
//			));
//
//		//float u = pow(V, 1.0f/3.0f) / (sparseGrid.getTileSize() * 2.0f);
//		float u = dX / (sparseGrid.getTileSize() * 2.0f);
//
//		ImGui::Text("Volume: %f", Vol);
//		ImGui::Text("Det: %f", Det);
//		ImGui::Text("Tile volume: %f", pow(sparseGrid.getTileSize(), 3.0));
//
//		ImGui::Text("DX DY DZ: %f %f %f", dX, dY, dZ);
//		ImGui::Text("tile size: %f", sparseGrid.getTileSize());
//
//		float lod = glm::clamp(log2(u), -1.0f, 6.0f);
//		ImGui::Text("lod: %f", lod);
//
////		glm::vec2 ndc = cam.toNDC(glm::vec2(x+0.5f, y+0.5f)*float(DEPTHMAP_TILE_WIDTH), true);
////
////		glm::mat3 Jinv = cam.unprojectJacobian(ndc, depth);
////
////		glm::vec3 X = cam.unproject(ndc, depth);
////		glm::vec3 Xright =   cam.unproject(cam.toNDC(glm::vec2(x+1.0f, y+0.5f)*float(DEPTHMAP_TILE_WIDTH), true), depth);
////		glm::vec3 Xtop =     cam.unproject(cam.toNDC(glm::vec2(x+0.5f, y+1.0f)*float(DEPTHMAP_TILE_WIDTH), true), depth);
////		glm::vec3 Xforward = cam.unproject(cam.toNDC(glm::vec2(x+0.5f, y+0.5f)*float(DEPTHMAP_TILE_WIDTH), true), depth*1.025f);
////		glm::mat3 J = cam.projectJacobian(X);
////
////		ImGui::Text("X:");
////		ImGui::Text("%f %f %f", X[0], X[1], X[2]);
////		ImGui::Separator();
////		ImGui::Text("X right:");
////		ImGui::Text("%f %f %f", Xright[0], Xright[1], Xright[2]);
////		ImGui::Separator();
////		ImGui::Text("X top:");
////		ImGui::Text("%f %f %f", Xtop[0], Xtop[1], Xtop[2]);
////		ImGui::Separator();
////		ImGui::Text("X forward:");
////		ImGui::Text("%f %f %f", Xforward[0], Xforward[1], Xforward[2]);
////
////		ImGui::Separator();
////		ImGui::Text("Unproject Jacobian:  dX / (dpixel, dZ)");
////		ImGui::Text("%f %f %f", Jinv[0][0], Jinv[1][0], Jinv[2][0]);
////		ImGui::Text("%f %f %f", Jinv[0][1], Jinv[1][1], Jinv[2][1]);
////		ImGui::Text("%f %f %f", Jinv[0][2], Jinv[1][2], Jinv[2][2]);
////		ImGui::Text("Determinant: %f", glm::determinant(Jinv));
////
////		ImGui::Separator();
////		ImGui::Text("Project Jacobian: (dpixel, dZ) / dX");
////		ImGui::Text("%f %f %f", J[0][0], J[1][0], J[2][0]);
////		ImGui::Text("%f %f %f", J[0][1], J[1][1], J[2][1]);
////		ImGui::Text("%f %f %f", J[0][2], J[1][2], J[2][2]);
////		ImGui::Text("Determinant: %f", glm::determinant(J));
//		ImGui::TreePop();
//
//		shouldRenderRaySamples = true;
//	}else{
//		shouldRenderRaySamples = false;
//	}
//
//
//}
//
//void Inspection::renderRaySamples(const RenderingBase::Camera &camera,
//		SparseGrid &sparseGrid, DifferentialRendering &differentialRendering) {
//
//	if(!shouldRenderRaySamples){
//		return;
//	}
//	const auto& imageLOD = sparseGrid.getImageLoDs().at(sparseGrid.getCurrentLOD());
//
//	int camIndex = params.getInt("Sequence#SelectedCamera");
//	if(imageLOD.TotalDepthTiles == 0 ||  imageLOD.depthTilesPerCameras.at(camIndex) == 0){
//		return;
//	}
//
//	raySampleShader.start();
//	raySampleShader.loadMat4("projectionView", camera.getProjectionViewMatrix());
//	raySampleShader.loadFloat("depth", depth);
//	raySampleShader.loadInt("PROJECTION_TYPE", PROJECT_ON_3D_CANVAS);
//	raySampleShader.loadiVec2("selectedTile", glm::ivec2(x, y));
//
//	glBindBufferBase(GL_UNIFORM_BUFFER, 0, imageLOD.CameraDataBlock.getID());
//
//	RenderingBase::VAO vao;
//	vao.bind();
//	glBindBuffer(GL_ARRAY_BUFFER, imageLOD.depthTileDescriptorsBlock.getID());
//	glVertexAttribIPointer(0, 4, GL_INT, 0, (GLvoid*) 0);
//	glBindBuffer(GL_ARRAY_BUFFER, 0);
//	vao.bindAttributes({0});
//
//	glBindBufferBase(GL_UNIFORM_BUFFER, 0, imageLOD.CameraDataBlock.getID());
//	glDrawArrays(GL_POINTS, imageLOD.cumulatedDepthTilesPerCameras.at(camIndex), imageLOD.depthTilesPerCameras.at(camIndex));
//	glBindBufferBase(GL_UNIFORM_BUFFER, 0, 0);
//
//	vao.unbindAttributes({0});
//	vao.unbind();
//
//	raySampleShader.stop();
//
//	glBindBufferBase(GL_UNIFORM_BUFFER, 0, 0);
//
//
//
//}
