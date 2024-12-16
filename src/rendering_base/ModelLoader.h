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

#ifndef SRC_MODELLOADER_H_
#define SRC_MODELLOADER_H_

#include <string>
#include <vector>
#include <memory>

#include "openglObjects.h"
#include <assimp/scene.h>
#include "Texture2D.h"

#include "AsyncLoader.h"
#include "SharedContext.h"

namespace RenderingBase {

struct MeshData;

struct ModelData{
	std::string name;
	std::unique_ptr<VAO> vao;
	std::shared_ptr<RenderingBase::Texture2D> diffuse_map;
	std::shared_ptr<RenderingBase::Texture2D> metal_map;
	std::shared_ptr<RenderingBase::Texture2D> normal_map;
	std::shared_ptr<RenderingBase::Texture2D> roughness_map;
	std::shared_ptr<RenderingBase::Texture2D> opacity_map;
};

class ModelLoader {
public:


	static std::shared_ptr<MeshData> async_load(const std::string& path,
			int flags = 0,
			bool scaleToUnit = true,
			std::string prefixPath="resources/models/",
			bool flatFaces=true);

    struct load_gl_funcs{
        std::function<void()> l1;
        std::function<void()> l2;
    };

	static void opengl_load(VAO& vao, const std::shared_ptr<MeshData>& data, int& VertexCount);
	static load_gl_funcs opengl_async_load(VAO& vao, const std::shared_ptr<MeshData>& data, int& VertexCount);


	static void load(VAO& vao, const std::string& path, int flags = 0, bool scaleToUnit = true,
			std::string prefixPath="resources/models/", aiAABB* boundingBox=nullptr);

	static void load(VAO& vao, const std::string& path,
			std::vector<int>& indicesVec,
			std::vector<glm::vec3>& verticesVec,
			std::vector<glm::vec3>& normalsVec,
			aiAABB& boundingBox,
			int flags = 0,
			std::string prefixPath="resources/models/",
			bool onlyTriangles = true);

	static std::vector<std::unique_ptr<ModelData>> loadScene(const std::string& path, AsyncLoader& asyncLoader,
			SharedContext& sharedContext, int flags = 0, aiAABB* boundingBox = nullptr,
			std::vector<int>* indices = nullptr,
			std::vector<glm::vec3>* vertices = nullptr,
			std::vector<glm::vec3>* normals = nullptr,
			std::vector<glm::vec2>* uvs = nullptr,
			std::vector<glm::vec3>* tangents = nullptr,
			std::vector<glm::vec3>* bitangents = nullptr);
};

}

#endif /* SRC_MODELLOADER_H_ */
