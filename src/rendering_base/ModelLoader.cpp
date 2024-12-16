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

#include "ModelLoader.h"

#include "../miniply/miniply.h"
#include "../glm/packing.hpp"
#include "../glm/geometric.hpp"

#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>
#include <assimp/material.h>

#include <iostream>
#include <assert.h>
#include <chrono>
#include <filesystem>

#include "AsyncLoader.h"
#include "Introspection.h"

namespace RenderingBase {

using namespace std::chrono_literals;

static uint32_t* buildIndices(uint32_t &numIndices, aiMesh *mesh) {
	numIndices = mesh->mNumFaces * 3;

	uint32_t *indices = new uint32_t[numIndices];

	for (uint32_t f = 0; f < mesh->mNumFaces; f++) {
		auto face = mesh->mFaces[f];

		indices[3 * f + 0] = face.mIndices[0];
		indices[3 * f + 1] = face.mIndices[1];
		indices[3 * f + 2] = face.mIndices[2];
	}

	return indices;
}

static float* buildPositions(uint32_t &numVertices, aiMesh *mesh,
		bool scaleToUnit) {
	numVertices = mesh->mNumVertices;

	float *vertices = new float[numVertices * 3];
	glm::vec3 Vmin = glm::vec3(+INFINITY);
	glm::vec3 Vmax = glm::vec3(-INFINITY);

	for (uint32_t v = 0; v < numVertices; v++) {
		auto vertex = mesh->mVertices[v];

		vertices[3 * v + 0] = vertex.x;
		vertices[3 * v + 1] = vertex.y;
		vertices[3 * v + 2] = vertex.z;

		glm::vec3 u(vertex.x, vertex.y, vertex.z);
		Vmax = glm::max(Vmax, u);
		Vmin = glm::min(Vmin, u);

	}

	if (scaleToUnit) {
		glm::vec3 size = Vmax - Vmin;
		float extent = std::max(std::max(size.x, size.y), size.z);
		for (uint32_t v = 0; v < numVertices; v++) {
			vertices[3 * v + 0] = (vertices[3 * v + 0] - Vmin.x - 0.5 * size.x)
					/ extent * 2.0;
			vertices[3 * v + 1] = (vertices[3 * v + 1] - Vmin.y - 0.5 * size.y)
					/ extent * 2.0;
			vertices[3 * v + 2] = (vertices[3 * v + 2] - Vmin.z - 0.5 * size.z)
					/ extent * 2.0;
		}
	}

	return vertices;
}

static float* buildNormals(uint32_t &numNormals, aiMesh *mesh) {
	numNormals = mesh->mNumVertices;

	float *normals = new float[numNormals * 3];

	for (uint32_t v = 0; v < numNormals; v++) {
		auto normal = mesh->mNormals[v];

		normals[3 * v + 0] = normal.x;
		normals[3 * v + 1] = normal.y;
		normals[3 * v + 2] = normal.z;
	}

	return normals;
}

static float* buildTangents(uint32_t &numTangents, aiMesh *mesh) {
	numTangents = mesh->mNumVertices;

	float *tangents = new float[numTangents * 3];

	for (uint32_t v = 0; v < numTangents; v++) {
		auto tangent = mesh->mTangents[v];

		tangents[3 * v + 0] = tangent.x;
		tangents[3 * v + 1] = tangent.y;
		tangents[3 * v + 2] = tangent.z;
	}

	return tangents;
}

static float* buildBiTangents(uint32_t &numBiTangents, aiMesh *mesh) {
	numBiTangents = mesh->mNumVertices;

	float *btangents = new float[numBiTangents * 3];

	for (uint32_t v = 0; v < numBiTangents; v++) {
		auto tangent = mesh->mBitangents[v];

		btangents[3 * v + 0] = tangent.x;
		btangents[3 * v + 1] = tangent.y;
		btangents[3 * v + 2] = tangent.z;
	}

	return btangents;
}

static float* buildTexCoords(uint32_t &numTexture, aiMesh *mesh) {
	numTexture = mesh->mNumVertices;

	float *uvs = new float[numTexture * 2];

	for (uint32_t i = 0; i < numTexture; i++) {
		auto tex = mesh->mTextureCoords[0][i];

		uvs[2 * i + 0] = tex.x;
		uvs[2 * i + 1] = tex.y;
	}

	return uvs;
}

static float* buildVertexColors(uint32_t &numColors, aiMesh *mesh) {
	numColors = mesh->mNumVertices;

	float *colors = new float[numColors * 4];

	for (uint32_t v = 0; v < numColors; v++) {
		auto color = mesh->mColors[0][v];

		colors[4 * v + 0] = color.r;
		colors[4 * v + 1] = color.g;
		colors[4 * v + 2] = color.b;
		colors[4 * v + 3] = color.a;
	}

	return colors;
}

struct MeshData {
	Assimp::Importer importer;
	const aiScene *scene = nullptr;
	uint32_t indexCount = 0;
	uint32_t *indices = nullptr;
	uint32_t vertexCount = 0;
	float *vertices = nullptr;
	uint32_t normalCount = 0;
	float *normals = nullptr;
	uint32_t textureCount = 0;
	float *uvs = nullptr;
	uint32_t colorsCount = 0;
	float *colors = nullptr;

	int vertexSize = 3;
	int normalSize = 3;
	int colorSize = 4;

	MeshData(const std::string &path, int flags, bool scaleToUnit,
			std::string prefixPath, bool flatFaces) {
		std::string fullPath = prefixPath + path;

		scene = importer.ReadFile(fullPath,
				aiProcess_Triangulate | aiProcess_FlipUVs | flags);

		if (!scene || scene->mNumMeshes == 0) {
			return;
		}
		aiMesh *mesh = scene->mMeshes[0];
		assert(mesh->mPrimitiveTypes == aiPrimitiveType_TRIANGLE);

		if (mesh->HasFaces()) {
			indices = buildIndices(indexCount, mesh);
		}

		if (mesh->HasPositions()) {
			vertices = buildPositions(vertexCount, mesh, scaleToUnit);
		}

		if (mesh->HasNormals()) {
			normals = buildNormals(normalCount, mesh);
		}

		if (mesh->HasTextureCoords(0)) {
			uvs = buildTexCoords(textureCount, mesh);
		}

		if (mesh->HasVertexColors(0)) {
			colors = buildVertexColors(colorsCount, mesh);
		}

		if (flatFaces) {
			this->flatFaces();
		}
	}
	;

	void flatFaces() {
		vertexSize = 4;
		normalSize = 4;
		colorSize = 4;

		uint32_t triangles = indexCount / 3;
		float *newVertices = new float[triangles * 3 * vertexSize];
		float *newNormals = new float[triangles * 3 * normalSize];

		for (uint32_t i = 0; i < triangles; i++) {
			glm::vec3 p0 = ((glm::vec3*) vertices)[indices[3 * i + 0]];
			glm::vec3 p1 = ((glm::vec3*) vertices)[indices[3 * i + 1]];
			glm::vec3 p2 = ((glm::vec3*) vertices)[indices[3 * i + 2]];

			((glm::vec4*) newVertices)[3 * i + 0] = glm::vec4(glm::vec3(p0),
					1.0f);
			((glm::vec4*) newVertices)[3 * i + 1] = glm::vec4(glm::vec3(p1),
					1.0f);
			((glm::vec4*) newVertices)[3 * i + 2] = glm::vec4(glm::vec3(p2),
					1.0f);

			glm::vec3 N = glm::normalize(glm::cross(glm::vec3(p1 - p0), glm::vec3(p2 - p0)));
			((glm::vec4*) newNormals)[3 * i + 0] = glm::vec4(N, 1.0f);
			((glm::vec4*) newNormals)[3 * i + 1] = glm::vec4(N, 1.0f);
			((glm::vec4*) newNormals)[3 * i + 2] = glm::vec4(N, 1.0f);

			if (colors) {
				const glm::vec4 c0 = ((glm::vec4*) colors)[indices[3 * i + 0]];
				const glm::vec4 c1 = ((glm::vec4*) colors)[indices[3 * i + 1]];
				const glm::vec4 c2 = ((glm::vec4*) colors)[indices[3 * i + 2]];

				((glm::vec4*) newNormals)[3 * i + 0].w = glm::uintBitsToFloat(
						glm::packUnorm4x8(c0));
				((glm::vec4*) newNormals)[3 * i + 1].w = glm::uintBitsToFloat(
						glm::packUnorm4x8(c1));
				((glm::vec4*) newNormals)[3 * i + 2].w = glm::uintBitsToFloat(
						glm::packUnorm4x8(c2));
			}

		}

		delete vertices;
		delete normals;
		delete indices;
		delete colors;

		indices = nullptr;
		vertices = newVertices;
		normals = newNormals;
		colors = nullptr;

		colorsCount = vertexCount = normalCount = triangles * 3;
		indexCount = 0;

	}

	~MeshData() {
		delete indices;
		delete vertices;
		delete normals;
		delete uvs;
		delete colors;
	}
};

std::shared_ptr<MeshData> ModelLoader::async_load(const std::string &path,
		int flags, bool scaleToUnit, std::string prefixPath, bool flatFaces) {
	return std::make_shared<MeshData>(path, flags, scaleToUnit, prefixPath,
			flatFaces);
}

ModelLoader::load_gl_funcs ModelLoader::opengl_async_load(VAO &vao,
		const std::shared_ptr<MeshData> &data, int &VertexCount) {

    ModelLoader::load_gl_funcs ret;

	GLsizeiptr size = 0;
	if (data->indices) {
		size += data->indexCount * sizeof(uint32_t);
	}
	if (data->vertices) {
		size += data->vertexCount * data->vertexSize * sizeof(float);
	}
	if (data->normals) {
		size += data->normalCount * data->normalSize * sizeof(float);
	}
	if (data->uvs) {
		size += data->textureCount * 2 * sizeof(float);
	}

	GLuint vbo;
	glGenBuffers(1, &vbo);
	Introspection::addBuffer(vbo);
	glNamedBufferStorage(vbo, size, nullptr,
			GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT);
	char *ptr = (char*) glMapNamedBufferRange(vbo, 0, size,
			GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT);

	ret.l1 = [ptr, &data]() {

		GLsizeiptr offset = 0;
		if (data->indices) {
			GLsizeiptr s = data->indexCount * sizeof(uint32_t);
			memcpy(ptr + offset, data->indices, s);
			offset += s;
		}

		if (data->vertices) {
			GLsizeiptr s = data->vertexCount * data->vertexSize * sizeof(float);
			memcpy(ptr + offset, data->vertices, s);
			offset += s;
		}

		if (data->normals) {
			GLsizeiptr s = data->normalCount * data->normalSize * sizeof(float);
			memcpy(ptr + offset, data->normals, s);
			offset += s;
		}

		if (data->uvs) {
			GLsizeiptr s = data->textureCount * 2 * sizeof(float);
			memcpy(ptr + offset, data->uvs, s);
			offset += s;
		}

	};

	ret.l2 = [&vao, &data, &VertexCount, vbo]() {

		glUnmapNamedBuffer(vbo);

		vao.bind();

		VertexCount = data->vertexCount;

		GLsizeiptr offset = 0;
		if (data->indices) {
			vao.createIndexBuffer(nullptr, data->indexCount);

			GLsizeiptr s = data->indexCount * sizeof(uint32_t);
			glCopyNamedBufferSubData(vbo, vao.getIndexVBO()->getID(), offset, 0,
					s);
			offset += s;
		}

		int attrib = 0;
		if (data->vertices) {
			vao.createFloatAttribute(0, nullptr,
					data->vertexCount * data->vertexSize, data->vertexSize, 0,
					GL_STATIC_DRAW);

			GLsizeiptr s = data->vertexCount * data->vertexSize * sizeof(float);
			glCopyNamedBufferSubData(vbo,
					vao.getAttributeVBOs()[attrib++]->getID(), offset, 0, s);
			offset += s;
		}

		if (data->normals) {
			vao.createFloatAttribute(1, nullptr,
					data->normalCount * data->normalSize, data->normalSize, 0,
					GL_STATIC_DRAW);

			GLsizeiptr s = data->normalCount * data->normalSize * sizeof(float);
			glCopyNamedBufferSubData(vbo,
					vao.getAttributeVBOs()[attrib++]->getID(), offset, 0, s);
			offset += s;
		}

		if (data->uvs) {
			vao.createFloatAttribute(2, nullptr, data->textureCount * 2, 2, 0,
			GL_STATIC_DRAW);

			GLsizeiptr s = data->textureCount * 2 * sizeof(float);
			glCopyNamedBufferSubData(vbo,
					vao.getAttributeVBOs()[attrib++]->getID(), offset, 0, s);
			offset += s;
		}

		vao.unbind();

		glDeleteBuffers(1, &vbo);
	};

	return ret;
}

void ModelLoader::opengl_load(VAO &vao, const std::shared_ptr<MeshData> &data,
		int &VertexCount) {
	vao.bind();

	VertexCount = data->vertexCount;

	if (data->indices) {
		vao.createIndexBuffer(data->indices, data->indexCount);
	}

	if (data->vertices) {
		vao.createFloatAttribute(0, data->vertices,
				data->vertexCount * data->vertexSize, data->vertexSize, 0,
				GL_STATIC_DRAW);
	}

	if (data->normals) {
		vao.createFloatAttribute(1, data->normals,
				data->normalCount * data->normalSize, data->normalSize, 0,
				GL_STATIC_DRAW);
	}

	if (data->uvs) {
		vao.createFloatAttribute(2, data->uvs, data->textureCount * 2, 2, 0,
		GL_STATIC_DRAW);
	}

	vao.unbind();
}

void ModelLoader::load(VAO &vao, const std::string &path, int flags,
		bool scaleToUnit, std::string prefixPath, aiAABB* boundingBox) {
	std::string fullPath = prefixPath + path;

	Assimp::Importer importer;
	const aiScene *scene = importer.ReadFile(fullPath,
			aiProcess_Triangulate | aiProcess_FlipUVs | aiProcess_GenBoundingBoxes | flags);
	if (!scene || scene->mNumMeshes == 0) {
		throw "Could not load " + fullPath;
	}
	aiMesh *mesh = scene->mMeshes[0];
	assert(mesh->mPrimitiveTypes == aiPrimitiveType_TRIANGLE);

	std::cout << "Loading Mesh:" << mesh->mName.C_Str() << std::endl;

	if(boundingBox){
		*boundingBox = mesh->mAABB;
	}

	vao.bind();

	if (mesh->HasFaces()) {
		uint32_t indexCount;
		uint32_t *indices = buildIndices(indexCount, mesh);
		//std::cout << "Index list detected: " << indexCount << " indices"
		//		<< std::endl;
		vao.createIndexBuffer(indices, indexCount);
		delete[] indices;
	}

	if (mesh->HasPositions()) {
		//std::cout << "Vertex list detected" << std::endl;
		uint32_t vertexCount;
		float *vertices = buildPositions(vertexCount, mesh, scaleToUnit);
		vao.createFloatAttribute(0, vertices, vertexCount * 3, 3, 0,
		GL_STATIC_DRAW);

		delete[] vertices;
	}

	if (mesh->HasNormals()) {
		//std::cout << "Normal list detected" << std::endl;
		uint32_t normalCount;
		float *normals = buildNormals(normalCount, mesh);
		vao.createFloatAttribute(1, normals, normalCount * 3, 3, 0,
		GL_STATIC_DRAW);

		delete[] normals;
	}

	if (mesh->HasTextureCoords(0)) {
		//std::cout << "Texture list detected" << std::endl;
		uint32_t textureCount;
		float *uvs = buildTexCoords(textureCount, mesh);
		vao.createFloatAttribute(2, uvs, textureCount * 2, 2, 0,
		GL_STATIC_DRAW);
		delete[] uvs;
	}

	vao.unbind();

	if(scene->mNumTextures > 0){
		for(int i=0; i<(int)scene->mNumTextures; i++){
			std::string path = scene->mTextures[i]->mFilename.C_Str();

			std::cout <<"Texture detected: " <<path <<std::endl;
		}
	}

}

void miniply_import(const std::string &filename,
		VAO &vao,
		std::vector<int32_t> &indicesVector,
		std::vector<glm::vec3> &verticesVector,
		std::vector<glm::vec3> &normalsVector,
		aiAABB& box) {

	std::vector<glm::vec2> uvsVector;

	miniply::PLYReader reader = miniply::PLYReader(filename.c_str());
	if (!reader.valid()) {
		throw "Could not load " + filename;
	}

	uint32_t faceIdxs[3];
	miniply::PLYElement *faceElem = reader.get_element(
			reader.find_element(miniply::kPLYFaceElement));
	if (faceElem == nullptr) {
		throw "Could not load " + filename;
	}
	faceElem->convert_list_to_fixed_size(
			faceElem->find_property("vertex_indices"), 3, faceIdxs);

	uint32_t indexes[3];
	bool gotVerts = false, gotFaces = false;

	while (reader.has_element() && (!gotVerts || !gotFaces)) {
		if (reader.element_is(miniply::kPLYVertexElement)
				&& reader.load_element() && reader.find_pos(indexes)) {

			int numVerts = reader.num_rows();
			verticesVector = std::vector<glm::vec3>(numVerts);
			reader.extract_properties(indexes, 3,
					miniply::PLYPropertyType::Float, verticesVector.data());

			if (reader.find_normal(indexes)) {
				normalsVector = std::vector<glm::vec3>(numVerts);
				reader.extract_properties(indexes, 3,
						miniply::PLYPropertyType::Float, normalsVector.data());
			}
			gotVerts = true;
		} else if (!gotFaces && reader.element_is(miniply::kPLYFaceElement)
				&& reader.load_element()) {
			int numIndices = reader.num_rows() * 3;
			indicesVector = std::vector<int>(numIndices);
			if(!reader.extract_properties(faceIdxs, 3,
					miniply::PLYPropertyType::Int, indicesVector.data())){

				throw "error when reading triangle ply file with miniply";
			}

			gotFaces = true;
		}
		if (gotVerts && gotFaces) {
			break;
		}
		reader.next_element();
	}

	if (!gotVerts || !gotFaces) {
		throw "Could not load " + filename;
	}


	vao.bind();
	if (indicesVector.size() > 0) {
		//std::cout << "Index list detected: " << indicesVector.size() << " indices" << std::endl;
		vao.createIndexBuffer((uint32_t*)indicesVector.data(), indicesVector.size());
	}
	//std::cout << "Vertex list detected with " <<verticesVector.size() <<" vertices" << std::endl;
	vao.createFloatAttribute(0, &verticesVector[0].x, verticesVector.size() * 3, 3, 0,
	GL_STATIC_DRAW);
	if (normalsVector.size() > 0) {
		//std::cout << "Normals list detected with " <<normalsVector.size() <<" normals" << std::endl;
		vao.createFloatAttribute(1, &normalsVector[0].x, normalsVector.size() * 3, 3, 0,
		GL_STATIC_DRAW);
	}
	vao.unbind();

	glm::vec3 minCorner(INFINITY);
	glm::vec3 maxCorner(-INFINITY);

	for(const glm::vec3& v : verticesVector){
		minCorner = glm::min(minCorner, v);
		maxCorner = glm::max(maxCorner, v);
	}

	box.mMax = aiVector3D(maxCorner.x, maxCorner.y, maxCorner.z);
	box.mMin = aiVector3D(minCorner.x, minCorner.y, minCorner.z);
}

void ModelLoader::load(VAO &vao,
		const std::string &path,
		std::vector<int>& indicesVec,
		std::vector<glm::vec3>& verticesVec,
		std::vector<glm::vec3>& normalsVec,
		aiAABB& box,
		int flags,
		std::string prefixPath,
		bool onlyTriangles) {

	indicesVec.clear();
	verticesVec.clear();
	normalsVec.clear();

	if (path.ends_with("ply") && onlyTriangles) {
		//use miniply
		auto t1 = std::chrono::high_resolution_clock::now();
		miniply_import(prefixPath+path, vao, indicesVec, verticesVec, normalsVec, box);
		auto t2 = std::chrono::high_resolution_clock::now();
		auto ms_int = std::chrono::duration_cast<std::chrono::milliseconds>(
				t2 - t1);
		std::cout << "Miniply load in " << ms_int.count() << " ms of " << path << std::endl;
		return;
	}

	Assimp::Importer importer;

	auto t1 = std::chrono::high_resolution_clock::now();

	std::string fullPath = prefixPath + path;
	const aiScene *scene = importer.ReadFile(fullPath,
			aiProcess_Triangulate | aiProcess_GenBoundingBoxes | aiProcess_FlipUVs | flags);
	if (!scene || scene->mNumMeshes == 0) {
		throw "Could not load " + fullPath;
	}

	auto t2 = std::chrono::high_resolution_clock::now();
	auto ms_int = std::chrono::duration_cast<std::chrono::milliseconds>(
			t2 - t1);
	std::cout << "Assimp load in " << ms_int.count() << " ms of " << fullPath
			<< std::endl;

	glm::vec3 minCorner(INFINITY);
	glm::vec3 maxCorner(-INFINITY);
	for(int meshIndex = 0; meshIndex < (int)scene->mNumMeshes; meshIndex++){
		aiMesh *mesh = scene->mMeshes[meshIndex];
		if(mesh->mPrimitiveTypes != aiPrimitiveType_TRIANGLE){
			throw std::string("Error, Meshes must only contain triangles, mPrimitiveTypes=") + std::to_string(mesh->mPrimitiveTypes);
		}

		minCorner = glm::min(minCorner, glm::vec3(mesh->mAABB.mMin.x, mesh->mAABB.mMin.y, mesh->mAABB.mMin.z));
		maxCorner = glm::max(maxCorner, glm::vec3(mesh->mAABB.mMax.x, mesh->mAABB.mMax.y, mesh->mAABB.mMax.z));

		if (mesh->HasFaces()) {
			uint32_t indexCount;
			uint32_t *indices = buildIndices(indexCount, mesh);
			std::cout << "Index list detected: " << indexCount << " indices" << std::endl;

			int offset = (int)verticesVec.size();
			for(int i = 0; i<(int)indexCount; i++){
				indicesVec.push_back(indices[i] + offset);
			}

			delete[] indices;
		}

		if (mesh->HasPositions()) {
			std::cout << "Vertex list detected" << std::endl;
			uint32_t vertexCount;
			float *vertices = buildPositions(vertexCount, mesh, false);

			for(int i = 0; i<(int)vertexCount; i++){
				verticesVec.push_back(glm::vec3(vertices[3*i+0],vertices[3*i+1], vertices[3*i+2]));
			}

			delete[] vertices;
		}

		if (mesh->HasNormals()) {
			std::cout << "Normal list detected" << std::endl;
			uint32_t normalCount;
			float *normals = buildNormals(normalCount, mesh);

			for(int i = 0; i<(int)normalCount; i++){
				normalsVec.push_back(glm::vec3(normals[3*i+0],normals[3*i+1], normals[3*i+2]));
			}

			delete[] normals;
		}

	}


	vao.bind();
	vao.createIndexBuffer((uint32_t*)indicesVec.data(), indicesVec.size());
	vao.createFloatAttribute(0, &verticesVec.at(0).x, verticesVec.size() * 3, 3, 0, GL_STATIC_DRAW);
	vao.createFloatAttribute(1, &normalsVec.at(0).x, normalsVec.size() * 3, 3, 0,	GL_STATIC_DRAW);
	vao.unbind();

	box.mMax = aiVector3D(maxCorner.x, maxCorner.y, maxCorner.z);
	box.mMin = aiVector3D(minCorner.x, minCorner.y, minCorner.z);

}

std::vector<std::unique_ptr<ModelData>> ModelLoader::loadScene(
		const std::string &path, AsyncLoader& asyncLoader,
		SharedContext& sharedContext, int flags, aiAABB* boundingBox,
		std::vector<int>* indicesVec,
		std::vector<glm::vec3>* verticesVec,
		std::vector<glm::vec3>* normalsVec,
		std::vector<glm::vec2>* uvsVec,
		std::vector<glm::vec3>* tangentsVec,
		std::vector<glm::vec3>* bitangentsVec) {

	if(indicesVec)indicesVec->clear();
	if(verticesVec)verticesVec->clear();
	if(normalsVec)normalsVec->clear();
	if(uvsVec)uvsVec->clear();
	if(tangentsVec)tangentsVec->clear();
	if(bitangentsVec)bitangentsVec->clear();


	Assimp::Importer importer;

	auto t1 = std::chrono::high_resolution_clock::now();

	const aiScene *scene = importer.ReadFile(path,
			aiProcess_FlipUVs | aiProcess_GenBoundingBoxes | aiProcess_JoinIdenticalVertices | flags);
	if (!scene || scene->mNumMeshes == 0) {
		throw "Could not load " + path;
	}

	std::vector<std::unique_ptr<ModelData>> models(scene->mNumMeshes);

	glm::vec3 minCorner(INFINITY);
	glm::vec3 maxCorner(-INFINITY);

	struct TextureToLoad{
		std::shared_ptr<RenderingBase::Texture2D>* ptr;
		int type;
	};

	std::unordered_map<std::string, std::vector<TextureToLoad>> allTextures;

	for(int meshIndex = 0; meshIndex < (int)scene->mNumMeshes; meshIndex++){
		aiMesh *mesh = scene->mMeshes[meshIndex];
		if(mesh->mPrimitiveTypes != aiPrimitiveType_TRIANGLE){
			throw std::string("Error, Meshes must only contain triangles, mPrimitiveTypes=") + std::to_string(mesh->mPrimitiveTypes);
		}

		minCorner = glm::min(minCorner, glm::vec3(mesh->mAABB.mMin.x, mesh->mAABB.mMin.y, mesh->mAABB.mMin.z));
		maxCorner = glm::max(maxCorner, glm::vec3(mesh->mAABB.mMax.x, mesh->mAABB.mMax.y, mesh->mAABB.mMax.z));

		models[meshIndex] = std::make_unique<ModelData>();
		ModelData* modelData = models[meshIndex].get();
		modelData->name = std::string(mesh->mName.C_Str());

		modelData->vao = std::make_unique<RenderingBase::VAO>();
		modelData->vao->bind();
		if (mesh->HasFaces()) {
			uint32_t indexCount;
			uint32_t *indices = buildIndices(indexCount, mesh);
			std::cout << "Index list detected: " << indexCount << " indices" << std::endl;
			modelData->vao->createIndexBuffer(indices, indexCount);

			if(indicesVec){
				int offset = (int)verticesVec->size();
				for(int i = 0; i<(int)indexCount; i++){
					indicesVec->push_back(indices[i] + offset);
				}
			}

			delete[] indices;
		}

		if (mesh->HasPositions()) {
			std::cout << "Vertex list detected" << std::endl;
			uint32_t vertexCount;
			float *vertices = buildPositions(vertexCount, mesh, false);
			modelData->vao->createFloatAttribute(0, vertices, vertexCount * 3, 3, 0, GL_STATIC_DRAW);

			if(verticesVec){
				for(int i = 0; i<(int)vertexCount; i++){
					verticesVec->push_back(glm::vec3(vertices[3*i+0],vertices[3*i+1], vertices[3*i+2]));
				}
			}

			delete[] vertices;
		}

		if (mesh->HasNormals()) {
			std::cout << "Normal list detected" << std::endl;
			uint32_t normalCount;
			float *normals = buildNormals(normalCount, mesh);
			modelData->vao->createFloatAttribute(1, normals, normalCount * 3, 3, 0,	GL_STATIC_DRAW);

			if(normalsVec){
				for(int i = 0; i<(int)normalCount; i++){
					normalsVec->push_back(glm::vec3(normals[3*i+0],normals[3*i+1], normals[3*i+2]));
				}
			}

			delete[] normals;
		}

		if (mesh->HasTextureCoords(0)) {
			std::cout << "Texture list detected" << std::endl;
			uint32_t textureCount;
			float *uvs = buildTexCoords(textureCount, mesh);
			modelData->vao->createFloatAttribute(2, uvs, textureCount * 2, 2, 0,
			GL_STATIC_DRAW);

			if(uvsVec){
				for(int i = 0; i<(int)textureCount; i++){
					uvsVec->push_back(glm::vec2(uvs[2*i+0],uvs[2*i+1]));
				}
			}

			delete[] uvs;
		}

		if (mesh->HasTangentsAndBitangents()) {
			std::cout << "Tangents list detected" << std::endl;
			uint32_t tangentsCount, bitangentsCount;
			float *tangents = buildTangents(tangentsCount, mesh);
			float *bitangents = buildBiTangents(bitangentsCount, mesh);
			modelData->vao->createFloatAttribute(3, tangents, tangentsCount * 3, 3, 0,	GL_STATIC_DRAW);
			modelData->vao->createFloatAttribute(4, bitangents, bitangentsCount * 3, 3, 0,	GL_STATIC_DRAW);

			if(tangentsVec){
				for(int i = 0; i<(int)tangentsCount; i++){
					tangentsVec->push_back(glm::vec3(tangents[3*i+0],tangents[3*i+1],tangents[3*i+2]));
				}
			}
			if(bitangentsVec){
				for(int i = 0; i<(int)bitangentsCount; i++){
					bitangentsVec->push_back(glm::vec3(bitangents[3*i+0],bitangents[3*i+1],bitangents[3*i+2]));
				}
			}

			delete[] tangents;
			delete[] bitangents;
		}

		modelData->vao->unbind();

		aiMaterial* mat = scene->mMaterials[mesh->mMaterialIndex];

//		std::cout <<"Material name: " <<mat->GetName().C_Str() <<std::endl;

		std::vector<std::string> texTypes = {
			    "aiTextureType_NONE",
			    "aiTextureType_DIFFUSE",
			    "aiTextureType_SPECULAR",
			    "aiTextureType_AMBIENT",
			    "aiTextureType_EMISSIVE",
			    "aiTextureType_HEIGHT",
			    "aiTextureType_NORMALS",
			    "aiTextureType_SHININESS",
			    "aiTextureType_OPACITY",
			    "aiTextureType_DISPLACEMENT",
			    "aiTextureType_LIGHTMAP",
			    "aiTextureType_REFLECTION",
			    "aiTextureType_BASE_COLOR",
			    "aiTextureType_NORMAL_CAMERA",
			    "aiTextureType_EMISSION_COLOR",
			    "aiTextureType_METALNESS",
			    "aiTextureType_DIFFUSE_ROUGHNESS",
			    "aiTextureType_AMBIENT_OCCLUSION",
			    "aiTextureType_UNKNOWN",
			    "aiTextureType_SHEEN",
			    "aiTextureType_CLEARCOAT",
			    "aiTextureType_TRANSMISSION"
		};

		for(int texType=0; texType < (int)texTypes.size(); ++texType){
			int texCount = aiGetMaterialTextureCount(mat, aiTextureType(texType));

			if(texCount > 0){
				aiString tex_path;
				aiTextureMapping mapping;
				uint32_t uvindex;
				float blend;
				aiTextureOp tex_op;
				aiTextureMapMode mapmode;
				mat->GetTexture(aiTextureType(texType), 0, &tex_path, &mapping, &uvindex, &blend, &tex_op, &mapmode);

//				std::cout <<texTypes.at(texType) <<" tex_path: " <<tex_path.C_Str() <<std::endl;

				std::string tex_full_path = std::string(tex_path.C_Str());
				std::replace(tex_full_path.begin(), tex_full_path.end(), '\\', '/');
				if(!std::filesystem::path(tex_full_path).is_absolute()){
					tex_full_path = std::filesystem::path(path).parent_path().string() + std::string("/") + tex_full_path;
				}else if(!std::filesystem::exists(tex_full_path)){
					std::cout <<"Cannot find " << tex_full_path <<" trying with a relative path instead." <<std::endl;
					tex_full_path = std::filesystem::path(path).parent_path().string() + tex_full_path;
				}

				std::shared_ptr<RenderingBase::Texture2D>* ptr;

				if(texType == aiTextureType_DIFFUSE){
					ptr = &modelData->diffuse_map;
				}else if(texType == aiTextureType_HEIGHT || texType == aiTextureType_NORMALS){
					ptr = &modelData->normal_map;
				}else if(texType == aiTextureType_SHININESS){
					ptr = &modelData->roughness_map;
				}else if(texType == aiTextureType_METALNESS){
					ptr = &modelData->metal_map;
				}else if(texType == aiTextureType_OPACITY){
					ptr = &modelData->opacity_map;
				}else{
					std::cout <<tex_full_path <<" has unsupported texture type n°" <<texType <<std::endl;
				}


				if(ptr){
					allTextures[tex_full_path].push_back({ptr, texType});
				}

			}
		}

	}


	for(const auto& [path, texvec] : allTextures){
		asyncLoader.exec([path, texvec, &sharedContext](){
				try{
				RenderingBase::Texture2D::TextureData* texData = new RenderingBase::Texture2D::TextureData(
						RenderingBase::Texture2D::readTextureData(path, false));

					sharedContext.scheduleTask([texData, texvec](){
						int type = texvec.at(0).type;
						if(type == aiTextureType_DIFFUSE){
							//upload as srgb texture
							texData->internalFormat = GL_SRGB8_ALPHA8;
						}

						auto texture = std::make_shared<RenderingBase::Texture2D>(*texData, false, true);

						delete texData;
						texture->setFilter(GL_LINEAR_MIPMAP_LINEAR, GL_LINEAR);
						glFlush();

						for(const TextureToLoad& tex_ptrs : texvec){
							*(tex_ptrs.ptr) = texture;
						}
					});
				}catch(std::string& error){
					std::cout <<"Error while loading texture " <<path <<": " <<error <<std::endl;
				}



		});
	}

	if(boundingBox){
		boundingBox->mMax = aiVector3D(maxCorner.x, maxCorner.y, maxCorner.z);
		boundingBox->mMin = aiVector3D(minCorner.x, minCorner.y, minCorner.z);
	}

	auto t2 = std::chrono::high_resolution_clock::now();
	auto ms_int = std::chrono::duration_cast<std::chrono::milliseconds>(
			t2 - t1);
	std::cout << "Assimp load in " << ms_int.count() << " ms of " << path<< " with " <<scene->mNumMeshes <<" meshes" <<std::endl;


	return models;
}

}
