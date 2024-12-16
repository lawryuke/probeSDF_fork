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

#ifndef SRC_RENDERING_BASE_SHADERLOADER_H_
#define SRC_RENDERING_BASE_SHADERLOADER_H_

#include <string>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <regex>
#include "../FileWatcher/FileWatcher.h"
#include "../opengl_loader/glad/glad.h"
#include "../glm/vec2.hpp"
#include "../glm/vec3.hpp"
#include "../glm/vec4.hpp"
#include "../glm/mat3x3.hpp"
#include "../glm/mat4x4.hpp"

namespace RenderingBase {

struct ShaderHeader{
	std::string path;
	std::string gl_path;
	std::string contents;
	std::string writeTime;
	std::unordered_set<std::string> referenced_includes;
	std::unordered_set<std::string> recursive_includes;
};

struct ShaderSource{
	GLint id;
	GLuint type;
	std::string path;
	std::string localPath;
	std::string writeTime;
	std::unordered_set<std::string> referenced_includes;
	std::unordered_set<std::string> recursive_includes;
	std::string contents;
	int loadingOrder;
	bool isCached;
};

struct ShaderData{
	int loadingOrder;
	GLint programID;
	std::unordered_set<std::string> recursive_includes;
	std::unordered_set<std::string> sources_paths;
	std::unordered_map<GLenum, ShaderSource> sources;
	bool compiledSuccessfully;
};

class Shader{
public:
	Shader();
	virtual ~Shader();

	void start() const;
	void stop() const;

	void bindVertexAttribute(GLuint attribute, const char* variableName);
	void bindFragDataLocation(GLuint colorAttachment, const char* variableName);
	void connectTextureUnit(const std::string& sampler_name, GLint value);

	void loadInt(const std::string& name, GLint value) const;
	void loadIntv(const std::string& name, GLint* values, int count) const;
	void loadInt(const std::string& name, GLuint value) const;
	void loadFloat(const std::string& name, float value) const;
	void loadVec2(const std::string& name, glm::vec2 v) const;
	void loadiVec2(const std::string& name, glm::ivec2 v) const;
	void loaduVec2(const std::string& name, glm::uvec2 v) const;
	void loadVec3(const std::string& name, glm::vec3 v) const;
	void loadiVec3(const std::string& name, glm::ivec3 v) const;
	void loaduVec3(const std::string& name, glm::uvec3 v) const;
	void loadVec4(const std::string& name, glm::vec4 v) const;
	void loadiVec4(const std::string& name, glm::ivec4 v) const;
	void loaduVec4(const std::string& name, glm::uvec4 v) const;
	void loadMat3(const std::string& name, glm::mat3 mat) const;
	void loadMat4(const std::string& name, glm::mat4 mat) const;
	void loadUInt64(const std::string &name, GLuint64 value) const;
	void loadHandle(const std::string &name, GLuint64 value) const;

	GLint operator[](const std::string& name) {
		return uniforms[name];
	}

	void init_uniforms(const std::vector<std::string>& names);
	GLint getUniformLocation(const char* variableName);

	GLint findUniformLoc(const std::string& name) const;

	GLint getProgramID() const {
		return data.programID;
	}
	ShaderData data;
	std::vector<std::string> uniforms_names;
	std::unordered_map<std::string, GLint> uniforms;
};

class ShaderLoader : private FW::FileWatchListener{
public:
	ShaderLoader(const std::string& shadersDirectory, const std::string& cacheDirectory);
	virtual ~ShaderLoader();

	void deleteCache();

	static Shader load(const char *computeFilePath);
	static Shader load(const char* vertexFilePath, const char* fragmentFilePath);
	static Shader load(const char* vertexFilePath, const char* geometryFilePath, const char* fragmentFilePath);
	static Shader load(const char* vertexFilePath, const char* tessellationControlFilePath, const char* tessellationEvaluationFilePath, const char* geometryFilePath, const char* fragmentFilePath);
	static Shader load(const std::vector<std::string>& localPaths, std::vector<GLenum> types);

	ShaderData loadShaderData(const std::vector<std::string>& localPaths, std::vector<GLenum> types, int loadingOrder);

	std::string loadFile(
			const std::string& path,
			std::unordered_set<std::string>& referenced_includes);
	void checkAndReplace(
			std::string &contents,
			std::string filePath,
			std::unordered_set<std::string>& referenced_includes);
	bool compileSource(ShaderSource& source);
	ShaderSource loadSource(const std::string& path, const std::string& localPath, GLuint programType, int loadingOrder);
	bool isCached(const ShaderSource& source);
	void writeCache(const ShaderSource& source);

	ShaderHeader loadHeader(const std::string& path);
	void loadHeaders(const std::vector<std::string>& headerNames,
			const std::unordered_map<std::string, std::string>& replacements, const std::regex& re);

	void update();

	void setListener(const std::string& path, Shader* shader){
		if(shader == nullptr){
			shaders.erase(shaders.find(path));
		}else{
			shaders[path] = shader;
		}
	}

	const std::unordered_map<std::string, Shader*>& getAllShaders() const{
		return shaders;
	}

	static ShaderLoader* instance;
private:

	int loadingOrder = 0;

	std::string shadersDirectory;
	std::string cacheDirectory;

	std::unordered_map<std::string, std::string> replacements;
	std::regex re;
    std::regex replace_err_line_with_path = std::regex("0\\([0-9]+\\)");

	std::vector<std::string> headers_paths;
	std::unordered_map<std::string, ShaderHeader> headers;
	std::unordered_map<std::string, Shader*> shaders;

	FW::FileWatcher fileWatcher;

	struct Entry{
		std::string path;
		FW::WatchID watchID;
	};

	std::unordered_set<FW::WatchID> updatedFiles;
	std::unordered_map<FW::WatchID, Entry> watchedFiles;

	void handleFileAction(FW::WatchID watchid, const std::string& dir, const std::string& filename, FW::Action action);
};

} /* namespace RenderingBase */

#endif /* SRC_RENDERING_BASE_SHADERLOADER_H_ */
