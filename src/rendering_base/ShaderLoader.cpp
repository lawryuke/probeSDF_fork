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

#include "ShaderLoader.h"

#include <iostream>
#include <fstream>
#include <filesystem>

namespace RenderingBase {

using recursive_directory_iterator = std::filesystem::recursive_directory_iterator;

ShaderLoader* ShaderLoader::instance = nullptr;

const bool Silent = true;

ShaderLoader::ShaderLoader(const std::string& shadersDirectory, const std::string& cacheDirectory) :
		shadersDirectory(shadersDirectory),
		cacheDirectory(cacheDirectory),
		fileWatcher()
{

	for (const auto& dirEntry : recursive_directory_iterator(shadersDirectory)){
		if(dirEntry.is_regular_file()){
			std::filesystem::path p = dirEntry.path();
			std::string fullPath = std::filesystem::absolute(p).string();
			std::replace(fullPath.begin(), fullPath.end(), '\\', '/');

//			std::cout << fullPath << std::endl;
			FW::WatchID watchID = fileWatcher.addWatch(fullPath, this);
			watchedFiles[watchID] = Entry{fullPath, watchID};
		}
	}

	if(ShaderLoader::instance != nullptr){
		throw std::string("Error, a ShaderLoader instance has already been created");
	}

	ShaderLoader::instance = this;
}

ShaderLoader::~ShaderLoader(){
	for(const auto& e : watchedFiles){
		fileWatcher.removeWatch(e.first);
	}
	ShaderLoader::instance = nullptr;
}

void ShaderLoader::deleteCache(){
		std::filesystem::path cachePath = std::filesystem::absolute(std::filesystem::path("shaderCache"));
		std::cout <<"Deleting shader cache: " <<cachePath <<std::endl;
		std::filesystem::remove_all(cachePath);
}

Shader ShaderLoader::load(const char *computeFilePath){
	return load({computeFilePath}, {GL_COMPUTE_SHADER});
}
Shader ShaderLoader::load(const char* vertexFilePath, const char* fragmentFilePath){
	return load({vertexFilePath, fragmentFilePath}, {GL_VERTEX_SHADER, GL_FRAGMENT_SHADER});

}
Shader ShaderLoader::load(const char* vertexFilePath, const char* geometryFilePath, const char* fragmentFilePath){
	return load({vertexFilePath, geometryFilePath, fragmentFilePath},
			{GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER});
}
Shader ShaderLoader::load(const char* vertexFilePath, const char* tessellationControlFilePath, const char* tessellationEvaluationFilePath, const char* geometryFilePath, const char* fragmentFilePath){
	return load({vertexFilePath, tessellationControlFilePath, tessellationEvaluationFilePath, geometryFilePath, fragmentFilePath},
			{GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER});
}
Shader ShaderLoader::load(const std::vector<std::string>& localPaths, std::vector<GLenum> types){
	Shader shader;

	ShaderLoader& loader = *ShaderLoader::instance;

	shader.data = loader.loadShaderData(localPaths, types, loader.loadingOrder);
	loader.loadingOrder++;

	if(!shader.data.compiledSuccessfully){
		std::cout <<"Shader compile error" <<std::endl;
		exit(-1);
	}else{
		for(auto& it : shader.data.sources){
			loader.setListener(it.second.path, &shader);
		}
	}

	return shader;
}

void ShaderLoader::checkAndReplace(
		std::string &contents,
		std::string filePath,
		std::unordered_set<std::string>& referenced_includes) {

	std::string dir = filePath.substr(0, filePath.find_last_of("\\/"));

    auto words_begin =
        std::sregex_iterator(contents.begin(), contents.end(), re);
    auto words_end = std::sregex_iterator();

	std::string result;
	result.reserve(contents.size() * 2);

	int last_pos = 0;

    for (std::sregex_iterator i = words_begin; i != words_end; ++i) {
		std::smatch match = *i;
		std::string match_str = match.str();

		int m_begin = (int)match.position(0);
		int m_length = (int)match.length(0);
//		std::cout <<m_begin <<", " <<m_length <<std::endl;

		result += contents.substr(last_pos, m_begin - last_pos);

		if(match_str == "#include"){

			auto start = contents.find('"', m_begin + m_length);
			auto end = contents.find('"', start+1);

            if(start == contents.npos || end == contents.npos){
                // bad include
                auto line_end = contents.find('\n', m_begin + m_length);

                std::cout <<"Skipped malformed include: " <<contents.substr(m_begin, line_end - m_begin) <<std::endl;
                std::cout <<"Only relative includes with quotes are accepted." <<std::endl;
                std::cout <<"In file: " <<filePath <<std::endl;

                last_pos = line_end + 1; // Remove the faulty include
            }else{
                last_pos = end + 1;

                std::string path = contents.substr(start+1, end-start-1);
                std::filesystem::path p = std::filesystem::path(path);

                if(p.is_relative()){
                    path = dir + "/" + path;
                    p = std::filesystem::path(path);
                }
                try {
                    path = std::filesystem::canonical(p).string();
                } catch(const std::exception& ex) {
                    std::cout << "Canonical path for " << p << " threw exception:\n"
                              << ex.what()
                              <<"\nwhile processing " <<filePath << std::endl;
                    exit(-1);
                }
                std::replace(path.begin(), path.end(), '\\', '/');

                if(this->headers.find(path) == this->headers.end()){
                    throw "Error while including " + path + " by " + filePath + ", included file is not yet defined.";
                }

                if(path[0] == '/'){
                    result += "#include \"" + path + "\"";
                }else{
                    result += "#include \"/" + path + "\""; //windows
                }

                referenced_includes.insert(path);
            }

		}else{
			result += replacements[match_str];

			last_pos = m_begin + m_length;
		}

//		std::cout <<match_str <<std::endl;
	}

	result += contents.substr(last_pos, std::string::npos);
	contents = result;

	if(false){
		//output the preprocessed shader
		std::string path = std::regex_replace(filePath, std::regex("resources/shaders"), "preprocessor");
		std::string dirpath = path.substr(0, path.find_last_of("\\/"));
		std::filesystem::create_directories(dirpath);
		std::ofstream output(path);
		output <<contents;
	}

}

std::string ShaderLoader::loadFile(
		const std::string& path,
		std::unordered_set<std::string>& referenced_includes){
	std::ifstream f(path);
	if (!f.is_open()) {
		std::cout << "Couldn't find " << path << std::endl;
		std::cout << "Last dir searched: " << std::filesystem::current_path() << "/" << path << std::endl;
		exit(EXIT_FAILURE);
	}

	std::string contents;
	{
		std::stringstream ss;
		std::string line;
		while(std::getline(f, line)){
			ss << line <<"\n";
		}
		contents = ss.str();
	}
	if(!path.ends_with("GLSLDefines.h")){ // GLSLDefines.h is a special case
		checkAndReplace(contents, path, referenced_includes);
	}

	return contents;
}

ShaderData ShaderLoader::loadShaderData(const std::vector<std::string>& localPaths, std::vector<GLenum> types, int loadingOrder){
	assert(localPaths.size() == types.size());
	ShaderData data;

	bool cached = true;
	for(int i=0; i<(int)localPaths.size(); i++){
		std::filesystem::path p = std::filesystem::path(std::string("resources/shaders/") + localPaths[i]);
		std::string path = std::filesystem::absolute(p).string();
		std::replace(path.begin(), path.end(), '\\', '/');

		ShaderSource source = loadSource(path, localPaths[i], types[i], loadingOrder);
		cached &= source.isCached;

		data.loadingOrder = loadingOrder;
		data.recursive_includes.insert(source.recursive_includes.begin(), source.recursive_includes.end());
		data.sources_paths.insert(source.path);
		data.sources[types[i]] = std::move(source);

	}


	data.programID = glCreateProgram();
	const auto getLog = [&data, this](const std::string file_path){
		GLint sizeNeeded = 0;
		glGetProgramiv(data.programID, GL_INFO_LOG_LENGTH, &sizeNeeded);
		if(sizeNeeded > 0){
			std::vector<char> buff(sizeNeeded);
			glGetProgramInfoLog(data.programID, sizeNeeded, NULL, buff.data());
            std::string log_msg = std::string(buff.begin(), buff.end());

            // Scan the log message to replace 0(__LINE__) with file_path(__LINE__)
            auto words_begin =
                    std::sregex_iterator(log_msg.begin(), log_msg.end(), replace_err_line_with_path);
            auto words_end = std::sregex_iterator();

            std::string result;
            result.reserve(log_msg.size() * 2);

            int last_pos = 0;
            for (std::sregex_iterator i = words_begin; i != words_end; ++i) {
                std::smatch match = *i;
                result += log_msg.substr(last_pos, match.position(0) - last_pos);
                result += file_path;
                last_pos = match.position(0) + 1;
            }
            result += log_msg.substr(last_pos, log_msg.npos - last_pos);

            std::cout << result << std::endl;
		}
	};

	std::filesystem::path cacheLoc = std::filesystem::absolute("shaderCache/" + this->cacheDirectory + "/" +
			std::to_string(loadingOrder) + "/cache.bin");

	if(cached && std::filesystem::exists(cacheLoc)){
        if(!Silent) std::cout << "Reading Cached Shader " << cacheLoc << std::endl;

		std::ifstream cache(cacheLoc.c_str(), std::ios::binary);

		int length;
		GLenum binaryFormat;
		cache.read((char*)&length, 4);
		cache.read((char*)&binaryFormat, 4);
		std::vector<char> buff(length);
		cache.read(buff.data(), length);

		// get the blob
		glProgramBinary(data.programID, binaryFormat, buff.data(), length);

		// check link status

		GLint linkRes = 0;
		glGetProgramiv(data.programID, GL_LINK_STATUS, &linkRes);
		if (linkRes == GL_TRUE) {
			data.compiledSuccessfully = true;
			return data; // all good
		}
	}

	bool success = true;
	for(auto& t : data.sources){
		success &= compileSource(t.second);
		if(!success)break;
	}

	if(success){

		for(const auto& t : data.sources){
			glAttachShader(data.programID, t.second.id);
		}
		glLinkProgram(data.programID);

		GLint linkRes = 0;
		glGetProgramiv(data.programID, GL_LINK_STATUS, &linkRes);
        std::string p = data.sources.find(GL_COMPUTE_SHADER) != data.sources.end() ? data.sources.find(GL_COMPUTE_SHADER)->second.path : data.sources.find(GL_VERTEX_SHADER)->second.path;
        getLog(p);
		if (linkRes == GL_FALSE) {
            std::cout << "Error while linking shader " <<p << std::endl;
			success = false;
		}

		if(success){
			GLint validateStatus = 0;
			glValidateProgram(data.programID);
			glGetProgramiv(data.programID, GL_VALIDATE_STATUS, &validateStatus);
            std::string p = data.sources.find(GL_COMPUTE_SHADER) != data.sources.end() ? data.sources.find(GL_COMPUTE_SHADER)->second.path : data.sources.find(GL_VERTEX_SHADER)->second.path;
			getLog(p);
			if (validateStatus == GL_FALSE) {
                std::cout << "Error while linking shader " <<p << std::endl;
				success = false;
			}
		}

		for(const auto& t : data.sources){
			glDetachShader(data.programID, t.second.id);
			glDeleteShader(t.second.id);
		}
	}

	if(success){
		// write the binary blob
		int length;
		glGetProgramiv(data.programID, GL_PROGRAM_BINARY_LENGTH, &length);

		std::vector<char> buff(length);
		GLenum binaryFormat;
		glGetProgramBinary(data.programID, buff.size(), &length, &binaryFormat, buff.data());

		std::filesystem::create_directories(cacheLoc.parent_path());
		std::ofstream cache(cacheLoc.c_str(), std::ios::binary);
		cache.write((char*)&length, 4);
		cache.write((char*)&binaryFormat, 4);
		cache.write(buff.data(), length);

		// write the cache of all the shaders making up that program

		for(const auto& source : data.sources){
			writeCache(source.second);
		}
	}

	data.compiledSuccessfully = success;
	return data;
}

bool ShaderLoader::compileSource(ShaderSource& source){

	std::cout << "Compiling " << source.path << std::endl;

	source.id = glCreateShader(source.type);
	const char *c_str = source.contents.c_str();
	int length = source.contents.length();
	glShaderSource(source.id, 1, &c_str, &length);

	std::vector<const char*> strings;
	strings.reserve(headers_paths.size());
	for (int i = 0; i < (int)headers_paths.size(); ++i){
		strings.push_back(headers.find(headers_paths[i])->second.gl_path.c_str());
	}

	glCompileShaderIncludeARB(source.id, this->headers_paths.size(), strings.data(), nullptr);

	GLint status = 0;
	glGetShaderiv(source.id, GL_COMPILE_STATUS, &status);
	if (status == GL_FALSE) {
		std::cout << "Error while compiling " << source.path << " :" << std::endl;
		GLint sizeNeeded = 0;
		glGetShaderiv(source.id, GL_INFO_LOG_LENGTH, &sizeNeeded);
		std::string log_msg(sizeNeeded, ' ');

		glGetShaderInfoLog(source.id, sizeNeeded, NULL, log_msg.data());

        // Scan the log message to replace 0(__LINE__) with file_path(__LINE__)
        auto words_begin =
                std::sregex_iterator(log_msg.begin(), log_msg.end(), replace_err_line_with_path);
        auto words_end = std::sregex_iterator();

        std::string result;
        result.reserve(log_msg.size() * 2);

        int last_pos = 0;
        for (std::sregex_iterator i = words_begin; i != words_end; ++i) {
            std::smatch match = *i;
            result += log_msg.substr(last_pos, match.position(0) - last_pos);
            result += source.path;
            last_pos = match.position(0) + 1;
        }
        result += log_msg.substr(last_pos, log_msg.npos - last_pos);

        std::cout << result << std::endl;

		return false;
	}

	return true;
}

ShaderSource ShaderLoader::loadSource(const std::string& path, const std::string& localPath, GLuint type, int loadingOrder){
	ShaderSource source;
	source.path = path;
	source.localPath = localPath;
	source.contents = loadFile(path, source.referenced_includes);
	source.type = type;

	for(const std::string& h : source.referenced_includes){
		const auto& r = this->headers[h].recursive_includes;
		source.recursive_includes.insert(h);
		source.recursive_includes.insert(r.begin(), r.end());
	}

	source.writeTime = std::to_string(std::filesystem::last_write_time(path).time_since_epoch().count());
	source.loadingOrder = loadingOrder;
	source.isCached = isCached(source);

	return source;
}

bool ShaderLoader::isCached(const ShaderSource& source) {
	std::filesystem::path cacheLoc = std::filesystem::absolute("shaderCache/" + this->cacheDirectory + "/" +
			std::to_string(source.loadingOrder) + "/" + source.localPath);

//	std::cout <<"Searching " <<cacheLoc <<std::endl;

	std::unordered_map<std::string, std::string> map;
	if(std::filesystem::exists(cacheLoc)){
		std::stringstream ss;
		std::ifstream input(cacheLoc.c_str());
		std::string line;
		while(std::getline(input, line)){
			ss << line <<"\n";
		}

		std::string wholeFile = ss.str();
		if(!wholeFile.starts_with(source.contents)){
			return false; // check that the contents haven't changed
		}
		wholeFile = wholeFile.substr(source.contents.length(), wholeFile.length() - source.contents.length());

		// get the list of included files + write time
		ss.clear();
		ss = std::stringstream(wholeFile);
		while(std::getline(ss, line)){
			std::stringstream ss2 = std::stringstream(line);
			std::string path;
			std::string date;
			ss2 >> path >> date;
			map[path] = date;
		}
	}else{
		return false;
	}


	if(map.size() != source.recursive_includes.size()){// must have the same number of includes
		return false;
	}

	for(const auto& it : map){//all cached includes must be in the current list of includes
		if(source.recursive_includes.find(it.first) == source.recursive_includes.end()){
			return false;
		}
	}

	for(const std::string& s : source.recursive_includes){
		if(map.find(s) == map.end()){// all includes must be in the cached includes
			return false;
		}

		//check the write time
		if(map.find(s)->second != this->headers.find(s)->second.writeTime){
			return false;
		}
	}

	return true;
}

void ShaderLoader::writeCache(const ShaderSource& source){
	std::filesystem::path cacheLoc = std::filesystem::absolute("shaderCache/" + this->cacheDirectory + "/" +
			std::to_string(source.loadingOrder) + "/" + source.localPath);

//	std::cout <<"Writing cache to " <<std::endl;
//	std::cout <<cacheLoc <<std::endl;

	std::filesystem::create_directories(cacheLoc.parent_path());
	std::ofstream output(cacheLoc.c_str());
	output <<source.contents;

	for(const std::string& include : source.recursive_includes){
		output <<include <<" " <<this->headers.find(include)->second.writeTime <<'\n';
	}

	output.close();
}

ShaderHeader ShaderLoader::loadHeader(const std::string& path){
	ShaderHeader header;
	header.path = path;

	if(!Silent) std::cout <<"Loading GL header " <<path <<std::endl;

	header.contents = loadFile(path, header.referenced_includes);

	header.gl_path = path[0] != '/' ? "/" + path : path;
	if(glIsNamedStringARB(-1, header.gl_path.c_str())){
		glDeleteNamedStringARB(-1, header.gl_path.c_str());
	}
	glNamedStringARB(GL_SHADER_INCLUDE_ARB, -1, header.gl_path.c_str(), -1, header.contents.c_str());

	std::string includeName = std::filesystem::path(path).filename().string();
	std::filesystem::path cacheLoc = std::filesystem::absolute("shaderCache/" + this->cacheDirectory + "/common/" + includeName);

	bool cached = false;
	if(std::filesystem::exists(cacheLoc)){
		std::stringstream ss;
		std::ifstream input(cacheLoc.c_str());
		std::string line;
		while(std::getline(input, line)){
			ss << line <<"\n";
		}
		cached = ss.str() == header.contents;
	}

	if(!cached){
		std::filesystem::create_directories(cacheLoc.parent_path());
		std::ofstream output(cacheLoc.c_str());
		output <<header.contents;
		output.close();
	}

	header.writeTime = std::to_string(std::filesystem::last_write_time(cacheLoc).time_since_epoch().count());

	for(const std::string& h : header.referenced_includes){
		const auto& r = this->headers[h].recursive_includes;
		header.recursive_includes.insert(h);
		header.recursive_includes.insert(r.begin(), r.end());
	}

	if(!cached){
		std::cout <<path <<" is out of sync with the cache." <<std::endl;
	}else{
//		std::cout <<path <<" hasn't been modified." <<std::endl;
	}

	return header;
}

void ShaderLoader::loadHeaders(const std::vector<std::string>& headerNames,
		const std::unordered_map<std::string, std::string>& replacements, const std::regex& re) {
	this->replacements = replacements;
	this->re = re;
	this->headers_paths.clear();
	this->headers.clear();
	this->shaders.clear();
	this->loadingOrder = 0;

	for(std::string path : headerNames){
		std::filesystem::path p = std::filesystem::path(path);
		path = std::filesystem::absolute(p).string();
		std::replace(path.begin(), path.end(), '\\', '/');

		this->headers_paths.push_back(path);
		this->headers[path] = loadHeader(path);
	}


}



void ShaderLoader::update(){

	for(const FW::WatchID& watchid : updatedFiles){
		if(!watchedFiles.contains(watchid)){
			std::cout <<"Error, an untracted file has been modified." <<std::endl;
			continue;
		}
		Entry& e = watchedFiles.find(watchid)->second;

		std::cout <<"Change detected on " <<e.path <<std::endl;

		for(int i=0; i<(int)headers_paths.size(); i++){
			ShaderHeader& header = headers[headers_paths[i]];
			if(header.path == e.path || header.recursive_includes.contains(e.path)){
				header = loadHeader(header.path); // reload the header
			}
		}
		for(auto& it : shaders){
			ShaderData& data = it.second->data;

			if(data.sources_paths.contains(e.path) || data.recursive_includes.contains(e.path)){
				std::vector<std::string> paths;
				std::vector<GLenum> types;
				for(auto& it2 : data.sources){
					paths.push_back(it2.second.localPath);
					types.push_back(it2.second.type);
				}
				ShaderData newData = loadShaderData(paths, types, data.loadingOrder);

				if(newData.compiledSuccessfully){
					data = newData;
					it.second->init_uniforms(it.second->uniforms_names);
				}
			}
		}


	}
	updatedFiles.clear();

	fileWatcher.update();
}

void ShaderLoader::handleFileAction(FW::WatchID watchid, const std::string &dir,
		const std::string &filename, FW::Action action) {

	if(action == FW::Action::Modified){
		updatedFiles.insert(watchid);
	}

}

Shader::Shader() {
}

Shader::~Shader() {
	glUseProgram(0);
	glDeleteProgram(data.programID);
	data.programID = 0;

	for(auto& it : data.sources){
		ShaderLoader::instance->setListener(it.second.path, nullptr);
	}
}

void Shader::start() const {
	glUseProgram(data.programID);
}

void Shader::stop() const {
	glUseProgram(0);
}

void Shader::bindVertexAttribute(GLuint attribute,
		const char *variableName) {
	glBindAttribLocation(data.programID, attribute, variableName);
}

void Shader::bindFragDataLocation(GLuint colorAttachment,
		const char *variableName) {
	glBindFragDataLocation(data.programID, colorAttachment, variableName);
}

void Shader::connectTextureUnit(const std::string &sampler_name,
		GLint value) {
	loadInt(sampler_name, value);
}

GLint Shader::findUniformLoc(const std::string& name) const {
	const auto& it = uniforms.find(name);
	if (it == end(uniforms)) {
		throw std::string("Error, unknown uniform variable name: ") + std::string(name);
	}
	return it->second;
}

GLint Shader::getUniformLocation(const char *variableName) {
	return glGetUniformLocation(data.programID, variableName);
}

void Shader::loadInt(const std::string &name, GLint value) const {
	glUniform1i(findUniformLoc(name), value);
}

void Shader::loadIntv(const std::string& name, GLint* values, int count) const{
	glUniform1iv(findUniformLoc(name), count, values);
}

void Shader::loadInt(const std::string &name, GLuint value) const {
	glUniform1ui(findUniformLoc(name), value);
}

void Shader::loadFloat(const std::string &name, float value) const {
	glUniform1f(findUniformLoc(name), value);
}

void Shader::loadVec2(const std::string &name, glm::vec2 v) const {
	glUniform2f(findUniformLoc(name), v[0], v[1]);
}

void Shader::loadiVec2(const std::string &name, glm::ivec2 v) const {
	glUniform2i(findUniformLoc(name), v[0], v[1]);
}

void Shader::loaduVec2(const std::string &name, glm::uvec2 v) const {
	glUniform2ui(findUniformLoc(name), v[0], v[1]);
}

void Shader::loadVec3(const std::string &name, glm::vec3 v) const {
	glUniform3f(findUniformLoc(name), v[0], v[1], v[2]);
}

void Shader::loadiVec3(const std::string &name, glm::ivec3 v) const {
	glUniform3i(findUniformLoc(name), v[0], v[1], v[2]);
}

void Shader::loaduVec3(const std::string &name, glm::uvec3 v) const {
	glUniform3ui(findUniformLoc(name), v[0], v[1], v[2]);
}

void Shader::loadVec4(const std::string &name, glm::vec4 v) const {
	glUniform4f(findUniformLoc(name), v[0], v[1], v[2], v[3]);
}

void Shader::loadiVec4(const std::string &name, glm::ivec4 v) const {
	glUniform4i(findUniformLoc(name), v[0], v[1], v[2], v[3]);
}

void Shader::loaduVec4(const std::string &name, glm::uvec4 v) const {
	glUniform4ui(findUniformLoc(name), v[0], v[1], v[2], v[3]);
}

void Shader::loadMat3(const std::string& name, glm::mat3 mat) const{
	static float buffer[9];

	for (int x = 0; x < 3; x++) {
		for (int y = 0; y < 3; y++) {
			buffer[3 * x + y] = mat[x][y];
		}
	}

	glUniformMatrix3fv(findUniformLoc(name), 1,
	GL_FALSE, (const GLfloat*) &buffer);
}
void Shader::loadMat4(const std::string &name, glm::mat4x4 mat) const {
	static float buffer[16];

	for (int x = 0; x < 4; x++) {
		for (int y = 0; y < 4; y++) {
			buffer[4 * x + y] = mat[x][y];
		}
	}

	glUniformMatrix4fv(findUniformLoc(name), 1,
	GL_FALSE, (const GLfloat*) &buffer);
}

void Shader::loadUInt64(const std::string &name, GLuint64 value) const {
	glUniform1ui64ARB(findUniformLoc(name), value);
}

void Shader::loadHandle(const std::string &name, GLuint64 value) const {
	glUniformHandleui64ARB(findUniformLoc(name), value);
}

void Shader::init_uniforms(const std::vector<std::string> &names) {
	start();
	for (const std::string &name : names) {
		GLint loc = getUniformLocation(name.c_str());

		if (loc == -1) {
			std::cout << "Uniform location of " << name << " = " << loc
					<< std::endl;
			std::cout
					<< " 	--> The uniform variable name is either incorrect or the uniform variable is not used"
					<< std::endl;
			uniforms[name] = loc;
		} else {
			uniforms[name] = loc;
		}

	}
	stop();
	uniforms_names = names;

}

} /* namespace RenderingBase */
