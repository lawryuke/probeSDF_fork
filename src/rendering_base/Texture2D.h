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

#ifndef SRC_TEXTURE2D_H_
#define SRC_TEXTURE2D_H_

#include "../opengl_loader/glad/glad.h"
#include "../../resources/shaders/common/HandleTypes.h"
#include <string>
#include <iostream>
#include <memory>
#include <functional>

#include "Introspection.h"
#include "openglObjects.h"
#include "CudaGLInterop.h"

namespace RenderingBase {

class Texture2D {
public:
	struct TextureData{
		typedef std::unique_ptr<unsigned char, std::function<void(unsigned char*)>> data_ptr;

		std::string path;
		int width = 0, height = 0;
		GLenum internalFormat = GL_RGBA8;
		GLenum format = GL_RGBA;
		GLenum type = GL_UNSIGNED_BYTE;
		data_ptr data = nullptr;

		TextureData() = default;
		TextureData(TextureData&&) = default;
		TextureData(const std::string& path, int width, int height,
				GLenum internalFormat, GLenum format, GLenum type, data_ptr&& data);
		TextureData& operator=(TextureData&&) = default;
		virtual ~TextureData();

		TextureData emptyCopy() const;
		bool sameSizeAndInternalFormat(const TextureData& other) const;

		static data_ptr NonOwningPtr(const void* data){
			return data_ptr((unsigned char*)data, [](unsigned char* ptr){

			});
		}

	};
	static TextureData readTextureData(const std::string& path, bool Hflip, int req_channels = 4);

	Texture2D(const std::string& path, bool Hflip, int mipmaps=1, bool useCudaGLinterop=false);
	Texture2D(const TextureData& data, bool empty=false, int mipmaps=1, bool useCudaGLinterop=false);
	Texture2D(const std::string& path, const void* data, int width, int height,
			GLenum internalFormat,
			GLenum format, GLenum dataType, bool clear, bool useCudaGLinterop=false);

	virtual ~Texture2D();

    Texture2D(std::ifstream& f);
	Texture2D(const Texture2D&) = delete;
	Texture2D(Texture2D&&) = delete;
	Texture2D& operator=(const Texture2D&) = delete;
	Texture2D& operator=(Texture2D&&) = delete;

	void bindToTextureUnit(int textureUnit) const {
		if (ID == 0) {
			std::cerr << "Error, trying to bind a non-existent texture"
					<< std::endl;
		} else {
			glBindTextureUnit(textureUnit, ID);
		}
	}

	void unbindFromTextureUnit(int textureUnit) const {
		glBindTextureUnit(textureUnit, 0);
	}

	const std::string& getPath() const{
		return data.path;
	}

	GLuint getID() const{
		return ID;
	}

	int getWidth() const{
		return data.width;
	}

	int getHeight() const{
		return data.height;
	}

	glm::ivec2 getSize() const{
		return glm::ivec2(data.width, data.height);
	}

	const TextureData& getData() const{
		return data;
	}

	void saveToDisk(const std::string& path, int nrChannels=4) const;
	std::function<void()> saveToDiskLater(const std::string& path, int nrChannels=4) const;
    void saveToDisk(std::ofstream& f, bool override=false, GLenum overridenType=0, GLenum overridenInternalFormat=0);
	unsigned char* getTextureData(const std::string& path, int nrChannels=4) const;
	static void saveEXR(const unsigned char* buff, int width, int height, std::string path, GLenum format);

	uint64_t getImageHandle() const {
		return image_handle;
	}

	uint64_t getTextureHandle() const {
		return tex_handle;
	}

	texture_handle getHandles() const{
		return texture_handle{tex_handle, image_handle};
	}

    cudaGraphicsResource_t& getCudaHandle() {
        return cuda_handle;
    }

	size_t memUsage() const {
		return size_t(data.width) * size_t(data.height) * getBytesPerTexel(data.internalFormat);
	}

	void makeBindless(){
		tex_handle = glGetTextureHandleARB(ID);
		image_handle = glGetImageHandleARB(ID, 0, false, 0, data.internalFormat);
	}
	void makeTextureHandleResident(bool resident){
		if(resident){
			glMakeTextureHandleResidentARB(tex_handle);
		}else{
			glMakeTextureHandleNonResidentARB(tex_handle);
		}
	}
	void makeImageHandleResident(bool resident, GLenum access){
		if(resident){
			glMakeImageHandleResidentARB(image_handle, access);
		}else{
			glMakeImageHandleNonResidentARB(image_handle);
		}
	}

	void clear(void* ptr, GLenum type){
		glClearTexImage(ID, 0, data.format, type, ptr);
	}

    cudaSurfaceObject_t getCudaSurfObj() const{
        return surfObj;
    }

	void setFilter(GLenum minFilter, GLenum magFilter);
	void setWrapMode(GLenum wrapMode);

private:
	TextureData data;
	GLuint ID = 0;
	uint64_t tex_handle = 0;
	uint64_t image_handle = 0;
    bool useCudaGLinterop = false;
    cudaGraphicsResource_t cuda_handle = nullptr;
    cudaSurfaceObject_t surfObj = 0;
};

}

#endif /* SRC_TEXTURE2D_H_ */
