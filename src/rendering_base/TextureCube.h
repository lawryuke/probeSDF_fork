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

#ifndef RENDERING_BASE_TEXTURECUBE_H_
#define RENDERING_BASE_TEXTURECUBE_H_

#include "openglObjects.h"

#include "Texture2D.h"
#include "Introspection.h"
#include <fstream>

class TextureCube {
public:
	TextureCube(int width, int height, GLenum internalFormat, GLenum format, GLenum type,
			bool clear, int mipmaps, bool asArray=false, std::vector<void*> data = std::vector<void*>(6)) :
		width(width), height(height), internalFormat(internalFormat), format(format), type(type), isArray(asArray)
	{

		if(isArray){
			glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &ID);
			RenderingBase::Introspection::addTexture(ID);
			glTextureStorage3D(ID, mipmaps, internalFormat, width, height, 6);
		}else{
			glCreateTextures(GL_TEXTURE_CUBE_MAP, 1, &ID);
			RenderingBase::Introspection::addTexture(ID);
			glTextureStorage2D(ID, mipmaps, internalFormat, width, height);
		}

		if(clear){
			glClearTexImage(ID, 0, format, type, data[0]);
		}else {
			for(int face=0; face<6; face++){
				if(data[face]){
					glTextureSubImage3D(ID, 0, 0, 0, face, width, height, 1, format, type, data[face]);
				}
			}
		}

		setFilter(GL_NEAREST, GL_NEAREST);
		setWrapMode(GL_CLAMP_TO_EDGE);

		if(mipmaps > 1){
			glGenerateTextureMipmap(ID);
		}

	}

	static TextureCube fromFiles(std::string paths[6], int mipmaps){

		typedef RenderingBase::Texture2D::TextureData TexData;

		std::vector<std::unique_ptr<TexData>> data;
		std::vector<void*> data_ptrs = std::vector<void*>(6);

		int width, height;
		GLenum internalFornat, format, type;

		for(int face=0; face<6; face++){
			data.emplace_back(std::make_unique<TexData>(RenderingBase::Texture2D::readTextureData(paths[face], false)));
			data_ptrs[face] = data[face]->data.get();

			if(face == 0){
				width = data[face]->width;
				height = data[face]->height;
				internalFornat = data[face]->internalFormat;
				format = data[face]->format;
				type = data[face]->type;
			}else{
				bool ok = true;
				ok |= width == data[face]->width;
				ok |= height == data[face]->height;
				ok |= internalFornat == data[face]->internalFormat;
				ok |= format == data[face]->format;
				ok |= type == data[face]->type;
				if(!ok){
					throw std::string("Error while loading cubemap: all layers must have the same size, format, etc... path:") + paths[face];
				}
			}
		}

		TextureCube cube = TextureCube(width, height, internalFornat, format, type, false, mipmaps, false, data_ptrs);

		for(int face=0; face<6; face++){
			cube.paths[face] = paths[face];
		}
		return cube;
	}

	~TextureCube(){
		RenderingBase::Introspection::removeTexture(ID);
		glDeleteTextures(1, &ID);
	}

	TextureCube(const TextureCube&) = delete;
	TextureCube& operator=(const TextureCube&) = delete;
	TextureCube(TextureCube&&) = default;
	TextureCube& operator=(TextureCube&&) = default;

	void bindToTextureUnit(int unit) const{
		glBindTextureUnit(unit, ID);
	}

	void unbindFromTextureUnit(int unit) const{
		glBindTextureUnit(unit, 0);
	}

	GLuint getID() const{
		return ID;
	}

	glm::ivec2 getDims() const{
		return glm::ivec2(width, height);
	}

	int getHeight() const {
		return height;
	}

	int getWidth() const {
		return width;
	}

	size_t memUsage(int bytesPerPixel) const {
		return size_t(width) * size_t(height) * size_t(6) * bytesPerPixel;
	}

	uint64_t getImageHandle() const {
		return image_handle;
	}

	uint64_t getTextureHandle() const {
		return texture_handle;
	}

	void makeBindless(){
		texture_handle = glGetTextureHandleARB(ID);
		image_handle = glGetImageHandleARB(ID, 0, true, 0, internalFormat);
	}
	void makeTextureHandleResident(bool resident) {
		if(resident){
			glMakeTextureHandleResidentARB(texture_handle);
		}else{
			glMakeTextureHandleNonResidentARB(texture_handle);
		}
	}
	void makeImageHandleResident(bool resident, GLenum access) {
		if(resident){
			glMakeImageHandleResidentARB(image_handle, access);
		}else{
			glMakeImageHandleNonResidentARB(image_handle);
		}
	}

	GLenum getInternalFormat() const {
		return internalFormat;
	}

	GLenum getFormat() const {
		return format;
	}

	GLenum getType() const {
		return type;
	}

	bool IsArray() const{
		return isArray;
	}

	void setFilter(GLenum minFilter, GLenum magFilter) {
		glTextureParameteri(ID, GL_TEXTURE_MIN_FILTER, minFilter);
		glTextureParameteri(ID, GL_TEXTURE_MAG_FILTER, magFilter);
	}

	void setWrapMode(GLenum wrapMode){
		glTextureParameteri(ID, GL_TEXTURE_WRAP_R, wrapMode);
		glTextureParameteri(ID, GL_TEXTURE_WRAP_S, wrapMode);
		glTextureParameteri(ID, GL_TEXTURE_WRAP_T, wrapMode);
	}

//	void saveToDisk(const std::string& path);

private:
	GLuint ID = 0;
	int width = 0;
	int height = 0;
	GLenum internalFormat = 0;
	GLenum format = 0;
	GLenum type = 0;

	bool isArray = false;

	std::string paths[6];

	uint64_t texture_handle = 0;
	uint64_t image_handle = 0;
};
//
//inline void TextureCube::saveToDisk(const std::string &path) {
//	std::ofstream f;
//	f.open(path, std::ios_base::binary | std::ios_base::trunc);
//	size_t texels = width * height;
//
//	int nbytesPerTexel = 0;
//	switch(internalFormat){
//	case GL_R32I:
//	case GL_RGBA8_SNORM:
//	case GL_RGBA8:
//		nbytesPerTexel = 4;
//		break;
//	case GL_RGBA16F:
//	case GL_RG32UI:
//		nbytesPerTexel = 8;
//		break;
//	case GL_RGBA32F:
//		nbytesPerTexel = 16;
//		break;
//	default:
//		throw "Unkown texture format";
//	}
//
//	struct data{
//		int width;
//		int height;
//		int depth;
//		int internalFormat;
//		int format;
//		int type;
//		size_t buff_size;
//	} d;
//
//	d.width          = width;
//	d.height         = height;
//	d.depth          = depth;
//	d.internalFormat = internalFormat;
//	d.format         = format;
//	d.type           = type;
//	d.depth          = depth;
//	d.buff_size      = texels * nbytesPerTexel;
//
//	f.write((char*)&d, sizeof(data));
//
//	char* buff = new char[d.buff_size];
//	glGetTextureImage(ID, 0, format, type, d.buff_size, buff);
//	f.write(buff, d.buff_size);
//	delete[] buff;
//
//}

#endif /* RENDERING_BASE_TEXTURECUBE_H_ */
