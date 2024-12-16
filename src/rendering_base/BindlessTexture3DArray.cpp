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

#include "BindlessTexture3DArray.h"
#include "Introspection.h"

#include <fstream>
#include <assert.h>

BindlessTexture3DArray::BindlessTexture3DArray() : width(0), height(0), depth(0), layers(0), useCudaGLinterop(false) {

}

BindlessTexture3DArray::~BindlessTexture3DArray() {
	for(GLuint ID : IDs){
		RenderingBase::Introspection::removeTexture(ID);
	}
    if(this->useCudaGLinterop){
        for(auto& r : cuda_handles){
            RenderingBase::CudaGLInterop::unregisterImage(&r);
        }
    }
	glDeleteTextures(IDs.size(), IDs.data());
}

void BindlessTexture3DArray::init_next_layer(GLenum internalformat, GLenum format, GLenum type,
		bool clear, const void* data){
	GLuint id = 0;
	glGenTextures(1, &id);
	RenderingBase::Introspection::addTexture(id);
	glBindTexture(GL_TEXTURE_3D, id);
	glTexStorage3D(GL_TEXTURE_3D, 1, internalformat, width, height, depth);
	glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindTexture(GL_TEXTURE_3D, 0);

	if(clear){
		glClearTexImage(id, 0, format, type, data);
	}else if(data){
		glTextureSubImage3D(id, 0, 0, 0, 0, width, height, depth, format, type, data);
	}

	glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, minFilter);
	glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, magFilter);
	glTextureParameteri(id, GL_TEXTURE_WRAP_R, wrapMode);
	glTextureParameteri(id, GL_TEXTURE_WRAP_S, wrapMode);
	glTextureParameteri(id, GL_TEXTURE_WRAP_T, wrapMode);

    if(useCudaGLinterop){
        cuda_handles.push_back(RenderingBase::CudaGLInterop::registerImage(id, GL_TEXTURE_3D));
    }

	uint64_t texHandle = glGetTextureHandleARB(id);
	uint64_t imgHandle = glGetImageHandleARB(id, 0, true, 0, internalformat);

	IDs.push_back(id);
	texture_handles.push_back(texHandle);
	image_handles.push_back(imgHandle);
	internalformats.push_back(internalformat);
	formats.push_back(format);
	types.push_back(type);
}

void BindlessTexture3DArray::init(int width, int height, int depth, bool useCudaGLinterop){
	for(GLuint ID : IDs){
		RenderingBase::Introspection::removeTexture(ID);
	}
    if(this->useCudaGLinterop){
        for(auto& r : cuda_handles){
            RenderingBase::CudaGLInterop::unregisterImage(&r);
        }
    }
    glDeleteTextures(IDs.size(), IDs.data());

	this->width = width;
	this->height = height;
	this->depth = depth;
	this->layers = 0;
    this->useCudaGLinterop = useCudaGLinterop;

	IDs.clear();
    cuda_handles.clear();
	texture_handles.clear();
	image_handles.clear();
	internalformats.clear();
	formats.clear();
	types.clear();

}

void BindlessTexture3DArray::clear(const void* data){
	for(int i=0; i<layers; i++){
		glClearTexImage(IDs.at(i), 0, formats.at(i), types.at(i), data);
	}
}

void BindlessTexture3DArray::grow(GLenum internalformat,
		GLenum format,
		GLenum type, bool clear, const void* data){
	init_next_layer(internalformat, format, type, clear, data);
	layers++;
}

void BindlessTexture3DArray::makeTextureHandlesResident(bool resident) {
	for(int i=0; i<layers; i++){
		if(IDs.at(i) == 0){
			continue;//skip deallocated layers
		}
		if(resident){
			glMakeTextureHandleResidentARB(texture_handles.at(i));
		}else{
			glMakeTextureHandleNonResidentARB(texture_handles.at(i));
		}
	}
}

void BindlessTexture3DArray::makeImageHandlesResident(bool resident, GLenum access) {
	for(int i=0; i<layers; i++){
		if(IDs.at(i) == 0){
			continue;//skip deallocated layers
		}
		if(resident){
			glMakeImageHandleResidentARB(image_handles.at(i), access);
		}else{
			glMakeImageHandleNonResidentARB(image_handles.at(i));
		}
	}
}

void BindlessTexture3DArray::setFilter(GLenum minFilter, GLenum magFilter) {
	this->minFilter = minFilter;
	this->magFilter = magFilter;
}

void BindlessTexture3DArray::setWrapMode(GLenum wrapMode){
	this->wrapMode = wrapMode;
}

void BindlessTexture3DArray::loadFromDisk(const std::string& path){
	std::ifstream f;
	f.open(path, std::ios_base::binary);
	loadFromDisk(f);
}
void BindlessTexture3DArray::loadFromDisk(std::ifstream& f){
	int width, height, depth, layers, minFilter, magFilter, wrapMode;
    bool useCudaGLinterop;

	f.read((char*)&width, sizeof(int));
	f.read((char*)&height, sizeof(int));
	f.read((char*)&depth, sizeof(int));
	f.read((char*)&layers, sizeof(int));
	f.read((char*)&minFilter, sizeof(int));
	f.read((char*)&magFilter, sizeof(int));
    f.read((char*)&wrapMode, sizeof(int));
    f.read((char*)&useCudaGLinterop, sizeof(bool));

	this->init(width, height, depth, useCudaGLinterop);
	setFilter(minFilter, magFilter);
	setWrapMode(wrapMode);

	auto internalformats = std::vector<GLenum>(layers);
	auto formats = std::vector<GLenum>(layers);
	auto types = std::vector<GLenum>(layers);
	auto buff_sizes = std::vector<size_t>(layers);

	for(int i=0; i<layers; i++){
		f.read((char*)&internalformats[i], sizeof(int));
		f.read((char*)&formats[i], sizeof(int));
		f.read((char*)&types[i], sizeof(int));
		f.read((char*)&buff_sizes[i], sizeof(size_t));
	}

	size_t texels = width * height * depth;

	for(int i=0; i<layers; i++){
		char* buff = new char[buff_sizes[i]];
		f.read(buff, buff_sizes[i]);
		this->grow(internalformats[i], formats[i], types[i], false, buff);
		delete[] buff;
	}
}

void BindlessTexture3DArray::saveToDisk(const std::string &path, bool override, GLenum overridenType, GLenum overridenInternalFormat) {
	std::ofstream f;
	f.open(path, std::ios_base::binary | std::ios_base::trunc);
	saveToDisk(f, override, overridenType, overridenInternalFormat);
}

void BindlessTexture3DArray::saveToDisk(std::ofstream& f, bool override, GLenum overridenType, GLenum overridenInternalFormat) {
	size_t texels = width * height * depth;
	std::vector<size_t> buff_sizes;

	f.write((const char*)&width, sizeof(int));
	f.write((const char*)&height, sizeof(int));
	f.write((const char*)&depth, sizeof(int));
	f.write((const char*)&layers, sizeof(int));
	f.write((const char*)&minFilter, sizeof(int));
	f.write((const char*)&magFilter, sizeof(int));
    f.write((const char*)&wrapMode, sizeof(int));
    f.write((const char*)&useCudaGLinterop, sizeof(bool));

	for(int i=0; i<layers; i++){
		const int nbytesPerTexel = RenderingBase::getBytesPerTexel(override ? overridenInternalFormat : internalformats[i]);
		buff_sizes.push_back(texels * nbytesPerTexel);
		f.write((const char*)&(override ? overridenInternalFormat : internalformats[i]), sizeof(int));
		f.write((const char*)&formats[i], sizeof(int));
		f.write((const char*)&(override ? overridenType : types[i]), sizeof(int));
		f.write((const char*)&buff_sizes[i], sizeof(size_t));
	}

	for(int i=0; i<layers; i++){
		char* buff = new char[buff_sizes[i]];
		glGetTextureImage(IDs[i], 0, formats[i], override ? overridenType : types[i], buff_sizes[i], buff);
		f.write(buff, buff_sizes[i]);
		delete[] buff;
	}
}

