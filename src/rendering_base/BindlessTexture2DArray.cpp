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

#include "BindlessTexture2DArray.h"
#include "Introspection.h"

BindlessTexture2DArray::BindlessTexture2DArray() : width(0), height(0), layers(0), internalformat(0) {

}

BindlessTexture2DArray::~BindlessTexture2DArray() {
	for(GLuint ID : IDs){
		RenderingBase::Introspection::removeTexture(ID);
	}
	glDeleteTextures((int)IDs.size(), IDs.data());
}

void BindlessTexture2DArray::init(int width, int height, int layers,
		GLenum internalformat) {
	assert(layers >= 0);
	for(GLuint ID : IDs){
		RenderingBase::Introspection::removeTexture(ID);
	}
	glDeleteTextures((int)IDs.size(), IDs.data());

	IDs = std::vector<GLuint>(layers);
	texture_handles = std::vector<uint64_t>();
	image_handles = std::vector<uint64_t>();

	this->width = width;
	this->height = height;
	this->layers = layers;
	this->internalformat = internalformat;

	for(int i=0; i<layers; i++){
		glGenTextures(1, &IDs.at(i));
		RenderingBase::Introspection::addTexture(IDs.at(i));

		glBindTexture(GL_TEXTURE_2D, IDs.at(i));
		glTexStorage2D(GL_TEXTURE_2D, 1, internalformat, width, height);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindTexture(GL_TEXTURE_2D, 0);

		uint64_t texHandle = glGetTextureHandleARB(IDs.at(i));
		uint64_t imgHandle = glGetImageHandleARB(IDs.at(i), 0, false, 0, internalformat);

		texture_handles.push_back(texHandle);
		image_handles.push_back(imgHandle);
	}

}

void BindlessTexture2DArray::makeTextureHandlesResident(bool resident) {
	for(int i=0; i<layers; i++){
		if(resident){
			glMakeTextureHandleResidentARB(texture_handles.at(i));
		}else{
			glMakeTextureHandleNonResidentARB(texture_handles.at(i));
		}
	}
}

void BindlessTexture2DArray::makeImageHandlesResident(bool resident, GLenum access) {
	for(int i=0; i<layers; i++){
		if(resident){
			glMakeImageHandleResidentARB(image_handles.at(i), access);
		}else{
			glMakeImageHandleNonResidentARB(image_handles.at(i));
		}
	}
}



