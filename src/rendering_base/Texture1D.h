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

#ifndef SEQUENCE_TEXTURE1D_H_
#define SEQUENCE_TEXTURE1D_H_

#include "openglObjects.h"
#include "Introspection.h"

class Texture1D {
public:
	Texture1D(int width, GLenum internalFormat) :
		width(width), internalFormat(internalFormat)
	{
		glGenTextures(1, &ID);
		RenderingBase::Introspection::addTexture(ID);
		glBindTexture(GL_TEXTURE_1D, ID);
		glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexStorage1D(GL_TEXTURE_1D, 1, internalFormat, width);
		glBindTexture(GL_TEXTURE_1D, 0);
	}
	~Texture1D(){
		RenderingBase::Introspection::removeTexture(ID);
		glDeleteTextures(1, &ID);
	}
	Texture1D(const Texture1D&) = delete;
	Texture1D& operator=(const Texture1D&) = delete;

	void bind() const{
		glBindTexture(GL_TEXTURE_1D, ID);
	}

	void unbind() const{
		glBindTexture(GL_TEXTURE_1D, 0);
	}

	void bindToTextureUnit(int unit) const{
		glActiveTexture(GL_TEXTURE0 + unit);
		glBindTexture(GL_TEXTURE_1D, ID);
	}

	void unbindFromTextureUnit(int unit) const{
		glActiveTexture(GL_TEXTURE0 + unit);
		glBindTexture(GL_TEXTURE_1D, 0);
	}

	GLuint getID() const{
		return ID;
	}

	int getWidth() const {
		return width;
	}

	uint64_t getImageHandle() const {
		return image_handle;
	}

	uint64_t getTextureHandle() const {
		return texture_handle;
	}

	void makeBindless(){
		texture_handle = glGetTextureHandleARB(ID);
		image_handle = glGetImageHandleARB(ID, 0, false, 0, internalFormat);
	}
	void makeTextureHandleResident(bool resident){
		if(resident){
			glMakeTextureHandleResidentARB(texture_handle);
		}else{
			glMakeTextureHandleNonResidentARB(texture_handle);
		}
	}
	void makeImageHandleResident(bool resident, GLenum access){
		if(resident){
			glMakeImageHandleResidentARB(image_handle, access);
		}else{
			glMakeImageHandleNonResidentARB(image_handle);
		}
	}

private:
	GLuint ID = 0;
	int width;
	GLenum internalFormat;
	uint64_t texture_handle = 0;
	uint64_t image_handle = 0;
};

#endif /* SEQUENCE_TEXTURE1D_H_ */
