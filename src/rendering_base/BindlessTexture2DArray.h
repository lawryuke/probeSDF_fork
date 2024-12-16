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

#ifndef SEQUENCE_BINDLESSTEXTURE2DARRAY_H_
#define SEQUENCE_BINDLESSTEXTURE2DARRAY_H_

#include "../rendering_base/openglObjects.h"

class BindlessTexture2DArray {
public:
	BindlessTexture2DArray();
	virtual ~BindlessTexture2DArray();

	void init(int width, int height, int layers, GLenum internalformat);
	void makeTextureHandlesResident(bool resident);
	void makeImageHandlesResident(bool resident, GLenum access);

	size_t memUsage(int bytesPerPixel) const {
		return size_t(width) * size_t(height) * size_t(layers) * bytesPerPixel;
	}

	int getWidth() const {
		return width;
	}

	int getHeight() const {
		return height;
	}

	int getLayers() const {
		return layers;
	}

	GLenum getInternalformat() const {
		return internalformat;
	}

	const std::vector<GLuint>& getIDs() const {
		return IDs;
	}

	const std::vector<uint64_t>& getImageHandles() const {
		return image_handles;
	}

	const std::vector<uint64_t>& getTextureHandles() const {
		return texture_handles;
	}

private:
	int width;
	int height;
	int layers;
	GLenum internalformat;
	std::vector<GLuint> IDs;
	std::vector<uint64_t> texture_handles;
	std::vector<uint64_t> image_handles;

};

#endif /* SEQUENCE_BINDLESSTEXTURE2DARRAY_H_ */
