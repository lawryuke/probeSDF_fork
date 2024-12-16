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

#ifndef SEQUENCE_BINDLESSTEXTURE3DARRAY_H_
#define SEQUENCE_BINDLESSTEXTURE3DARRAY_H_

#include "Introspection.h"
#include "openglObjects.h"
#include "CudaGLInterop.h"
#include "../../resources/shaders/common/HandleTypes.h"

class BindlessTexture3DArray {
public:
	BindlessTexture3DArray();
	virtual ~BindlessTexture3DArray();

	void init(int width, int height, int depth, bool useCudaGLinterop = false);
	void grow(GLenum internalformat,
			GLenum format,
			GLenum type, bool clear, const void* data);
	void makeTextureHandlesResident(bool resident);
	void makeImageHandlesResident(bool resident, GLenum access);

	void setFilter(GLenum minFilter, GLenum magFilter);
	void setWrapMode(GLenum wrapMode);

	void clear(const void* data);

	int getWidth() const {
		return width;
	}

	int getHeight() const {
		return height;
	}

	int getDepth() const {
		return depth;
	}

	int getLayers() const {
		return layers;
	}

	GLenum getInternalFormat(int i) const {
		return internalformats.at(i);
	}

	GLenum getFormat(int i) const {
		return formats.at(i);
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
    std::vector<cudaGraphicsResource_t>& getCudaHandles() {
        return cuda_handles;
    }

	texture_handle getHandles(int layer) const{
		return texture_handle{texture_handles.at(layer), image_handles.at(layer)};
	}

	size_t memUsage() const {
		size_t n = 0;
		for(int i=0; i<layers; i++){
			if(IDs.at(i) > 0){
				n += RenderingBase::getBytesPerTexel(internalformats.at(i)) * size_t(width) * size_t(height) * size_t(depth);
			}
		}

		return n;
	}

	void loadFromDisk(const std::string& path);
	void saveToDisk(const std::string& path, bool override=false, GLenum overridenType=GL_NONE, GLenum overridenInternalFormat=GL_NONE);
	void loadFromDisk(std::ifstream& f);
	void saveToDisk(std::ofstream& f, bool override=false, GLenum overridenType=GL_NONE, GLenum overridenInternalFormat=GL_NONE);

private:
	int width;
	int height;
	int depth;
	int layers;
    bool useCudaGLinterop=false;
	std::vector<GLuint> IDs;
	std::vector<GLenum> internalformats;
	std::vector<GLenum> formats;
	std::vector<GLenum> types;
	std::vector<uint64_t> texture_handles;
	std::vector<uint64_t> image_handles;
    std::vector<cudaGraphicsResource_t> cuda_handles;

	GLenum minFilter = GL_NEAREST;
	GLenum magFilter = GL_NEAREST;
	GLenum wrapMode = GL_REPEAT;

	void init_next_layer(GLenum internalformat, GLenum format, GLenum type, bool clear, const void* data = nullptr);
};

#endif /* SEQUENCE_BINDLESSTEXTURE3DARRAY_H_ */
