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

#ifndef SEQUENCE_TEXTURE3D_H_
#define SEQUENCE_TEXTURE3D_H_

#include "openglObjects.h"
#include "../../resources/shaders/common/HandleTypes.h"

#include <fstream>
#include "Introspection.h"
#include "CudaGLInterop.h"

class Texture3D {
public:
	Texture3D(int width, int height, int depth, GLenum internalFormat,
              GLenum format, GLenum type, bool clear, const void* data=nullptr, bool useCudaGLinterop=false,
              GLenum minFilter=GL_NEAREST, GLenum magFilter=GL_NEAREST, GLenum wrapMode=GL_CLAMP_TO_EDGE) :
		width(width), height(height), depth(depth), internalFormat(internalFormat),
        format(format), type(type), useCudaGLinterop(useCudaGLinterop),
        minFilter(minFilter), magFilter(magFilter), wrapMode(wrapMode)
	{
		glCreateTextures(GL_TEXTURE_3D, 1, &ID);
		RenderingBase::Introspection::addTexture(ID);
		glTextureStorage3D(ID, 1, internalFormat, width, height, depth);

		if(clear){
			glClearTexImage(ID, 0, format, type, data);
		}else if(data){
			glTextureSubImage3D(ID, 0, 0, 0, 0, width, height, depth, format, type, data);
		}


		setFilter(minFilter, magFilter);
		setWrapMode(wrapMode);

        if(useCudaGLinterop){
            cuda_handle = RenderingBase::CudaGLInterop::registerImage(ID, GL_TEXTURE_3D);
            checkCudaErrors(cudaGraphicsMapResources(1, &cuda_handle));
            cudaResourceDesc resDesc;
            memset(&resDesc, 0, sizeof(resDesc));
            resDesc.resType = cudaResourceTypeArray;
            cudaArray_t array = nullptr;
            checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&array, cuda_handle, 0, 0));
            resDesc.res.array.array = array;
            checkCudaErrors(cudaCreateSurfaceObject(&surfObj, &resDesc));
            cudaTextureDesc texDesc = {};
            texDesc.filterMode = magFilter == GL_NEAREST ? cudaFilterModePoint : cudaFilterModeLinear;
            checkCudaErrors(cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));
            checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_handle));
        }else{
            cuda_handle = nullptr;
        }
	}

	Texture3D(std::basic_istream<char>& f, bool pixelUnpack=false);
    static void fillOrCreate(std::unique_ptr<Texture3D>& tex, std::basic_istream<char>& f, bool makeBindless=true, bool pixelUnpack=false);

	~Texture3D(){
		RenderingBase::Introspection::removeTexture(ID);
        if(this->useCudaGLinterop){
            checkCudaErrors(cudaDestroySurfaceObject(surfObj));
            checkCudaErrors(cudaDestroyTextureObject(texObj));
            RenderingBase::CudaGLInterop::unregisterImage(&cuda_handle);
        }
		glDeleteTextures(1, &ID);
	}
	Texture3D(const Texture3D&) = delete;
	Texture3D& operator=(const Texture3D&) = delete;

	void bindToTextureUnit(int unit) const{
		glBindTextureUnit(unit, ID);
	}

	void unbindFromTextureUnit(int unit) const{
		glBindTextureUnit(unit, 0);
	}

	GLuint getID() const{
		return ID;
	}

	glm::ivec3 getDims() const{
		return glm::ivec3(width, height, depth);
	}

	int getDepth() const {
		return depth;
	}

	int getHeight() const {
		return height;
	}

	int getWidth() const {
		return width;
	}

	size_t memUsage() const {
		return size_t(width) * size_t(height) * size_t(depth) * RenderingBase::getBytesPerTexel(internalFormat);
	}

	void createBindlessHandles(){
		tex_handle = glGetTextureHandleARB(ID);
		image_handle = glGetImageHandleARB(ID, 0, true, 0, internalFormat);
	}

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

    cudaSurfaceObject_t getCudaSurfObj() {
        return surfObj;
    }

    cudaTextureObject_t getCudaTexObj() {
        return texObj;
    }


    void makeTextureHandleResident(bool resident, bool check=false) {
		if(resident){
            if(!check || (check && !glIsTextureHandleResidentARB(tex_handle))){
                glMakeTextureHandleResidentARB(tex_handle);
            }
		}else{
            if(!check || (check && glIsTextureHandleResidentARB(tex_handle))) {
                glMakeTextureHandleNonResidentARB(tex_handle);
            }
		}
	}

	void makeImageHandleResident(bool resident, GLenum access, bool check=false) {
		if(resident){
            if(!check || (check && !glIsImageHandleResidentARB(image_handle))){
                glMakeImageHandleResidentARB(image_handle, access);
            }
		}else{
            if(!check || (check && glIsImageHandleResidentARB(image_handle))) {
                glMakeImageHandleNonResidentARB(image_handle);
            }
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

    bool getUseCudaGLinterop() const{
        return useCudaGLinterop;
    }

	void setFilter(GLenum minFilter, GLenum magFilter) {
		glTextureParameteri(ID, GL_TEXTURE_MIN_FILTER, minFilter);
		glTextureParameteri(ID, GL_TEXTURE_MAG_FILTER, magFilter);
        this->minFilter = minFilter;
        this->magFilter = magFilter;
	}

	void setWrapMode(GLenum wrapMode){
		glTextureParameteri(ID, GL_TEXTURE_WRAP_R, wrapMode);
		glTextureParameteri(ID, GL_TEXTURE_WRAP_S, wrapMode);
		glTextureParameteri(ID, GL_TEXTURE_WRAP_T, wrapMode);
        this->wrapMode = wrapMode;
	}

	void saveToDisk(const std::string& path);
	void saveToDisk(std::basic_ostream<char>& f, bool override=false, GLenum overridenType=GL_NONE, GLenum overridenInternalFormat=GL_NONE);

    void clear(const void* data);
private:
	GLuint ID = 0;
	int width = 0;
	int height = 0;
	int depth = 0;
	GLenum internalFormat = 0;
	GLenum format = 0;
	GLenum type = 0;
    bool useCudaGLinterop=false;
    cudaGraphicsResource_t cuda_handle;
    cudaSurfaceObject_t texObj;
    cudaSurfaceObject_t surfObj;

    GLenum minFilter;
    GLenum magFilter;
    GLenum wrapMode;

	uint64_t tex_handle = 0;
	uint64_t image_handle = 0;

    static void padd_buff(std::basic_ostream<char>& f);
    static void unpadd_buff(std::basic_istream<char>& f);
};

inline Texture3D::Texture3D(std::basic_istream<char> &f, bool pixelUnpack) {

    struct data{
        int width;
        int height;
        int depth;
        int internalFormat;
        int format;
        int type;
        bool useCudaGLinterop;
        int minFilter;
        int magFilter;
        int wrapMode;
        size_t buff_size;
    } d;


    f.read((char*)&d, sizeof(data));
    unpadd_buff(f); // Take the padding into account

    width = d.width;
    height = d.height;
    depth = d.depth;
    internalFormat = d.internalFormat;
    format = d.format;
    type = d.type;
    depth = d.depth;
    useCudaGLinterop = d.useCudaGLinterop;
    minFilter = d.minFilter;
    magFilter = d.magFilter;
    wrapMode = d.wrapMode;


    glCreateTextures(GL_TEXTURE_3D, 1, &ID);
    RenderingBase::Introspection::addTexture(ID);
    glTextureStorage3D(ID, 1, internalFormat, width, height, depth);

    setFilter(minFilter, magFilter);
    setWrapMode(wrapMode);

    if(pixelUnpack){
        uint64_t offset = f.tellg();
        glTextureSubImage3D(ID, 0, 0, 0, 0, d.width, d.height, d.depth, d.format, d.type, (void*)offset);
        f.seekg(d.buff_size, std::ios_base::cur);// skip forward
    }else{
        char* buff = new char[d.buff_size];
        f.read(buff, d.buff_size);
        glTextureSubImage3D(ID, 0, 0, 0, 0, width, height, depth, format, type, buff);
        delete[] buff;
    }

    if(useCudaGLinterop){
        cuda_handle = RenderingBase::CudaGLInterop::registerImage(ID, GL_TEXTURE_3D);
        checkCudaErrors(cudaGraphicsMapResources(1, &cuda_handle));
        cudaResourceDesc resDesc;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType = cudaResourceTypeArray;
        cudaArray_t array = nullptr;
        checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&array, cuda_handle, 0, 0));
        resDesc.res.array.array = array;
        checkCudaErrors(cudaCreateSurfaceObject(&surfObj, &resDesc));
        cudaTextureDesc texDesc = {};
        texDesc.filterMode = magFilter == GL_NEAREST ? cudaFilterModePoint : cudaFilterModeLinear;
        checkCudaErrors(cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));
        checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_handle));
    }
}

inline void Texture3D::fillOrCreate(std::unique_ptr<Texture3D>& tex, std::basic_istream<char>& f, bool makeBindless, bool pixelUnpack){
    if(!tex){
        tex = std::make_unique<Texture3D>(f, pixelUnpack);
        if(makeBindless){
            tex->createBindlessHandles();
        }
        return;
    }

    struct data{
        int width;
        int height;
        int depth;
        int internalFormat;
        int format;
        int type;
        bool useCudaGLinterop;
        int minFilter;
        int magFilter;
        int wrapMode;
        size_t buff_size;
    } d;

    size_t cur = f.tellg();
    f.read((char*)&d, sizeof(data));
    unpadd_buff(f); // Take the padding into account

    const bool compatible = d.internalFormat == tex->getInternalFormat() &&
            d.format == tex->getFormat() &&
            d.type == tex->getType() &&
            d.useCudaGLinterop == tex->getUseCudaGLinterop() &&
            d.minFilter == tex->minFilter &&
            d.magFilter == tex->magFilter &&
            d.wrapMode == tex->wrapMode;

    if(!compatible){
        throw std::invalid_argument("The texture must have compatible formats to be refilled");
    }

    if(d.width <= tex->getWidth() && d.height <= tex->getHeight() && d.depth <= tex->getDepth()){
        // update the texture's contents instead of reallocating it
        if(pixelUnpack){
            uint64_t offset = f.tellg();
            glTextureSubImage3D(tex->getID(), 0, 0, 0, 0, d.width, d.height, d.depth, d.format, d.type, (void*)offset);
            f.seekg(d.buff_size, std::ios_base::cur); // skip forward
        }else{
            char* buff = new char[d.buff_size];
            f.read(buff, d.buff_size);
            glTextureSubImage3D(tex->getID(), 0, 0, 0, 0, d.width, d.height, d.depth, d.format, d.type, buff);
            delete[] buff;
        }
    }else{
        // need to allocate a bigger texture, rewind the header + padding and call the constructor
        f.seekg(cur, std::ios_base::beg);
        tex = std::make_unique<Texture3D>(f, pixelUnpack);
        if(makeBindless){
            tex->createBindlessHandles();
        }
    }

}

inline void Texture3D::saveToDisk(const std::string &path) {
	std::ofstream f;
	f.open(path, std::ios_base::binary | std::ios_base::trunc);
	saveToDisk(f);
}

inline void Texture3D::saveToDisk(std::basic_ostream<char>& f, bool override,
                                  GLenum overridenType, GLenum overridenInternalFormat){
	size_t texels = width * height * depth;

	struct data{
		int width;
		int height;
		int depth;
		int internalFormat;
		int format;
		int type;
        bool useCudaGLinterop;
        int minFilter;
        int magFilter;
        int wrapMode;
		size_t buff_size;
	} d;

    const int nbytesPerTexel = RenderingBase::getBytesPerTexel(
            override ? overridenInternalFormat : internalFormat);

    d.width          = width;
	d.height         = height;
	d.depth          = depth;
	d.internalFormat = override ? overridenInternalFormat : internalFormat;
	d.format         = format;
	d.type           = override ? overridenType : type;
    d.useCudaGLinterop = useCudaGLinterop;
    d.minFilter      = minFilter;
    d.magFilter      = magFilter;
    d.wrapMode       = wrapMode;
	d.buff_size      = texels * nbytesPerTexel;

	f.write((char*)&d, sizeof(data));
    padd_buff(f); // /!\ Padd the buffer to a multiple of 16 bytes

	char* buff = new char[d.buff_size];
	glGetTextureImage(ID, 0, format, override ? overridenType : type, (GLsizei)d.buff_size, buff);
	f.write(buff, d.buff_size);
	delete[] buff;
}

inline void Texture3D::clear(const void* data) {
    glClearTexImage(ID, 0, format, type, data);
}


inline void Texture3D::padd_buff(std::basic_ostream<char>& f){
    uint64_t pos = f.tellp();
    if(pos % 16ULL != 0ULL){
        uint64_t n = 16ULL - (pos % 16ULL);
        const char zero[16] = {0};
        f.write(zero, n);
    }
}
inline void Texture3D::unpadd_buff(std::basic_istream<char>& f){
    uint64_t pos = f.tellg();
    if(pos % 16ULL != 0ULL){
        uint64_t n = 16ULL - (pos % 16ULL);
        char zero[16] = {0};
        f.read(zero, n);
    }
}

#endif /* SEQUENCE_TEXTURE3D_H_ */
