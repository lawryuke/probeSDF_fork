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

#ifndef RENDERING_BASE_BINDLESSBUFFER_H_
#define RENDERING_BASE_BINDLESSBUFFER_H_

#include <fstream>

#include "../opengl_loader/glad/glad.h"

#include "../../resources/shaders/common/HandleTypes.h"
#include "Introspection.h"
#include "CudaGLInterop.h"

template<typename T>
class BindlessBuffer {
public:
	inline BindlessBuffer();
	inline virtual ~BindlessBuffer();

	inline BindlessBuffer(BindlessBuffer&&);
	inline BindlessBuffer& operator=(BindlessBuffer&&);

	BindlessBuffer(const BindlessBuffer&) = delete;
	BindlessBuffer& operator=(const BindlessBuffer&) = delete;

	inline void makeBufferResident(GLenum access, bool checkNonResident=false);
	inline void makeBufferNonResident();

	inline void storeData(const T *data, size_t dataSize, int flags=0, bool useCudaGLInterop=false, bool init_zero=false, bool makeResident=true, GLuint copyReadBuffer=-1);
	inline void updateData(const T *data, size_t dataSize, size_t offset);
	inline void clearData(GLenum internalformat, GLenum format, GLenum type, const void *data);

	inline uint64_t getGPUptr() const;
	inline int64_t getSize() const;
	inline uint64_t getDataSize() const;
	inline uint64_t getElementSize() const;

	inline buffer_handle toBufferHandle() const;

	inline void bindAs(GLuint type);
	inline void unbindAs(GLuint type);

	inline GLuint getID() const;
    inline cudaGraphicsResource_t& getCudaResource();
    inline void * getCudaPtr() const;

	inline void setElementSize(int64_t elementSize);

	inline void reset();

	inline void saveToDisk(const std::string& path);
	inline bool loadFromDisk(const std::string& path, bool makeResident=true);
	inline void saveToDisk(std::basic_ostream<char>& f);
	inline void loadFromDisk(std::basic_istream<char>& f, bool makeResident=true, int other_flags=0);
    inline void updateFromDisk(std::basic_istream<char>& f, bool makeResident=true, GLuint copyReadBuffer=-1);
    inline void clear(GLenum internalFormat, GLenum format, GLenum type, const void* data);

    void* mapped_ptr;
private:
	GLuint ID = 0;
	GLsizeiptr size = 0;//number of elements
	int flags = 0;
	int64_t elementSize = sizeof(T);
	uint64_t gpu_ptr = 0;
    bool useCudaGL_interop = false;
    cudaGraphicsResource_t cudaResource = nullptr;
    void* cuda_ptr = nullptr;

    struct Header{
        GLsizeiptr size;
        int64_t elementSize;
        int flags;
        bool useCudaGL_interop;
    };

    Header read_header(std::basic_istream<char>& f);
    void write_header(std::basic_ostream<char>& f, const Header& h);

    char* read_stream(Header h, std::basic_istream<char>& f);

    static void padd_buff(std::basic_ostream<char>& f);
    static void unpadd_buff(std::basic_istream<char>& f);

};

////////// Implementation
template<typename T>
void BindlessBuffer<T>::clear(GLenum internalFormat, GLenum format, GLenum type, const void *data) {
    glClearNamedBufferData(ID, internalFormat, format, type, data);
}

template<typename T>
inline BindlessBuffer<T>::BindlessBuffer() {

}

template<typename T>
inline BindlessBuffer<T>::~BindlessBuffer() {
	RenderingBase::Introspection::removeBuffer(ID);
    if(useCudaGL_interop && cudaResource){
        RenderingBase::CudaGLInterop::unregisterBuffer(&cudaResource);
    }
	glDeleteBuffers(1, &ID);
}

template<typename T>
inline BindlessBuffer<T>::BindlessBuffer(BindlessBuffer &&buff) {
	this->size = buff.size;
    this->elementSize = buff.elementSize;
	this->ID = buff.ID;
	this->gpu_ptr = buff.gpu_ptr;
    this->useCudaGL_interop = buff.useCudaGL_interop;
    this->cudaResource = buff.cudaResource;
    this->cuda_ptr = buff.cuda_ptr;
    this->mapped_ptr = buff.mapped_ptr;

	buff.ID = 0;
	buff.gpu_ptr = 0;
	buff.size = 0;
    buff.useCudaGL_interop = false;
    buff.cudaResource = nullptr;
    buff.cuda_ptr = nullptr;
    buff.mapped_ptr = nullptr;
}

template<typename T>
inline BindlessBuffer<T>& BindlessBuffer<T>::operator=(BindlessBuffer&& buff){
	RenderingBase::Introspection::removeBuffer(ID);
    if(useCudaGL_interop && cudaResource){
        RenderingBase::CudaGLInterop::unregisterBuffer(&cudaResource);
    }
	glDeleteBuffers(1, &ID);
	this->size = buff.size;
	this->ID = buff.ID;
	this->gpu_ptr = buff.gpu_ptr;
    this->elementSize = buff.elementSize;
    this->useCudaGL_interop = buff.useCudaGL_interop;
    this->cudaResource = buff.cudaResource;
    this->cuda_ptr = buff.cuda_ptr;
    this->mapped_ptr = buff.mapped_ptr;

	buff.ID = 0;
	buff.gpu_ptr = 0;
	buff.size = 0;
    buff.useCudaGL_interop = false;
    buff.cudaResource = nullptr;
    buff.cuda_ptr = nullptr;
    buff.mapped_ptr = nullptr;
	return *this;
}

template<typename T>
inline void BindlessBuffer<T>::makeBufferResident(GLenum access, bool checkNonResident) {
    if(!checkNonResident || (checkNonResident && !glIsNamedBufferResidentNV(ID))){
        glMakeNamedBufferResidentNV(ID, access);
    }
}

template<typename T>
inline void BindlessBuffer<T>::makeBufferNonResident() {
	glMakeNamedBufferNonResidentNV(ID);
}

template<typename T>
inline void BindlessBuffer<T>::storeData(const T *data, size_t size, int flags, bool useCudaGLInterop,
                                         bool init_zero, bool makeResident, GLuint copyReadBuffer) {

	GLuint previousID = ID;
	RenderingBase::Introspection::removeBuffer(previousID);
    if(this->useCudaGL_interop && cudaResource){
        RenderingBase::CudaGLInterop::unregisterBuffer(&cudaResource);
    }
	glDeleteBuffers(1, &previousID);
	glCreateBuffers(1, &ID);
	RenderingBase::Introspection::addBuffer(ID);

    if(copyReadBuffer != -1){
        glNamedBufferStorage(ID, size * elementSize, nullptr, flags);
        glCopyNamedBufferSubData(copyReadBuffer, ID, (uint64_t)data, 0, size * elementSize);
    }else{
        glNamedBufferStorage(ID, size * elementSize, data, flags);
    }

	this->size = size;
	this->flags = flags;
    this->useCudaGL_interop = useCudaGLInterop;

    if(useCudaGL_interop){
        cudaResource = RenderingBase::CudaGLInterop::registerBuffer(ID);
        size_t num_bytes = 0;
        checkCudaErrors(cudaGraphicsMapResources(1, &cudaResource));
        checkCudaErrors(cudaGraphicsResourceGetMappedPointer(&cuda_ptr, &num_bytes, cudaResource));
        checkCudaErrors(cudaGraphicsUnmapResources(1, &cudaResource));
    }

	glGetNamedBufferParameterui64vNV(ID, GL_BUFFER_GPU_ADDRESS_NV, &gpu_ptr);//can take a long time :(

    if(makeResident){
	    makeBufferResident(GL_READ_WRITE);
    }

    if(init_zero){
        int zero = 0;
        glClearNamedBufferData(ID, GL_R32I, GL_RED_INTEGER, GL_INT, &zero);
    }

}

template<typename T>
inline void BindlessBuffer<T>::updateData(const T *data, size_t dataSize, size_t offset) {
	glNamedBufferSubData(ID, offset, dataSize, data);
}

template<typename T>
inline void BindlessBuffer<T>::clearData(GLenum internalformat, GLenum format,
		GLenum type, const void *data) {
	glClearNamedBufferSubData(ID, internalformat, 0, size * elementSize, format, type, data);
}

template<typename T>
inline uint64_t BindlessBuffer<T>::getGPUptr() const {
	return gpu_ptr;
}

template<typename T>
inline int64_t BindlessBuffer<T>::getSize() const {
	return size;
}

template<typename T>
inline uint64_t BindlessBuffer<T>::getDataSize() const {
	return size * elementSize;
}

template<typename T>
inline uint64_t BindlessBuffer<T>::getElementSize() const {
	return elementSize;
}

template<typename T>
inline buffer_handle BindlessBuffer<T>::toBufferHandle() const {
	return buffer_handle{getGPUptr(), getSize()};
}

template<typename T>
inline void BindlessBuffer<T>::bindAs(GLuint type) {
	glBindBuffer(type, ID);
}

template<typename T>
inline void BindlessBuffer<T>::unbindAs(GLuint type) {
	glBindBuffer(type, 0);
}

template<typename T>
inline GLuint BindlessBuffer<T>::getID() const {
	return ID;
}

template<typename T>
inline cudaGraphicsResource_t& BindlessBuffer<T>::getCudaResource() {
    return cudaResource;
}

template<typename T>
inline void BindlessBuffer<T>::setElementSize(int64_t elementSize) {
	this->elementSize = elementSize;
}

template<typename T>
inline void BindlessBuffer<T>::reset() {
	RenderingBase::Introspection::removeBuffer(ID);
    if(useCudaGL_interop && cudaResource){
        RenderingBase::CudaGLInterop::unregisterBuffer(&cudaResource);
    }
	glDeleteBuffers(1, &ID);
	ID = 0;
	size = 0;
	gpu_ptr = 0;
    useCudaGL_interop = false;
    cudaResource = nullptr;
    cuda_ptr = nullptr;
}

template<typename T>
void * BindlessBuffer<T>::getCudaPtr() const {
    return cuda_ptr;
}


template<typename T>
inline void BindlessBuffer<T>::saveToDisk(const std::string &path) {
	std::ofstream f;
	f.open(path, std::ios_base::binary | std::ios_base::trunc);
	saveToDisk(f);
}



template<typename T>
inline void BindlessBuffer<T>::saveToDisk(std::basic_ostream<char>& f) {
    Header h;
    h.size = size;
    h.elementSize = elementSize;
    h.flags = flags;
    h.useCudaGL_interop = useCudaGL_interop;
    write_header(f, h);

	GLuint ID;
	glCreateBuffers(1, &ID);
	glNamedBufferStorage(ID, size * elementSize, nullptr, GL_MAP_READ_BIT | GL_CLIENT_STORAGE_BIT);
	glCopyNamedBufferSubData(this->ID, ID, 0, 0, size * elementSize);
	const void* ptr = glMapNamedBufferRange(ID, 0, size * elementSize, GL_MAP_READ_BIT);
    f.write((const char*)ptr, size_t(size * elementSize));
	glUnmapNamedBuffer(ID);
	glDeleteBuffers(1, &ID);
}

template<typename T>
inline bool BindlessBuffer<T>::loadFromDisk(const std::string &path, bool makeResident) {
	std::ifstream f;
	f.open(path, std::ios_base::binary);

	if(!f){
		return false;
	}

	loadFromDisk(f, makeResident);
	return true;
}

template<typename T>
inline BindlessBuffer<T>::Header BindlessBuffer<T>::read_header(std::basic_istream<char>& f){
    Header h = {};
    f.read((char*)&h, sizeof(Header));
    unpadd_buff(f);
    return h;
}

template<typename T>
inline void BindlessBuffer<T>::write_header(std::basic_ostream<char>& f, const Header& h){
    f.write((char*)&h, sizeof(Header));
    padd_buff(f);
}


template<typename T>
inline char* BindlessBuffer<T>::read_stream(Header h, std::basic_istream<char>& f){
    char* ptr = new char[h.size * h.elementSize];
    f.read(ptr, size_t(h.size * h.elementSize));
    return ptr;
}

template<typename T>
inline void BindlessBuffer<T>::loadFromDisk(std::basic_istream<char>& f, bool makeResident, int other_flags) {
    Header h = read_header(f);

    char* ptr = read_stream(h, f);

    elementSize = h.elementSize;
    storeData((const T*)ptr, h.size, h.flags | other_flags, h.useCudaGL_interop, false, makeResident);

	delete[] ptr;
}

template<typename T>
inline void BindlessBuffer<T>::updateFromDisk(std::basic_istream<char>& f, bool makeResident, GLuint copyReadBuffer){

    Header h = read_header(f);

    if(copyReadBuffer == -1){
        int other_flags = GL_DYNAMIC_STORAGE_BIT; // so that we can call glNamedBufferSubData
        h.flags |= other_flags;
    }

    bool realloc = ID == 0 || h.size * h.elementSize > (int64_t)getDataSize();

    if(copyReadBuffer != -1){
        uint64_t offset = f.tellg();
        f.seekg(h.size * h.elementSize, std::ios_base::cur);
        if(realloc){
            elementSize = h.elementSize;
            storeData((const T*)offset, h.size, h.flags, h.useCudaGL_interop, false, makeResident, copyReadBuffer);
        }else{
            // check if compatible
            bool compatible = h.useCudaGL_interop == useCudaGL_interop && h.elementSize == elementSize && h.flags == flags;
            if(!compatible){
                throw std::invalid_argument("Buffer must be compatible to update its contents");
            }
            glCopyNamedBufferSubData(copyReadBuffer, ID, offset, 0, h.size * h.elementSize);
        }
    }else {
        const char *ptr = read_stream(h, f);
        if (realloc) {
            elementSize = h.elementSize;
            storeData((const T *) ptr, h.size, h.flags, h.useCudaGL_interop, false, makeResident);
        } else {
            // check if compatible
            bool compatible =
                    h.useCudaGL_interop == useCudaGL_interop && h.elementSize == elementSize && h.flags == flags;
            if (!compatible) {
                throw std::invalid_argument("Buffer must be compatible to update its contents");
            }
            glNamedBufferSubData(ID, 0, h.size * h.elementSize, ptr);
        }
        delete[] ptr;
    }
}


template<typename T>
inline void BindlessBuffer<T>::padd_buff(std::basic_ostream<char>& f){
    uint64_t pos = f.tellp();
    if(pos % 16ULL != 0ULL){
        uint64_t n = 16ULL - (pos % 16ULL);
        const char zero[16] = {0};
        f.write(zero, n);
    }
}
template<typename T>
inline void BindlessBuffer<T>::unpadd_buff(std::basic_istream<char>& f){
    uint64_t pos = f.tellg();
    if(pos % 16ULL != 0ULL){
        uint64_t n = 16ULL - (pos % 16ULL);
        char zero[16] = {0};
        f.read(zero, n);
    }
}

#endif /* RENDERING_BASE_BINDLESSBUFFER_H_ */
