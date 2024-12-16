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

#include "Texture2D.h"

#include "../opengl_loader/glad/glad.h"
#include "../stb/stb_image.h"
#include "../stb/stb_image_write.h"
#include "../tinyexr/tinyexr.h"

#ifdef USE_EXR
#include <Imath/ImathBox.h>
#include <OpenEXR/ImfArray.h>
#include <OpenEXR/ImfInputFile.h>
#include <OpenEXR/ImfRgbaFile.h>
#include <OpenEXR/ImfChannelList.h>

using namespace Imf;
using namespace Imath;
#endif

#include <iostream>
#include <sstream>
#include <chrono>
#include <assert.h>
#include <string.h>

#include "../glm/detail/type_half.hpp"
#include "../glm/vec4.hpp"
#include "../glm/gtc/type_precision.hpp"
#include "Introspection.h"
#include "CudaGLInterop.h"

namespace RenderingBase {

Texture2D::TextureData::TextureData(const std::string& path, int width, int height, GLenum internalFormat, GLenum format, GLenum type, data_ptr&& data)
		: path(path), width(width), height(height), internalFormat(internalFormat), format(format), type(type), data(std::move(data))
{

}

Texture2D::TextureData::~TextureData() {

}

Texture2D::TextureData Texture2D::TextureData::emptyCopy() const {
	return TextureData(path, width, height, internalFormat, format, type, TextureData::data_ptr());
}

bool Texture2D::TextureData::sameSizeAndInternalFormat(
		const TextureData &other) const{
	return width == other.width && height == other.height && internalFormat == other.internalFormat;
}

Texture2D::TextureData Texture2D::readTextureData(const std::string &path, bool Hflip, int req_channels) {

	if(path.ends_with(".exr")){
		//Load with openexr
#ifdef USE_EXR
		InputFile file(path.c_str());
		const Box2i& dw = file.header().dataWindow();
	    int width = dw.max.x - dw.min.x + 1;
	    int height = dw.max.y - dw.min.y + 1;
	    int dx = dw.min.x;
	    int dy = dw.min.y;

	    Array2D<short>  half_channels[4];
	    Array2D<float>  float_channels[4];

	    int pixelType = -1;
	    const ChannelList &channels = file.header().channels();
	    int channelsCount = 0;
	    for (ChannelList::ConstIterator it = channels.begin(); it != channels.end(); ++it) {
	        const Channel &channel = it.channel();
//	        std::cout <<"Found channel " <<it.name() <<" with type " << channel.type <<std::endl;

	        if(channel.type == 0){
	        	throw "unsupported exr format: uint channel detected";
	        }else if(channel.type == 1){
	        	half_channels[channelsCount].resizeErase(height, width);
	        }else if(channel.type == 2){
	        	float_channels[channelsCount].resizeErase(height, width);
	        }

	        if(pixelType == -1){
	        	pixelType = channel.type;
	        }else if(pixelType != channel.type){
	        	throw "unsupported exr format: mixed channels bit depth detected";
	        }

	        channelsCount++;
	    }

	    FrameBuffer frameBuffer;

	    GLenum internalFormat = 0;
	    GLenum format = 0;
	    GLenum type = 0;


	    for (ChannelList::ConstIterator it = channels.begin(); it != channels.end(); ++it) {
	        const Channel &channel = it.channel();

	        int channelId = 0;
	        if(strcmp(it.name(), "R") == 0){
	        	channelId = 0;
	        }else if(strcmp(it.name(), "G") == 0){
	        	channelId = 1;
	        }else if(strcmp(it.name(), "B") == 0){
	        	channelId = 2;
	        }else if(strcmp(it.name(), "A") == 0){
	        	channelId = 3;
	        }

	        if(pixelType == 0){
	        	throw "unsupported exr format";
	        }else if(pixelType == 1){
				frameBuffer.insert(
				it.name(),
				Slice(
					HALF,
					(char*) (&half_channels[channelId][-dy][-dx]),
					2 * 1,
					2 * width));
	        }else if(pixelType == 2){
				frameBuffer.insert(
				it.name(),
				Slice(
					FLOAT,
					(char*) (&float_channels[channelId][-dy][-dx]),
					4 * 1,
					4 * width));
	        }

	    }

		file.setFrameBuffer(frameBuffer);
		file.readPixels (dw.min.y, dw.max.y);

		unsigned char* dataptr = nullptr;
        if(pixelType == 0){ // uint32_t

        }else if(pixelType == 1){ // float16_t
    		glm::i16vec4* data = new glm::i16vec4[4 * width * height];
    		for(int j=0; j<height; j++){
    			for(int i=0; i<width; i++){
    				if(channelsCount == 1){
    					data[j * width + i] = glm::i16vec4(half_channels[0][j][i], 0, 0, 0);
    				}else if(channelsCount == 2){
    					data[j * width + i] = glm::i16vec4(half_channels[0][j][i], half_channels[1][j][i], 0, 0);
    				}else if(channelsCount == 3){
    					data[j * width + i] = glm::i16vec4(half_channels[0][j][i], half_channels[1][j][i], half_channels[2][j][i], 0);
    				}else if(channelsCount == 4){
    					data[j * width + i] = glm::i16vec4(half_channels[0][j][i], half_channels[1][j][i], half_channels[2][j][i], half_channels[3][j][i]);
    				}
    			}
    		}
    		if(Hflip){
				for(int j=0; j<height/2; j++){
					for(int i=0; i<width; i++){
						std::swap(data[j * width + i], data[(height-1-j)* width + i]);
					}
				}
			}
    		dataptr = (unsigned char*)data;
        }else if(pixelType == 2){ // float16_t
    		glm::vec4* data = new glm::vec4[width * height];
    		for(int j=0; j<height; j++){
    			for(int i=0; i<width; i++){
    				if(channelsCount == 1){
    					data[j * width + i] = glm::vec4(float_channels[0][j][i], 0.0f, 0.0f, 0.0f);
    				}else if(channelsCount == 2){
    					data[j * width + i] = glm::vec4(float_channels[0][j][i], float_channels[1][j][i], 0.0f, 0.0f);
    				}else if(channelsCount == 3){
    					data[j * width + i] = glm::vec4(float_channels[0][j][i], float_channels[1][j][i], float_channels[2][j][i], 0.0f);
    				}else if(channelsCount == 4){
    					data[j * width + i] = glm::vec4(float_channels[0][j][i], float_channels[1][j][i], float_channels[2][j][i], float_channels[3][j][i]);
    				}
    			}
    		}
    		if(Hflip){
				for(int j=0; j<height/2; j++){
					for(int i=0; i<width; i++){
						std::swap(data[j * width + i], data[(height-1-j)* width + i]);
					}
				}
			}
    		dataptr = (unsigned char*)data;
        }


        if(pixelType == 0){ // uint32_t
        	internalFormat = GL_RGBA32UI;
        	if(req_channels == 2){
            	internalFormat = GL_RG32UI;
        	}else if(req_channels == 1){
            	internalFormat = GL_R32UI;
        	}
        	format = GL_RGBA_INTEGER;
        	type = GL_UNSIGNED_INT;
        }else if(pixelType == 1){ // float16_t
        	internalFormat = GL_RGBA16F;
        	if(req_channels == 2){
            	internalFormat = GL_RG16F;
        	}else if(req_channels == 1){
            	internalFormat = GL_R16F;
        	}
        	format = GL_RGBA;
        	type = GL_HALF_FLOAT;
        }else if(pixelType == 2){ // float32_t
        	internalFormat = GL_RGBA32F;
        	if(req_channels == 2){
            	internalFormat = GL_RG32F;
        	}else if(req_channels == 1){
            	internalFormat = GL_R32F;
        	}
        	format = GL_RGBA;
        	type = GL_FLOAT;
        }

		std::function<void(unsigned char*)> del = [](unsigned char* ptr){
			if(ptr){
				delete[] ptr;
			}
		};
		TextureData::data_ptr p = TextureData::data_ptr(dataptr, del);
		return TextureData(path, width, height, internalFormat, format, type, std::move(p));
#else
        throw std::string("EXR images aren't supported");
#endif
	}else if(path.ends_with(".hdr")){
		stbi_set_flip_vertically_on_load(false);

		//Load as float array
		const int req_channels = 4;//slightly faster upload times with 4 channels rgba instead of rgb
		int width = 0, height = 0, nrChannels = 0;
		float *data = stbi_loadf(path.c_str(), &width, &height, &nrChannels, req_channels);

		if(!data){
			std::stringstream ss;
			ss <<"Couldn't read file " <<path;
			throw ss.str();
		}
		nrChannels = req_channels;

	    if(Hflip){
	    	for(int j=0; j<height/2; j++){
				for(int i=0; i<width; i++){
					for(int c=0; c<nrChannels; c++){
						std::swap(data[(j * width + i)*nrChannels + c], data[((height-1-j)* width + i)*nrChannels + c]);
					}
				}
			}
	    }

		GLenum internalFormat = GL_RGBA32F;
		GLenum format = GL_RGBA;
		GLenum type = GL_FLOAT;

		std::function<void(unsigned char*)> del = [](unsigned char* ptr){
			if(ptr){
				stbi_image_free(ptr);
			}
		};
		TextureData::data_ptr p = TextureData::data_ptr((unsigned char*)data, del);
		return TextureData(path, width, height, internalFormat, format, type, std::move(p));
	}else{
		stbi_set_flip_vertically_on_load(false);
		int width = 0, height = 0, nrChannels = 0;
		unsigned char *data = stbi_load(path.c_str(), &width, &height, &nrChannels, req_channels);

		if(!data){
			std::stringstream ss;
			ss <<"Couldn't read file " <<path;
			throw ss.str();
		}
	//	std::cout << "Read texture data: " << path << " " << width << "x" << height
	//				<< " channels: " << nrChannels << std::endl;
		nrChannels = req_channels;

	    if(Hflip){
	    	for(int j=0; j<height/2; j++){
				for(int i=0; i<width; i++){
					for(int c=0; c<nrChannels; c++){
						std::swap(data[(j * width + i)*nrChannels + c], data[((height-1-j)* width + i)*nrChannels + c]);
					}
				}
			}
	    }

	    GLenum internalFormat, format, type;
	    if(nrChannels == 4){
			internalFormat = GL_RGBA8;
			format = GL_RGBA;
			type = GL_UNSIGNED_BYTE;
	    }else if(nrChannels == 1){
			internalFormat = GL_R8;
			format = GL_RED;
			type = GL_UNSIGNED_BYTE;
	    }else{
	    	throw std::string("Unsupported number of channels");
	    }

		std::function<void(unsigned char*)> del = [](unsigned char* ptr){
			if(ptr){
				stbi_image_free(ptr);
			}
		};
		TextureData::data_ptr p = TextureData::data_ptr(data, del);
		return TextureData(path, width, height, internalFormat, format, type, std::move(p));
	}

}


Texture2D::Texture2D(const TextureData& data, bool empty, int mipmaps, bool useCudaGLinterop) :
		data(data.path, data.width, data.height, data.internalFormat, data.format, data.type, TextureData::data_ptr())
{
	glCreateTextures(GL_TEXTURE_2D, 1, &ID);
	Introspection::addTexture(ID);
	glTextureStorage2D(ID, mipmaps, data.internalFormat, data.width, data.height);
	if (data.data && !empty) {
		glTextureSubImage2D(ID, 0, 0, 0, data.width, data.height, data.format, data.type, data.data.get());
	} else if(!empty) {
		glDeleteTextures(1, &ID);
		ID = 0;
		throw std::string("Texture failed to load at path: ") + data.path;
	}

	setFilter(GL_NEAREST, GL_NEAREST);
	setWrapMode(GL_CLAMP_TO_EDGE);

	if(mipmaps > 1){
		glGenerateTextureMipmap(ID);
	}

    this->useCudaGLinterop = useCudaGLinterop;
    if(useCudaGLinterop){
        cuda_handle = RenderingBase::CudaGLInterop::registerImage(ID, GL_TEXTURE_2D);
        checkCudaErrors(cudaGraphicsMapResources(1, &cuda_handle));
        cudaResourceDesc resDesc;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType = cudaResourceTypeArray;
        cudaArray_t array = nullptr;
        checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&array, cuda_handle, 0, 0));
        resDesc.res.array.array = array;
        checkCudaErrors(cudaCreateSurfaceObject(&surfObj, &resDesc));
        checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_handle));
    }else{
        cuda_handle = nullptr;
    }
}

Texture2D::Texture2D(const std::string& path, bool Hflip, int mipmaps, bool useCudaGLinterop) : Texture2D(readTextureData(path, Hflip), false, mipmaps, useCudaGLinterop){

}

Texture2D::Texture2D(const std::string& path, const void* data, int width, int height, GLenum internalFormat,
		GLenum format, GLenum dataType, bool clear, bool useCudaGLinterop) :
        data(path, width, height, internalFormat, format, dataType, TextureData::data_ptr()),
        useCudaGLinterop(useCudaGLinterop)
{

	const int mipmaps = 1;

	glCreateTextures(GL_TEXTURE_2D, 1, &ID);
	Introspection::addTexture(ID);
	glTextureStorage2D(ID, 1, internalFormat, width, height);
	if(clear){
		glClearTexImage(ID, 0, format, dataType, data);
	}else if (data) {
		glTextureSubImage2D(ID, 0, 0, 0, width, height, format, dataType, data);
	}

	setFilter(GL_NEAREST, GL_NEAREST);
	setWrapMode(GL_CLAMP_TO_EDGE);

	if(mipmaps > 1){
		glGenerateTextureMipmap(ID);
	}

    if(useCudaGLinterop){
        cuda_handle = RenderingBase::CudaGLInterop::registerImage(ID, GL_TEXTURE_2D);
        checkCudaErrors(cudaGraphicsMapResources(1, &cuda_handle));
        cudaResourceDesc resDesc;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType = cudaResourceTypeArray;
        cudaArray_t array = nullptr;
        checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&array, cuda_handle, 0, 0));
        resDesc.res.array.array = array;
        checkCudaErrors(cudaCreateSurfaceObject(&surfObj, &resDesc));
        checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_handle));
    }else{
        cuda_handle = nullptr;
    }
}


Texture2D::~Texture2D() {
	Introspection::removeTexture(ID);
    if(this->useCudaGLinterop){
        checkCudaErrors(cudaDestroySurfaceObject(surfObj));
        RenderingBase::CudaGLInterop::unregisterImage(&cuda_handle);
    }
	glDeleteTextures(1, &ID);
	ID = 0;
}


unsigned char* Texture2D::getTextureData(const std::string& path, int nrChannels) const{
	std::cout << "Reading texture data from gpu mem: " << path << " " << data.width << "x" << data.height << std::endl;


	size_t bytes_per_pixel;
	if(data.type == GL_UNSIGNED_BYTE){
		bytes_per_pixel = 1;
	}else if(data.type == GL_HALF_FLOAT){
		bytes_per_pixel = 2;
	}else if(data.type == GL_FLOAT){
		bytes_per_pixel = 4;
	}

	size_t buff_size = data.width * data.height * nrChannels * bytes_per_pixel;
	unsigned char* buff = new unsigned char[buff_size];
	glGetTextureImage(ID, 0, data.format, data.type, buff_size, buff);

	return buff;
}

void Texture2D::saveEXR(const unsigned char* buff, int width, int height, std::string path, GLenum format) {
	EXRImage exr_image;
	InitEXRImage(&exr_image);
	EXRHeader exr_header;
	InitEXRHeader(&exr_header);

	exr_image.num_channels = 3;

	std::vector<short> images[3];
	images[0].resize(width * height);
	images[1].resize(width * height);
	images[2].resize(width * height);

	for (int i = 0; i < width * height; i++) {
		switch(format){
		case GL_RGBA:
			images[0][i] = ((short*)buff)[4*i+0];
			images[1][i] = ((short*)buff)[4*i+1];
			images[2][i] = ((short*)buff)[4*i+2];
			break;
		case GL_RGB:
			images[0][i] = ((short*)buff)[3*i+0];
			images[1][i] = ((short*)buff)[3*i+1];
			images[2][i] = ((short*)buff)[3*i+2];
			break;
		default:
			throw std::string("Unknown format for exr image");
		}
	}

	short* image_ptr[3];
	image_ptr[0] = &(images[2].at(0)); // B
	image_ptr[1] = &(images[1].at(0)); // G
	image_ptr[2] = &(images[0].at(0)); // R

	exr_image.images = (unsigned char**)image_ptr;
	exr_image.width = width;
	exr_image.height = height;

	exr_header.num_channels = 3;
	exr_header.channels = (EXRChannelInfo *)malloc(sizeof(EXRChannelInfo) * exr_header.num_channels);
	// Must be BGR(A) order, since most of EXR viewers expect this channel order.
	strncpy(exr_header.channels[0].name, "B", 255); exr_header.channels[0].name[strlen("B")] = '\0';
	strncpy(exr_header.channels[1].name, "G", 255); exr_header.channels[1].name[strlen("G")] = '\0';
	strncpy(exr_header.channels[2].name, "R", 255); exr_header.channels[2].name[strlen("R")] = '\0';

	exr_header.pixel_types = (int *)malloc(sizeof(int) * exr_header.num_channels);
	exr_header.requested_pixel_types = (int *)malloc(sizeof(int) * exr_header.num_channels);
	for (int i = 0; i < exr_header.num_channels; i++) {
	  exr_header.pixel_types[i] = TINYEXR_PIXELTYPE_HALF; // pixel type of input image
	  exr_header.requested_pixel_types[i] = TINYEXR_PIXELTYPE_HALF; // pixel type of output image to be stored in .EXR
	}

	const char* err;
	int ret = SaveEXRImageToFile(&exr_image, &exr_header, path.c_str(), &err);
	if (ret != TINYEXR_SUCCESS) {
	fprintf(stderr, "Save EXR err: %s\n", err);
	}
	printf("Saved exr file. [ %s ] \n", path.c_str());

	free(exr_header.channels);
	free(exr_header.pixel_types);
	free(exr_header.requested_pixel_types);
}

void Texture2D::saveToDisk(const std::string& path, int nrChannels) const {
	unsigned char* buff = getTextureData(path);
	if(path.ends_with(".exr")){
		saveEXR(buff, data.width, data.height, path, data.format);
	}else{
		stbi_flip_vertically_on_write(true);
		stbi_write_png(path.c_str(), data.width, data.height, nrChannels, buff, 0);
	}

	delete buff;
}


std::function<void()> Texture2D::saveToDiskLater(const std::string& path, int nrChannels) const{
	unsigned char* buff = getTextureData(path);
	stbi_flip_vertically_on_write(true);
	return [buff=buff, path=path, nrChannels=nrChannels, width=data.width, height=data.height, format=data.format](){

		if(path.ends_with(".exr")){
			saveEXR(buff, width, height, path, format);
		}else{
			std::stringstream ss;
			ss <<"Writing png to ";
			ss <<path;
			std::cout << ss.str() <<std::endl;
			stbi_write_png(path.c_str(), width, height, nrChannels, buff, 0);
		}

		delete buff;
	};
}

Texture2D::Texture2D(std::ifstream& f){
    struct Data{
        int width;
        int height;
        int internalFormat;
        int format;
        int type;
        bool useCudaGLinterop;
        size_t buff_size;
    } d;

    f.read((char*)&d, sizeof(Data));

    data = TextureData("", d.width, d.height, d.internalFormat, d.format, d.type, nullptr);
    useCudaGLinterop = d.useCudaGLinterop;

    size_t texels = d.width * d.height;

    char* buff = new char[d.buff_size];
    f.read(buff, d.buff_size);

    glCreateTextures(GL_TEXTURE_2D, 1, &ID);
    RenderingBase::Introspection::addTexture(ID);
    glTextureStorage2D(ID, 1, d.internalFormat, d.width, d.height);

    setFilter(GL_NEAREST, GL_NEAREST);
    setWrapMode(GL_CLAMP_TO_EDGE);

    glTextureSubImage2D(ID, 0, 0, 0, d.width, d.height, d.format, d.type, buff);
    delete[] buff;

    if(useCudaGLinterop){
        cuda_handle = RenderingBase::CudaGLInterop::registerImage(ID, GL_TEXTURE_3D);
    }
}

void Texture2D::saveToDisk(std::ofstream& f, bool override,
                                      GLenum overridenType, GLenum overridenInternalFormat){
    size_t texels = data.width * data.height;

    struct Data{
        int width;
        int height;
        int internalFormat;
        int format;
        int type;
        bool useCudaGLinterop;
        size_t buff_size;
    } d;

    const int nbytesPerTexel = RenderingBase::getBytesPerTexel(
            override ? overridenInternalFormat : data.internalFormat);

    d.width          = data.width;
    d.height         = data.height;
    d.internalFormat = override ? overridenInternalFormat : data.internalFormat;
    d.format         = data.format;
    d.type           = override ? overridenType : data.type;
    d.useCudaGLinterop = useCudaGLinterop;
    d.buff_size      = texels * nbytesPerTexel;

    f.write((char*)&d, sizeof(Data));

    char* buff = new char[d.buff_size];
    glGetTextureImage(ID, 0, data.format, override ? overridenType : data.type, d.buff_size, buff);
    f.write(buff, d.buff_size);
    delete[] buff;
}

void Texture2D::setFilter(GLenum minFilter, GLenum magFilter) {
	glTextureParameteri(ID, GL_TEXTURE_MIN_FILTER, minFilter);
	glTextureParameteri(ID, GL_TEXTURE_MAG_FILTER, magFilter);
}

void Texture2D::setWrapMode(GLenum wrapMode){
	glTextureParameteri(ID, GL_TEXTURE_WRAP_S, wrapMode);
	glTextureParameteri(ID, GL_TEXTURE_WRAP_T, wrapMode);
}


}

