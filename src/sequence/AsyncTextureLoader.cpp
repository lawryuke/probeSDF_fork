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

#include "AsyncTextureLoader.h"

#include "../rendering_base/Texture2D.h"
#include "../rendering_base/openglObjects.h"
#include <chrono>

#include "../glm/vec4.hpp"

bool FrameRequests::exists(int timestamp) {
	return requests.find(timestamp) != requests.end();
}

std::shared_ptr<Frame>& FrameRequests::get(int timestamp) {
	return requests.find(timestamp)->second;
}

std::shared_ptr<Frame>& FrameRequests::add(int timestamp, int count, bool hasSilhouettes, bool hasMasks) {
//	std::cout << "Requesting timestamp " << timestamp << " with " << count
//			<< " images." << std::endl;

	return requests.try_emplace(timestamp,
			std::make_shared<Frame>(timestamp, count, hasSilhouettes, hasMasks)).first->second;
}

void FrameRequests::remove(int timestamp) {
//	std::cout << "Deleting timestamp " << timestamp << std::endl;

	requests.erase(requests.find(timestamp));
}

void FrameRequests::removeOldRequests(const std::vector<int> &timestamps) {
	for (auto it = requests.cbegin(), next_it = it; it != requests.cend(); it = next_it) {
		++next_it;
		if (std::find(timestamps.begin(), timestamps.end(), it->first)
				== timestamps.end()) {
//			std::cout << "Deleting timestamp " << it->second->timestamp << std::endl;
			requests.erase(it);
		}
	}
}

AsyncTextureLoader::AsyncTextureLoader(std::vector<ImageLOD>& imageLODs,
		AsyncLoader& imageLoader,
		SharedContext& sharedContext,
		std::unique_ptr<Backgrounds>& backgrounds) :
		imageLODs(imageLODs),
		imageLoader(imageLoader),
		sharedContext(sharedContext),
		backgrounds(backgrounds){

}

AsyncTextureLoader::~AsyncTextureLoader() {
}

bool AsyncTextureLoader::update(std::vector<int> timestamps, int selectedTimeStamp,
		int nbCameras,
		const std::string& sequenceDir,
		const std::string& silhouettesDir,
		bool loadSilhouettes,
        bool hasMasks,
        vec4 baseBGColor) {

	FrameRequests& requests = multiviewLoadingRequests;

    imageLoader.checkErrors();

    const u8vec4 bg_uint8 = u8vec4(vec4(vec3(baseBGColor) * 255.0f, 0.0f));

    const auto& load = [&](int timestamp, std::shared_ptr<Frame> &frame, int camIndex){
		const auto &camData = imageLODs.at(0).cameras.at(camIndex);
		std::string path = camData.pathOfNthImage(sequenceDir, timestamp, false, false);
        std::string silhouettePath = camData.pathOfNthImage(silhouettesDir, timestamp, true, false);
        std::string maskPath = camData.pathOfNthImage(sequenceDir, timestamp, false, true);
        if(frame->hasMasks && camData.maskPath == ""){
            throw std::string("Error, Masks have been requested but mask_path is empty. The file sequence.xml must contain a mask_path entry.");
        }
		imageLoader.exec([camIndex, timestamp, path, silhouettePath, maskPath, frame, bg_uint8]() {
            auto img = RenderingBase::Texture2D::readTextureData(path, false);

            if(frame->hasSilhouettes){
                frame->appendSilhouette(ImageLoadingTask { camIndex, timestamp,
                                                           RenderingBase::Texture2D::readTextureData(silhouettePath, false, 1) });
            }
            if(frame->hasMasks){
                auto res = RenderingBase::Texture2D::readTextureData(maskPath, false, 1);
                auto c = res.data.get(); // mask data
                auto c0 = (u8vec4*)img.data.get(); // rgba data

                // Replace the rgb pixel value with the constant background color for all the pixels outside of the mask
                for(int i=0; i<res.width * res.height; i++){
                    if(c[i] < 128){
                        c0[i] = bg_uint8;
                    }
                }

                // apply a box blur on the mask
                const int K = 2;
                const auto& convolveX = [c, K](int x, int y, int w, int h){
                    float f = 0.0f;
                    for(int i=-K; i<=+K; i++){
                        f += c[clamp(x+i, 0, w-1) + y * w];
                    }
                    return uint(f / (2*K+1));
                };
                const auto& convolveY = [c, K](int x, int y, int w, int h){
                    float f = 0.0f;
                    for(int j=-K; j<=+K; j++){
                        f += c[x + clamp(y+j, 0, h-1) * w];
                    }
                    return uint(f / (2*K+1));
                };

                unsigned char* convolved = new unsigned char[res.width * res.height];
                for(int i=0; i<res.width * res.height; i++){
                    convolved[i] = convolveX(i % res.width, i / res.width, res.width, res.height);
                }
                memcpy(c, convolved, res.width * res.height);
                for(int i=0; i<res.width * res.height; i++){
                    convolved[i] = convolveY(i % res.width, i / res.width, res.width, res.height);
                }
                memcpy(c, convolved, res.width * res.height);
                delete[] convolved;

                frame->appendMask(ImageLoadingTask { camIndex, timestamp, std::move(res) });


                // copy the mask into the alpha component
                assert(img.internalFormat == GL_RGBA8);
                for(int i=0; i<img.width * img.height; i++){
                    c0[i].w = c[i];
                }

            }
            frame->appendImage(ImageLoadingTask {camIndex, timestamp, std::move(img)});
        });
    };

    bool allocatedTexture = false;
	requests.removeOldRequests(timestamps);
	for(int timestamp : timestamps){
		if (requests.exists(timestamp)) {
			std::shared_ptr<Frame> & frame = requests.get(timestamp);
			if (frame->isCompleted()) {
				if(timestamp != selectedTimeStamp){
					frame->setUploaded(false);
				}else if(!frame->isUploaded() && allTransferBuffersAvailable){
					async_upload(frame, allocatedTexture);
				}
			}

		} else {
			std::shared_ptr<Frame> &frame = requests.add(timestamp, nbCameras, loadSilhouettes, hasMasks);
			for(int i=0; i<nbCameras; i++){
				load(timestamp, frame, i);
			}
		}
	}

    return allocatedTexture;
}

void AsyncTextureLoader::syncReloadFrame(int selectedTimeStamp, bool& allocatedTexture) {
	if(multiviewLoadingRequests.exists(selectedTimeStamp)){
		auto& frame = multiviewLoadingRequests.get(selectedTimeStamp);
		frame->uploaded = false;
		async_upload(frame, allocatedTexture);
		sharedContext.waitForAll();
	}else{
        allocatedTexture = false;
	}
}

void AsyncTextureLoader::async_upload(std::shared_ptr<Frame>& frame, bool& allocatedTexture) {
	allTransferBuffersAvailable = false;

	uint32_t width = 0, height = 0;
	for(auto& img : frame->images){
		width = std::max(width, (uint32_t)img.result.width);
		height = std::max(height, (uint32_t)img.result.height);
	}

	const int rgba8_size = 4;
	const int rgba16f_size = 8;
	uint32_t data_size = (width * height * rgba8_size);

	for(TransferBuffer& buff : transfer_buffers){
		buff.realloc(data_size);
	}

    allocatedTexture = false;
	for (auto &t : frame->images) {
		auto& tex = imageLODs.at(0).cameras.at(t.camIndex).texture;
		if(tex && tex->getData().sameSizeAndInternalFormat(t.result)){
			continue;
		}
		auto data = t.result.emptyCopy();
		tex = std::make_unique<RenderingBase::Texture2D>(data, true, 1, true);
		tex->makeBindless();
		tex->makeTextureHandleResident(true);
		tex->makeImageHandleResident(true, GL_READ_WRITE);
        allocatedTexture = true;
	}

	if(frame->hasSilhouettes && backgrounds){
		for (auto &t : frame->silhouettes) {
			auto& tex = backgrounds->getSilhouettes().at(t.camIndex);
			if(tex && tex->getData().sameSizeAndInternalFormat(t.result)){
				continue;
			}
			auto data = t.result.emptyCopy();
			tex = std::make_unique<RenderingBase::Texture2D>(data, true, 1, true);
			tex->makeBindless();
			tex->makeTextureHandleResident(true);
			tex->makeImageHandleResident(true, GL_READ_WRITE);
		}
	}

	sharedContext.scheduleTask([this, frame](){
		auto t0 = std::chrono::system_clock::now();

        int k = 0;

        const auto gl_load = [this, &k](ImageLoadingTask& t, TexturePtr & tex){
            const uint32_t data_size = t.result.width * t.result.height * RenderingBase::getBytesPerTexel(t.result.internalFormat);
            const unsigned char* ptr = t.result.data.get();
            transfer_buffers[k].waitForSync();
            memcpy(transfer_buffers[k].mappedPtr, ptr, data_size);
            transfer_buffers[k].buffer.bind();

            tex->makeTextureHandleResident(true);
            tex->makeImageHandleResident(true, GL_READ_WRITE);
            glTextureSubImage2D(tex->getID(), 0, 0, 0, tex->getWidth(), tex->getHeight(), tex->getData().format, tex->getData().type, nullptr);

            transfer_buffers[k].buffer.unbind();
            transfer_buffers[k].sync();
            k = (k+1) % transfer_buffers.size();
        };

		for (auto &t : frame->images) {
            gl_load(t, imageLODs.at(0).cameras.at(t.camIndex).texture);
		}

		if(frame->hasSilhouettes && backgrounds){
			for (auto &t : frame->silhouettes) {
                gl_load(t, backgrounds->getSilhouettes().at(t.camIndex));
			}
		}

		for(TransferBuffer& buff : transfer_buffers){
			buff.waitForSync();
		}

		if(frame->hasSilhouettes && backgrounds){

			auto& imgLOD = imageLODs.at(0);
			for(int i=0; i<backgrounds->getNumCameras(); i++){
				auto& tex = backgrounds->getImages(0).at(i);
				if(!tex)continue;
				tex->makeTextureHandleResident(true);
				tex->makeImageHandleResident(true, GL_READ_WRITE);
			}

			backgrounds->recombineSilhouettes(imageLODs.at(0));
			glFlush();

			for(int i=0; i<backgrounds->getNumCameras(); i++){
				auto& tex = backgrounds->getImages(0).at(i);
				if(!tex)continue;
				tex->makeTextureHandleResident(false);
				tex->makeImageHandleResident(false, GL_READ_WRITE);
			}

			for (auto &t : frame->silhouettes) {
				auto& tex = backgrounds->getSilhouettes().at(t.camIndex);
				tex->makeTextureHandleResident(false);
				tex->makeImageHandleResident(false, GL_READ_WRITE);
			}

		}


		for (auto &t : frame->images) {
			auto& tex = imageLODs.at(0).cameras.at(t.camIndex).texture;
			tex->makeTextureHandleResident(false);
			tex->makeImageHandleResident(false, GL_READ_WRITE);
		}

		allTransferBuffersAvailable = true;
		frame->setUploaded(true);

        glFinish();

		auto t1 = std::chrono::system_clock::now();
		auto time = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0);
		std::cout <<"Uploaded "<<frame->count <<" image(s) in " <<time.count() <<"ms for timestamp " <<frame->timestamp <<std::endl;

	});

}

