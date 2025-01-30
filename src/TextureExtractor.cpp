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

#include <string>
#include <iostream>

#include <exception>
#include <signal.h>
#include <thread>
#include <assert.h>
#include <cstdint>
#include <deque>

#include "rendering_base/Parameters.h"
#include "rendering_base/ModelLoader.h"
#include "rendering_base/openglObjects.h"

#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>

#include "sequence/cuda/helper_cuda.h"
#include "sequence/SequenceLoader.h"
#include "sequence/ReconstructionVolume.h"
#include "sequence/DifferentialRendering.h"
#include "sequence/DataManager.h"
#include "sequence/VolumetricDataLoader.h"

#include "offscreen_context_init.h"



int main(int argc, char* argv[]) {

	std::set_terminate(my_terminate_handler);
	signal(SIGABRT, &handle_aborts);
	signal(SIGSEGV, &handle_aborts);
	signal(SIGTERM, &handle_aborts);
	signal(SIGFPE, &handle_aborts);

    if(argc == 1 || (argc == 2 && argv[1] == std::string("--help"))){
        std::cout <<"Extracts a texture from a 3D reconstruction using an unwrapped mesh." <<std::endl;
        std::cout <<"Usage:" <<std::endl;
        std::cout <<"./build/TextureExtractor --help" <<std::endl;
        std::cout <<"./build/TextureExtractor --list-gpus" <<std::endl;
        std::cout <<"./build/TextureExtractor RES schedule.json UsePerCameraLatentCode CameraIndex (vol.zip mesh.ply dest.png)+" <<std::endl;
        std::cout <<"./build/TextureExtractor --gpu <gpu_id> RES schedule.json  UsePerCameraLatentCode CameraIndex (vol.zip mesh.ply dest.png)+" <<std::endl;

        std::cout <<"Args:" <<std::endl;
        std::cout <<"--list-gpus\t\tPrints a list of the available EGL devices." <<std::endl;
        std::cout <<"gpu_id\t\tSelect an EGL device based on the list returned when using --list-gpus" <<std::endl;
        std::cout <<"RES\t\tResolution of the texture." <<std::endl;
        std::cout <<"schedule.json\t\tPath to the schedule.json configuration file." <<std::endl;
        std::cout <<"UsePerCameraLatentCode\t\t1 to generate the colors using the learned per cam latent codes, 0 else." <<std::endl;
        std::cout <<"CameraIndex\t\tIndex of the camera from which the latent code should be selected." <<std::endl;
        std::cout <<"vol.zip\t\tPath to the output of the reconstruction algorithm." <<std::endl;
        std::cout <<"mesh.ply\t\tPath to the mesh whose texture should be extracted. The mesh must contain valid UV coordinates." <<std::endl;
        std::cout <<"dest.png\t\tPath to the texture to be created." <<std::endl;
        return 0;
    }
    if(argc == 2 && argv[1] == std::string("--list-gpus")){
        list_gpus();
        return 0;
    }

    bool selectedGPU = false;
    const int gpu_id = select_gpu(argc, argv, selectedGPU);

	try {
        const int arg_offset = selectedGPU ? 2 : 0;
        const int RES = atoi(argv[1 + arg_offset]);
        const std::string ScheduleFile = argv[2 + arg_offset];
        const int samples = 16;

#ifdef _WIN32
        GLFWwindow* w = init_gpu("TextureExtractor");
        SharedContext sharedContext(w, EGL_Data{});
#else
        EGL_Data eglData = init_gpu_headless(gpu_id);
        SharedContext sharedContext(nullptr, eglData);
#endif
        init_cuda();

        AsyncLoader loader;
        RenderingBase::Parameters::setParamsFile("params.txt");
        RenderingBase::Parameters params = RenderingBase::Parameters("TextureExtractor");
        RenderingBase::ShaderLoader shaderLoader("resources/shaders", "TextureExtractor");

        SequenceLoader::loadHeaders ([](auto& m){});

        DataManager dataManager;
        ReconstructionVolume reconstructionVolume(dataManager);
        SparseGrid grid(dataManager);
        DifferentialRendering differentialRendering(dataManager, reconstructionVolume, nullptr);

        sharedContext.waitForAll();


        auto request = std::make_shared<VolumetricDataLoader::VolumetricDataLoadingRequest>();
        auto gridFileData = SparseGrid::GridFileData();

        dataManager.schedule.read(ScheduleFile);

        const bool UsePerCamLatentCodes = atoi(argv[3 + arg_offset]);
        dataManager.getOptimizePerCamLatentCode() = UsePerCamLatentCodes;

        const int maxFramesInFlight = 1;
        std::deque<std::shared_ptr<BindlessBuffer<char>>> transfer_buffers;
        for(int i=0; i<maxFramesInFlight; i++){
            transfer_buffers.push_back(std::make_shared<BindlessBuffer<char>>());
        }

        for(int k=0; k<(argc-arg_offset-5) / 3; k++){
            std::string volPath = argv[3*k + 5 + arg_offset];
            std::string meshPath = argv[3*k + 6 + arg_offset];
            std::string texPath = argv[3*k + 7 + arg_offset];
            auto mesh = std::make_unique<RenderingBase::VAO>();
            RenderingBase::ModelLoader::load(*mesh, meshPath, 0, false, "");

            request->reset(volPath);

            VolumetricDataLoader::importVolumetricData(loader, request);
            request->decompressed.wait(false);
            if(!request->file_exists){
                continue;
            }

            {
                auto glBuff = std::move(transfer_buffers.front());
                transfer_buffers.pop_front();
                auto size = request->f->getSize();
                if (size > glBuff->getDataSize()) {
                    const int flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
                    glBuff->storeData(nullptr, size, GL_DYNAMIC_STORAGE_BIT | flags);
                    glBuff->mapped_ptr = glMapNamedBufferRange(glBuff->getID(), 0, size, flags);
                }
                request->glBuff = std::move(glBuff);
            }

            {
                const auto start = std::chrono::high_resolution_clock::now();
                memcpy(request->glBuff->mapped_ptr, request->f->getPtr(), request->f->getSize());
                const auto end = std::chrono::high_resolution_clock::now();
                request->upload_time_ms =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() * 1.0E-6;
                request->uploaded2gpu.test_and_set();
                request->uploaded2gpu.notify_one();
            }

            VolumetricDataLoader::uploadVolumetricData(sharedContext, request, grid, gridFileData);
            gridFileData.uploaded.wait(false);


            const auto start_main_prepare = std::chrono::high_resolution_clock::now();
            VolumetricDataLoader::finalSetupVolumetricData(dataManager, differentialRendering, grid, gridFileData);
            const auto end_main_prepare = std::chrono::high_resolution_clock::now();
            double main_prepare_ms = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    end_main_prepare - start_main_prepare).count() * 1.0E-6;

            size_t size = request->f->tellg();
            request->isBeingUploaded = false;
            request->uploaded2gpu.clear();
            transfer_buffers.push_back(std::move(request->glBuff));

            std::cout << "Finished Loading Frame. " << std::endl;
            std::cout << "Decompress: " << request->decompress_time_ms
                      << "ms | Upload: " << request->upload_time_ms <<"ms | Copy: "
                      <<gridFileData.copy_time_ms << "ms | Prepare: "
                      << main_prepare_ms << "ms | Size: " <<RenderingBase::prettyPrintMem(size) << std::endl;

            gridFileData.isBeingUploaded = false;
            gridFileData.uploaded.clear();

            const int num_cameras = (int)dataManager.sparseGridData.mlp.color_correct_buffer.getSize();
            const int CameraIndex = clamp(atoi(argv[4 + arg_offset]), 0, num_cameras-1);


            differentialRendering.extractMeshTexture(*mesh, texPath, RES, samples, CameraIndex);
        }

    #ifdef __linux__
        eglTerminate(eglData.eglDisplay);
    #endif

    } catch (const char* msg) {
		std::cerr << msg << std::endl;
        return -1;
	} catch (const std::string& msg) {
		std::cerr << msg << std::endl;
        return -1;
	} catch (const std::bad_cast& e) {
		std::cerr << e.what() << std::endl;
        return -1;
	}
    std::flush(std::cerr);

	return 0;
}





