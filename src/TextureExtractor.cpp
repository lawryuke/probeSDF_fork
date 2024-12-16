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
        std::cout <<"./build/TextureExtractor RES (vol.zip mesh.ply dest.png)+" <<std::endl;
        std::cout <<"./build/TextureExtractor --gpu <gpu_id> RES (vol.zip mesh.ply dest.png)+" <<std::endl;

        std::cout <<"Args:" <<std::endl;
        std::cout <<"--list-gpus\t\tPrints a list of the available EGL devices." <<std::endl;
        std::cout <<"gpu_id\t\tSelect an EGL device based on the list returned when using --list-gpus" <<std::endl;
        std::cout <<"RES\t\tResolution of the texture." <<std::endl;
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
        const int RES = atoi(argv[1]);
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

        for(int k=0; k<(argc-2) / 3; k++){
            std::string volPath = argv[3*k + 2];
            std::string meshPath = argv[3*k + 3];
            std::string texPath = argv[3*k + 4];
            auto mesh = std::make_unique<RenderingBase::VAO>();
            RenderingBase::ModelLoader::load(*mesh, meshPath, 0, false, "");

            request->reset(volPath);
            VolumetricDataLoader::importVolumetricData(loader, request);
            request->decompressed.wait(false);
            if(!request->file_exists){
                continue;
            }
            VolumetricDataLoader::uploadVolumetricData(sharedContext, request, grid, gridFileData);
            gridFileData.uploaded.wait(false);

            VolumetricDataLoader::finalSetupVolumetricData(dataManager, differentialRendering, grid, gridFileData);

            differentialRendering.extractMeshTexture(*mesh, texPath, RES, samples);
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





