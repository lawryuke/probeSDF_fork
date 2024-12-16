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
#include <assert.h>

#include <iostream>
#include <string>

#include "./opengl_loader/glad/glad.h"

#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#include "offscreen_context_init.h"

#include "sequence/cuda/helper_cuda.h"
#include "sequence/Sequence.h"
#include "sequence/ParamsConfigSubset.h"

int main(int argc, char *argv[]) {

    std::set_terminate(my_terminate_handler);
    signal(SIGABRT, &handle_aborts);
    signal(SIGSEGV, &handle_aborts);
    signal(SIGTERM, &handle_aborts);
    signal(SIGFPE, &handle_aborts);

    if(argc == 1 || (argc == 2 && argv[1] == std::string("--help"))){
        std::cout <<"Usage:" <<std::endl;
        std::cout <<"./build/Headless --help" <<std::endl;
        std::cout <<"./build/Headless --list-gpus" <<std::endl;
        std::cout <<"./build/Headless <path/to/scene_config.txt> <begin_frame> <end_frame> [additional params...]" <<std::endl;
        std::cout <<"./build/Headless --gpu <gpu_id> <path/to/scene_config.txt> <begin_frame> <end_frame> [additional params...]" <<std::endl;

        std::cout <<"Args:" <<std::endl;
        std::cout <<"--list-gpus\t\tPrints a list of the available EGL devices." <<std::endl;
        std::cout <<"gpu_id\t\tSelect an EGL device based on the list returned when using --list-gpus" <<std::endl;
        return 0;
    }
    if(argc == 2 && argv[1] == std::string("--list-gpus")){
        list_gpus();
        return 0;
    }

    bool selectedGPU = false;
    const int gpu_id = select_gpu(argc, argv, selectedGPU);

	std::string SceneConfigFile = argv[selectedGPU ? 3 : 1];
	std::string beginFrame = argv[selectedGPU ? 4 : 2];
	std::string endFrame = argv[selectedGPU ? 5 : 3];

	std::cout <<"Config File: " <<SceneConfigFile <<std::endl;
	std::cout <<"begin_frame: " <<beginFrame <<std::endl;
	std::cout <<"end_frame: " <<endFrame <<std::endl;

	const int beginFrame_int = std::atoi(beginFrame.c_str());
	const int endFrame_int = std::atoi(endFrame.c_str());

	try{
#ifdef _WIN32
        GLFWwindow* w = init_gpu("ProbeSDF_Headless");
        SharedContext sharedContext(w, EGL_Data{});
#else
        EGL_Data eglData = init_gpu_headless(gpu_id);
        SharedContext sharedContext(nullptr, eglData);
#endif
        init_cuda();

		RenderingBase::Parameters::setParamsFile("params.txt");
        RenderingBase::Parameters params = RenderingBase::Parameters("Window");
        RenderingBase::ShaderLoader shaderLoader("resources/shaders", "ProbeSDF");
        FW::FileWatcher listener;

		params.getString("SceneConfigFile") = SceneConfigFile;
		params.loadSubset(params.getString("SceneConfigFile"), params_config_subset);
		params.overwriteSubset(argc, argv);

		SequenceInfo info = SequenceLoader::load(
				params.getString("SceneConfigFile"),
				params.getString("Window#SequenceFile"),
				params.getString("Window#CalibrationFile"),
                params.getString("Window#ScheduleFile"), params);
		Sequence sequence = Sequence(info, sharedContext);

		for(int t = max(info.beginId, beginFrame_int); t <= min(info.endId, endFrame_int); t++){
			sequence.setTimestamp(t);
			sequence.loadImages();

			while(!sequence.areImagesLoaded()){
				sequence.loadImages();
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
			}

			sequence.prepareVolume();

			int prevPos = 0;
			while(sequence.optimize()){
				float progress = sequence.getProgress();
				int lod = sequence.getCurrentLOD();

				int barWidth = 70;
				int pos = barWidth * progress;
				if(pos != prevPos){
					std::cout << "[";
					for (int i = 0; i < barWidth; ++i) {
						if (i < pos) std::cout << "=";
						else if (i == pos) std::cout << ">";
						else std::cout << " ";
					}
					std::cout << "] " <<"LOD " <<lod <<" | " <<int(progress * 100.0f) << " %\r";
					std::cout.flush();
				}

			}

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



