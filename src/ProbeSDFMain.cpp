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

#include "sequence/Window.h"

#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#include "./sequence/cuda/helper_cuda.h"

void my_terminate_handler() {
	std::cout << "Unhandled exception" << std::endl;
	std::abort();
}


extern "C" void handle_aborts(int signal_number)
{
	switch(signal_number){
	case SIGABRT:
		std::cout <<"SIGABRT";
		break;
	case SIGSEGV:
		std::cout <<"SIGSEGV";
		break;
	case SIGTERM:
		std::cout <<"SIGTERM";
		break;
	case SIGFPE:
		std::cout <<"SIGFPE";
		break;
	default:
		std::cout <<signal_number;
		break;
	}
    std::cout << " signal received, shutting down." <<std::endl;
    std::flush(std::cout);

    signal(signal_number, SIG_DFL);
}

#include <barrier>
#include <iostream>
#include <string>
#include <thread>

int main(int argc, char* argv[]) {


    std::set_terminate(my_terminate_handler);
	signal(SIGABRT, &handle_aborts);
	signal(SIGSEGV, &handle_aborts);
	signal(SIGTERM, &handle_aborts);
	signal(SIGFPE, &handle_aborts);

	RenderingBase::Parameters::setParamsFile("params.txt");

	int samples = 16; //multisampling

    bool error = false;

    RenderingBase::Window w(std::string("ProbeSDF"), samples);
    try {
		w.mainloop(argc, argv);
	} catch (const char* msg) {
		std::cout << msg << std::endl;
        error = true;
	} catch (const std::string& msg) {
		std::cout << msg << std::endl;
        error = true;
	} catch (const std::bad_cast& e) {
		std::cout << e.what() << std::endl;
        error = true;
	}catch (const std::exception& e) {
        std::cout << e.what() << std::endl;
        error = true;
    }
    std::flush(std::cout);

	return error ? 1 : 0;
}





