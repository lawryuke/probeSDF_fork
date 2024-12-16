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

#include "volumetric_renderer/VolumetricRendererWindow.h"
#include "rendering_base/Parameters.h"

void my_terminate_handler() {
	std::cout << "Unhandled exception" << std::endl;
	std::abort();
}


extern "C" void handle_aborts(int signal_number)
{
	switch(signal_number){
	case SIGABRT:
		std::cerr <<"SIGABRT";
		break;
	case SIGSEGV:
		std::cerr <<"SIGSEGV";
		break;
	case SIGTERM:
		std::cerr <<"SIGTERM";
		break;
	case SIGFPE:
		std::cerr <<"SIGFPE";
		break;
	default:
		std::cerr <<signal_number;
		break;
	}
    std::cout << " signal received, shutting down." <<std::endl;
    std::flush(std::cout);
    signal(signal_number, SIG_DFL);
}

#include <iostream>
#include <string>
#include <thread>

int main(int argc, char* argv[]) {

	std::set_terminate(my_terminate_handler);
	signal(SIGABRT, &handle_aborts);
	signal(SIGSEGV, &handle_aborts);
	signal(SIGTERM, &handle_aborts);
	signal(SIGFPE, &handle_aborts);

	RenderingBase::Parameters::setParamsFile("volumetricRendererParams.txt");

	int samples = 4;

	try {
		VolumetricRendererWindow w(std::string("Volumetric Renderer"), samples);

		w.mainloop(argc, argv);
	} catch (const char* msg) {
		std::cerr << msg << std::endl;
	} catch (const std::string& msg) {
		std::cerr << msg << std::endl;
	} catch (const std::bad_cast& e) {
		std::cerr << e.what() << std::endl;
	}
    std::flush(std::cerr);


	return 0;
}





