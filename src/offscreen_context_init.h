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

#ifndef MYPROJECT_OFFSCREEN_CONTEXT_INIT_H
#define MYPROJECT_OFFSCREEN_CONTEXT_INIT_H

#include <string>
#include <iostream>
#include <signal.h>
#include <cuda_runtime_api.h>
#include <cuda_gl_interop.h>

#include "rendering_base/openglObjects.h"
#include "sequence/cuda/helper_cuda.h"

static void my_terminate_handler() {
    std::cout << "Unhandled exception" << std::endl;
    std::abort();
}

static void error_callback(int error, const char *description) {
    fprintf(stderr, "Error: %s\n", description);
    fflush(stderr);
}

static void framebuffer_size_callback(GLFWwindow *window, int width,
                                      int height) {
    glViewport(0, 0, width, height);
}

static void glad_callback_custom(const char *name, void *funcptr, int len_args,
                                 ...) {
    GLenum error_code;

    (void) funcptr;
    (void) len_args;

    error_code = glad_glGetError();

    if (error_code != GL_NO_ERROR) {
        std::string type("UNKNOWN");
        if (error_code == GL_INVALID_ENUM) {
            type = "GL_INVALID_ENUM";
        } else if (error_code == GL_INVALID_OPERATION) {
            type = "GL_INVALID_OPERATION";
        } else if (error_code == GL_INVALID_VALUE) {
            type = "GL_INVALID_VALUE";
        } else if (error_code == GL_INVALID_INDEX) {
            type = "GL_INVALID_INDEX";
        } else if (error_code == GL_INVALID_FRAMEBUFFER_OPERATION) {
            type = "GL_INVALID_FRAMEBUFFER_OPERATION";
        } else if (error_code == GL_OUT_OF_MEMORY) {
            type = "GL_OUT_OF_MEMORY";
        }

        std::cout << "ERROR " << error_code << " in " << name << " (" << type
                  << ")" << std::endl;

        if (error_code == GL_OUT_OF_MEMORY) {
            throw std::string("OpenGL Fatal Error: Out of memory");
        }
    }
}

static void myGlDebugCallback(GLenum source,
                              GLenum type,
                              GLuint id,
                              GLenum severity,
                              GLsizei length,
                              const GLchar *message,
                              const void *userParam){

    if(severity != GL_DEBUG_SEVERITY_NOTIFICATION){
        std::cout <<"" <<message <<std::endl;
    }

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

#ifndef _WIN32

static void list_gpus(){
    static const int MAX_DEVICES = 20;
    EGLDeviceEXT eglDevs[MAX_DEVICES];
    EGLint numDevices;

    PFNEGLQUERYDEVICESEXTPROC eglQueryDevicesEXT =
            (PFNEGLQUERYDEVICESEXTPROC) eglGetProcAddress("eglQueryDevicesEXT");

    PFNEGLQUERYDEVICESTRINGEXTPROC eglQueryDeviceStringEXT =
            (PFNEGLQUERYDEVICESTRINGEXTPROC) eglGetProcAddress("eglQueryDeviceStringEXT");

    eglQueryDevicesEXT(MAX_DEVICES, eglDevs, &numDevices);

    for(int i=0; i<numDevices; i++){
        std::cout <<"\nDevice " <<i <<std::endl;
        const char* extensions = eglQueryDeviceStringEXT(eglDevs[i], EGL_EXTENSIONS);
        std::cout <<"extensions: " <<extensions <<std::endl;

        if(std::string(extensions).find("EGL_EXT_device_query_name") != std::string::npos){
            #define EGL_RENDERER_EXT 0x335F
            const char* name = eglQueryDeviceStringEXT(eglDevs[i], EGL_RENDERER_EXT);
            std::cout <<"name: " <<name <<std::endl;
        }else{
            std::cout <<"name: " <<"unknown" <<std::endl;
        }
    }
}

static int select_gpu(int argc, char* argv[], bool& selectedGPU){
    static const int MAX_DEVICES = 20;
    EGLDeviceEXT eglDevs[MAX_DEVICES];
    EGLint numDevices;

    PFNEGLQUERYDEVICESEXTPROC eglQueryDevicesEXT =
            (PFNEGLQUERYDEVICESEXTPROC) eglGetProcAddress("eglQueryDevicesEXT");

    eglQueryDevicesEXT(MAX_DEVICES, eglDevs, &numDevices);


    int gpu_id = 0;
    selectedGPU = false;
    if(argc > 2 && argv[1] == std::string("--gpu")){
        gpu_id = atoi(argv[2]);
        selectedGPU = true;
        if(gpu_id < 0 || gpu_id >= numDevices){
            std::cout <<"Out of range gpu id: " <<gpu_id <<", defaulting to 0." <<std::endl;
            gpu_id = 0;
        }
    }
    std::cout <<"Selected gpu: " <<gpu_id <<std::endl;
    return gpu_id;
}

EGL_Data init_gpu_headless(const int gpu_id){
    static const EGLint configAttribs[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_BLUE_SIZE, 8,
            EGL_GREEN_SIZE, 8,
            EGL_RED_SIZE, 8,
            EGL_DEPTH_SIZE, 8,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
            EGL_NONE };

    EGL_Data eglData;
    eglData.eglCreateContext = eglCreateContext;
    eglData.eglMakeCurrent = eglMakeCurrent;

    static const int MAX_DEVICES = 4;
    EGLDeviceEXT eglDevs[MAX_DEVICES];
    EGLint numDevices;

    PFNEGLQUERYDEVICESEXTPROC eglQueryDevicesEXT =
            (PFNEGLQUERYDEVICESEXTPROC) eglGetProcAddress("eglQueryDevicesEXT");

    eglQueryDevicesEXT(MAX_DEVICES, eglDevs, &numDevices);

    std::cout << "Detected " << numDevices << " devices." << std::endl;

    PFNEGLGETPLATFORMDISPLAYEXTPROC eglGetPlatformDisplayEXT =
            (PFNEGLGETPLATFORMDISPLAYEXTPROC) eglGetProcAddress(
                    "eglGetPlatformDisplayEXT");

    // 1. Initialize EGL
    eglData.eglDisplay = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT,
                                                  eglDevs[gpu_id], 0);

//	  EGLDisplay eglDpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);

    EGLint major, minor;

    eglInitialize(eglData.eglDisplay, &major, &minor);

    std::cout << "EGL version: " << major << "." << minor << std::endl;

    // 2. Select an appropriate configuration
    EGLint numConfigs;
    eglChooseConfig(eglData.eglDisplay, configAttribs, &eglData.eglConfig, 1, &numConfigs);

    // 3. Create a surface
//	  EGLSurface eglSurf = eglCreatePbufferSurface(eglDpy, eglCfg,
//	                                               pbufferAttribs);

// 4. Bind the API
    eglBindAPI(EGL_OPENGL_API);

    // 5. Create a context and make it current
    eglData.eglContext = eglCreateContext(eglData.eglDisplay, eglData.eglConfig, EGL_NO_CONTEXT,
                                          NULL);

    eglMakeCurrent(eglData.eglDisplay, nullptr, nullptr, eglData.eglContext);

    gladLoadGLLoader((GLADloadproc) eglGetProcAddress);
    glad_set_post_callback(glad_callback_custom);
    glDebugMessageCallback(myGlDebugCallback, nullptr);

    std::cout << "GL Version: " << glGetString(GL_VERSION) << std::endl;
    std::cout << "GL Vendor: " << glGetString(GL_VENDOR) << std::endl;
    std::cout << "GL Renderer: " << glGetString(GL_RENDERER) << std::endl;
    std::cout << "GLSL Version: " << glGetString(GL_SHADING_LANGUAGE_VERSION) << std::endl;

    return eglData;
}

#else

static void list_gpus(){
    std::cout <<"Listing available GPUs is only possible on linux with EGL." <<std::endl;
}

static int select_gpu(int argc, char* argv[], bool& selectedGPU){
    int gpu_id = 0;
    selectedGPU = false;
    if(argc > 2 && argv[1] == std::string("--gpu")){
        selectedGPU = true;
    }
    std::cout <<"Selecting the GPU is only possible on linux with EGL." <<std::endl;
    return gpu_id;
}

#endif

static GLFWwindow* init_gpu(std::string title){
    if (!glfwInit())
        throw "Error while initializing GLFW";

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_FALSE);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_API, GLFW_TRUE);
    glfwWindowHint(GLFW_SAMPLES, 0);
    glfwWindowHint(GLFW_MAXIMIZED, GLFW_FALSE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
//    glfwWindowHint(GLFW_VISIBLE, GLFW_TRUE);
    glfwWindowHint(GLFW_CONTEXT_ROBUSTNESS, GLFW_LOSE_CONTEXT_ON_RESET);

    GLFWwindow* w = glfwCreateWindow(200, 200, title.c_str(), NULL, NULL);
    if (!w) {
        glfwTerminate();
        throw std::string("Error while creating the window");
    }

    glfwMakeContextCurrent(w);
    gladLoadGLLoader((GLADloadproc) glfwGetProcAddress);

    std::cout << "GL Version: " << glGetString(GL_VERSION) << std::endl;
    std::cout << "GL Vendor: " << glGetString(GL_VENDOR) << std::endl;
    std::cout << "GL Renderer: " << glGetString(GL_RENDERER) << std::endl;
    std::cout << "GLSL Version: " << glGetString(GL_SHADING_LANGUAGE_VERSION) << std::endl;

    glfwSetErrorCallback(error_callback);
    glad_set_post_callback(glad_callback_custom);
    glDebugMessageCallback(myGlDebugCallback, nullptr);
    glfwSetFramebufferSizeCallback(w, framebuffer_size_callback);

    glfwSwapInterval(1);

    return w;
}

static void init_cuda(){
    uint32_t gl_device_count;
    int gl_device_id;
    checkCudaErrors(cudaGLGetDevices(&gl_device_count,&gl_device_id,1,cudaGLDeviceListAll));
    int cuda_device_id = gl_device_id;
    checkCudaErrors(cudaSetDevice(cuda_device_id));

    cudaDeviceProp props;
    checkCudaErrors(cudaGetDeviceProperties(&props,gl_device_id));
    std::cout <<"GL DEVICE:   " <<props.name <<", SMs: " <<props.multiProcessorCount <<std::endl;
    checkCudaErrors(cudaGetDeviceProperties(&props,cuda_device_id));
    std::cout <<"CUDA DEVICE: " <<props.name <<", SMs: " <<props.multiProcessorCount <<std::endl;
}

#endif //MYPROJECT_OFFSCREEN_CONTEXT_INIT_H
