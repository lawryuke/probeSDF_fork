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

#include "VolumetricDataLoader.h"

#include "../minizip/zip.h"
#include "../minizip/unzip.h"
#include "SceneReferenceFrame.h"

#include <exception>

void VolumetricDataLoader::exportVolumetricData(
        AsyncLoader& async,
        DataManager &dataManager,
        SparseGrid& grid,
        const std::string &path,
        int beginID,
        int endID,
        int timestamp) {

    std::cout <<"Exporting volumetric data to " <<path <<std::endl;

    const int currentLOD = dataManager.getCurrentLOD();

    auto& lod = dataManager.imageLODs[currentLOD];

    std::shared_ptr<std::stringstream> f = std::make_shared<std::stringstream>(std::ios::in | std::ios::out | std::ios::binary);

    scene_params p;
    p.beginID = beginID;
    p.endID = endID;
    p.timestamp = timestamp;
    p.minCorner = dataManager.getReconstructionVolumeMinCorner();
    p.voxelSize = dataManager.getReconstructionVoxelSize();
    p.extent = dataManager.getReconstructionVolumeExtent();
    p.tsdfCutoff = dataManager.getTSDFInverseSlope();
    p.step_size = dataManager.getMinStepSize();
    p.sigma = dataManager.getGaussianKernelSigma();
    p.limitMultiplier = dataManager.getAllocationLimitMultiplier();
    p.currentIteration = dataManager.currentIteration;
    p.currentLOD = currentLOD;

    for(int i=0; i<MAX_LODS; i++){
        p.densities[i] = dataManager.getLerpedDensity();
    }

    p.SceneScale = SceneReferenceFrame::getSceneScale();
    p.RotationEuler = SceneReferenceFrame::getSceneRotationEuler();
    p.Translation = SceneReferenceFrame::getSceneTranslation();
    p.ScaleMatrix = SceneReferenceFrame::getScaleMatrix();
    p.exposure = SceneReferenceFrame::getRenderExposure();

    f->write((const char*)&p, sizeof(scene_params));
    f->write((const char*)&dataManager.encodingData, sizeof(dataManager.encodingData));

    grid.saveToDisk(*f); // this must be carried out by the main thread since we read opengl data

    async.exec([path= path, f = std::move(f)] (){
        // handle the compression and file writing on another thread
        zipFile zip = zipOpen(path.c_str(), APPEND_STATUS_CREATE);
        zip_fileinfo zipfi = {};
        zipOpenNewFileInZip(zip, "vol.bin", &zipfi, nullptr, 0u,
                            nullptr,
                            0u, "Binary volume data", Z_DEFLATED, Z_DEFAULT_COMPRESSION);

        f->seekp(0, std::ios::end);
        const size_t size = f->tellp();
        f->seekg(0, std::ios::beg);
        std::unique_ptr<char[]> buff(new char[size]);
        f->read(buff.get(), size);
        if(size > uint32_t (-1)){
            throw std::invalid_argument("Buffer size exceeds 4G.");
        }
        zipWriteInFileInZip(zip, buff.get(), (unsigned int)size);
        buff.reset();
        zipCloseFileInZip(zip);
        zipClose(zip, "");
    });

}

void VolumetricDataLoader::importVolumetricData(
        AsyncLoader& async,
        std::shared_ptr<VolumetricDataLoadingRequest>& request) {

    request->decompressed.clear();

    async.exec([request](){
        const auto start_decompress = std::chrono::high_resolution_clock::now();

        std::cout <<"Importing volumetric data from " <<request->path <<std::endl;

        auto f = std::stringstream(std::ios::in | std::ios::out | std::ios::binary);

        // unzip on a worker thread
        unzFile zip = unzOpen(request->path.c_str());
        if(zip == nullptr){
            std::cout <<std::string("File ") + request->path + " does not exist" <<std::endl;
            request->file_exists = false;
            request->decompressed.test_and_set();
            request->decompressed.notify_one();
            return;
        }
        unzLocateFile(zip, "vol.bin", 1);
        unzOpenCurrentFile(zip);
        {
            std::vector<char> buff(8192 * 1024, 0);
            int ret = 0;
            do{
                ret = unzReadCurrentFile(zip, buff.data(), (unsigned int)buff.size());
                f.write(buff.data(), ret);
            }while(ret > 0);
        }
        unzCloseCurrentFile(zip);
        unzClose(zip);


        size_t size = f.tellp();
        std::vector<char> vec(size, 0);
        f.seekg(0, std::ios_base::beg);
        f.read(vec.data(), size);

        request->f = std::make_unique<contiguous_istream>(std::move(vec));


        const auto end_decompress = std::chrono::high_resolution_clock::now();
        request->decompress_time_ms = std::chrono::duration_cast<std::chrono::nanoseconds>(end_decompress - start_decompress).count() * 1.0E-6;

        request->file_exists = true;
        request->decompressed.test_and_set();
        request->decompressed.notify_one();
    });
}

void VolumetricDataLoader::uploadVolumetricData(
        SharedContext& sharedContext,
        std::shared_ptr<VolumetricDataLoadingRequest>& request,
        SparseGrid& grid,
        SparseGrid::GridFileData& gridFileData){

    gridFileData.uploaded.clear();

    sharedContext.scheduleTask([rq= request, &grid, &gridFileData](){
        scene_params params = {};
        EncodingData data = {};

        // upload to GL with the shared context

        glFinish();
        const auto start_copy = std::chrono::high_resolution_clock::now();

        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        rq->f->seekg(0, std::ios_base::beg);
        rq->f->read((char*)&params, sizeof(scene_params));
        rq->f->read((char*)&data, sizeof(EncodingData));

        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, rq->glBuff->getID());
        grid.loadFromDisk(*(rq->f), gridFileData, params, data, rq->glBuff->getID());
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

        const auto end_copy = std::chrono::high_resolution_clock::now();

        gridFileData.copy_time_ms = std::chrono::duration_cast<std::chrono::nanoseconds>(end_copy - start_copy).count() * 1.0E-6;
        gridFileData.uploaded.test_and_set();
        gridFileData.uploaded.notify_one();
    });
}

void VolumetricDataLoader::finalSetupVolumetricData(
        DataManager& dataManager,
        DifferentialRendering& differentialRendering,
        SparseGrid& grid,
        SparseGrid::GridFileData& gridFileData) {

    grid.loadToMainThread(gridFileData);

    auto &gridData = dataManager.sparseGridData;
//    grid.DisplayedGridLevel = 0;
    gridData.initialized = true;

    const ivec3 dims = ivec3(gridData.tsdf->getWidth(), gridData.tsdf->getHeight(), gridData.tsdf->getDepth());

    auto bigEnough = [](std::unique_ptr<Texture3D> &tex, const ivec3 dims) {
        return tex && tex->getWidth() >= dims.x && tex->getHeight() >= dims.y && tex->getDepth() >= dims.z;
    };

    if (!bigEnough(gridData.convolved_tsdf, dims)) {
        dataManager.allocateVoxelTexture(true, dims, 1, 2, gridData.convolved_tsdf, true);
    }
    if (!bigEnough(gridData.normals, dims)) {
        dataManager.allocateVoxelTexture(true, dims, 4, 2, gridData.normals, true);
    }
    if (!bigEnough(gridData.voxels_colors, dims)) {
        dataManager.allocateVoxelTexture(true, dims, 4, 2, gridData.voxels_colors, true);
    }

    const ivec3 fineOccupancySize = gridData.blockDescriptorLevel[1]->occupancy->getDims();
    if(!bigEnough(gridData.fineOccupancyNeighbors1, fineOccupancySize)){
        gridData.fineOccupancyNeighbors1 = std::make_unique<Texture3D>(fineOccupancySize.x, fineOccupancySize.y, fineOccupancySize.z,
                                              GL_RGBA32I, GL_RGBA, GL_INT,
                                              false,
                                              nullptr, true);
        gridData.fineOccupancyNeighbors1->createBindlessHandles();
        gridData.fineOccupancyNeighbors1->makeTextureHandleResident(true);
        gridData.fineOccupancyNeighbors1->makeImageHandleResident(true, GL_READ_WRITE);

        gridData.fineOccupancyNeighbors2 = std::make_unique<Texture3D>(fineOccupancySize.x, fineOccupancySize.y, fineOccupancySize.z,
                                                                       GL_RGBA32I, GL_RGBA, GL_INT,
                                                                       false,
                                                                       nullptr, true);
        gridData.fineOccupancyNeighbors2->createBindlessHandles();
        gridData.fineOccupancyNeighbors2->makeTextureHandleResident(true);
        gridData.fineOccupancyNeighbors2->makeImageHandleResident(true, GL_READ_WRITE);
    }

    const int numTiles = dims.x * dims.y * dims.z / 64;
    if(gridData.frustumTileVisibility.getSize() < numTiles){
        gridData.frustumTileVisibility.storeData(nullptr, divUp(numTiles, 32), GL_MAP_READ_BIT, true, true);
    }


    dataManager.prepareSceneUniforms();

    bool DynamicVoxelAllocation = false;
    differentialRendering.updateSparseGrid(true, DynamicVoxelAllocation);

    differentialRendering.convolve_grid(true);
    differentialRendering.prepareNormals();

}