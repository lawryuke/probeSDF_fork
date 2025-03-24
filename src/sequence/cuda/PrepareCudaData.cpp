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

#include "PrepareCudaData.h"

#include "../DataManager.h"

#include <cuda_runtime_api.h>
#include <cuda_gl_interop.h>
#include <vector_functions.h>
#include "helper_cuda.h"

#include "../../../resources/shaders/common/constants.h"

PrepareCudaData::PrepareCudaData(DataManager &dataManager) : dataManager(dataManager) {
    dummy.storeData(nullptr, sizeof(int), GL_MAP_READ_BIT, true);
}

PrepareCudaData::~PrepareCudaData() {

}

float4 toFloat4(glm::vec4 v){
    return make_float4(v.x, v.y, v.z, v.w);
}
float3 toFloat3(glm::vec3 v){
    return make_float3(v.x, v.y, v.z);
}
float2 toFloat2(glm::vec2 v){
    return make_float2(v.x, v.y);
}
int2 toInt2(glm::ivec2 v){
    return make_int2(v.x, v.y);
}
int4 toInt4(glm::ivec4 v){
    return make_int4(v.x, v.y, v.z, v.w);
}

void PrepareCudaData::prepareBatchData(const Hyperparameters& hyperparameters){
    auto& grid = dataManager.sparseGridData;

    auto& perBatchData = cudaUniforms.perBatchData = {};

    for(int i=0; i<3; i++){
        auto& src = *grid.blockDescriptorLevel[i];
        auto& dst = perBatchData.blockDescriptorLevel[i];

        dst.compressedOccupancy = (uint64_t*)src.compressedOccupancy.getCudaPtr();
        dst.inoutFlags = (uint64_t*)src.inoutFlags.getCudaPtr();
        dst.occupancy_surf = src.occupancy ? src.occupancy->getCudaSurfObj() : 0;
        dst.occupancy_tex = src.occupancy ? src.occupancy->getCudaTexObj() : 0;
        dst.blocks = (BlockDescriptorCuda*)src.blocks.getCudaPtr();
        dst.capacity = src.capacity;
        dst.compressedOccupancyTextureSide = src.compressedOccupancyTextureSide;
    }
    perBatchData.compressedOccupancyInterpolation = (uint64_t*)grid.compressedOccupancyInterpolation.getCudaPtr();
    perBatchData.visibilityCounters = (uint8_t*)grid.visibilityCounters.getCudaPtr();

    perBatchData.fineOccupancyNeighbors1 = grid.fineOccupancyNeighbors1->getCudaSurfObj();
    perBatchData.fineOccupancyNeighbors2 = grid.fineOccupancyNeighbors2->getCudaSurfObj();

    perBatchData.numBlockDescriptors = grid.getAllocatedVoxelBlocks();
    perBatchData.numCoarseBlockDescriptors = grid.getAllocatedOccupancyBlocks();

    perBatchData.MLP_SURFACE_FEATURE_BANDS = dataManager.getMLP_Surface_Feature_Bands();
    perBatchData.MLP_ANGULAR_FEATURE_BANDS = dataManager.getMLP_Angular_Feature_Bands();
    perBatchData.InvCamsInBatch = hyperparameters.InvCamsInBatch;
    perBatchData.MLPLearningRate = hyperparameters.MLPLearningRate;
    perBatchData.MLPbeta = toFloat2(hyperparameters.MLPbeta);
    perBatchData.MLPBiasCorrections = toFloat2(hyperparameters.MLPBiasCorrections);

    dataManager.prepare_gaussian_weights(perBatchData.gaussian_weights);

    perBatchData.minCorner.x = grid.minCorner.x;
    perBatchData.minCorner.y = grid.minCorner.y;
    perBatchData.minCorner.z = grid.minCorner.z;
    perBatchData.volumeExtents.x = grid.voxels_per_side.x * grid.voxel_size;
    perBatchData.volumeExtents.y = grid.voxels_per_side.y * grid.voxel_size;
    perBatchData.volumeExtents.z = grid.voxels_per_side.z * grid.voxel_size;

    perBatchData.min_transmittance = min_transmittance;
    perBatchData.voxel_size = grid.voxel_size;
    perBatchData.density = dataManager.getLerpedDensity();
    perBatchData.TSDFInverseSlope = dataManager.getTSDFInverseSlope();

    perBatchData.allocationThreshold = -logf(min_transmittance) / perBatchData.density *
            dataManager.getAllocationLimitMultiplier();
    perBatchData.allocationThreshold = clamp(perBatchData.allocationThreshold, 0.4f, 10.0f);

    perBatchData.voxels_per_side.x = grid.voxels_per_side.x;
    perBatchData.voxels_per_side.y = grid.voxels_per_side.y;
    perBatchData.voxels_per_side.z = grid.voxels_per_side.z;

    perBatchData.MAX_STEP_SIZE = dataManager.getMaxStepSize();
    perBatchData.MIN_STEP_SIZE = dataManager.getMinStepSize();
    perBatchData.TransmittanceStep = dataManager.getTransmittanceStep();

    // handles
    perBatchData.mlp = grid.mlp.mlp_buffer.getCudaPtr();
    perBatchData.tsdf = grid.tsdf->getCudaSurfObj();
    perBatchData.convolved_tsdf = grid.convolved_tsdf->getCudaSurfObj();

    for(int i=0; i<dataManager.getMLP_Surface_Feature_Bands(); i++){
        perBatchData.features16f[i] = grid.features->features16f[i].getCudaPtr();
        perBatchData.features_grads[i] = grid.features->features_grads[i].getCudaPtr();
    }

    perBatchData.angular_features_sh_order = dataManager.getAngularFeaturesSHOrder();
    perBatchData.angular_features_sh_coeffs = perBatchData.angular_features_sh_order * perBatchData.angular_features_sh_order;

    for(int i=0; i<dataManager.getMLP_Angular_Feature_Bands(); i++){
        perBatchData.angular_features16f[i] = grid.angular_features->features16f[i].getCudaPtr();
        perBatchData.angular_features_grads[i] = grid.angular_features->features_grads[i].getCudaPtr();
        perBatchData.packed_angular_features[i] = grid.angular_features->packed_features16f[i]->getCudaTexObj();
    }
    // Take the size computed from the number of blocks instead of the texture size.
    // The actual texture size may not match due to the volumetric renderer not reallocating a smaller texture
    const int K = (int)ceil(sqrt(grid.blockDescriptorLevel[1]->capacity));
    perBatchData.packed_angular_features_half_dims = toFloat3(vec3(K, K, perBatchData.angular_features_sh_coeffs));
//    ivec3 texSize = grid.angular_features->packed_features16f[0]->getDims();
//    perBatchData.packed_angular_features_half_dims = toFloat3(vec3(texSize/2));

    perBatchData.voxels_colors_surf = grid.voxels_colors->getCudaSurfObj();
    perBatchData.voxels_colors_tex = grid.voxels_colors->getCudaTexObj();
    perBatchData.convolved_voxels_colors = grid.convolved_voxels_colors ? grid.convolved_voxels_colors->getCudaSurfObj() : 0;
    perBatchData.voxels_colors_grads_linear = grid.voxels_colors_grads_linear.getCudaPtr();
    perBatchData.normals_surf = grid.normals ? grid.normals->getCudaSurfObj() : 0;
    perBatchData.normals_tex = grid.normals ? grid.normals->getCudaTexObj() : 0;
    perBatchData.normals_grads = grid.normals_grads ? grid.normals_grads->getCudaSurfObj() : 0;
    perBatchData.tsdf_grads = grid.tsdf_grads ? grid.tsdf_grads->getCudaSurfObj() : 0;

    perBatchData.MaskRegularization = hyperparameters.MaskRegularization;
    perBatchData.BinarizationReg2D = hyperparameters.BinarizationReg2D;
    perBatchData.ColorCorrectSmoothnessReg = hyperparameters.ColorCorrectSmoothnessReg;
    perBatchData.ColorSmoothingReg = hyperparameters.ColorSmoothingReg;
    perBatchData.OptimizeWithinLightSpots = dataManager.getOptimizeWithinLightSpots();

    perBatchData.MaskCarvingReg = hyperparameters.MaskCarvingReg;
    perBatchData.PhotometricLossWeight = hyperparameters.PhotometricLossWeight;
    perBatchData.PhotometricLossEpsilon = hyperparameters.PhotometricLossEpsilon;
    perBatchData.perChannelCorrection = dataManager.getOptimizePerChannelColorCorrection();
    perBatchData.perCameraLatentCode = dataManager.getOptimizePerCamLatentCode();
    perBatchData.OutsideMaskLossWeight = dataManager.getOutsideMaskLossWeight();

    perBatchData.iteration = hyperparameters.iteration;

    perBatchData.camera_metrics = (float4*)dataManager.camera_metrics.getCudaPtr();
    perBatchData.frustumTileVisibility = (uint32_t*)grid.frustumTileVisibility.getCudaPtr();

    perBatchData.colorCorrection = (ColorCorrectionData *)(dataManager.sparseGridData.mlp.color_correct_buffer.getCudaPtr());
    perBatchData.cameraLatentCodes = (CameraLatentCode*)(dataManager.sparseGridData.mlp.camera_latent_codes_buffer.getCudaPtr());
    perBatchData.spots = dataManager.SpotsBuffer ? (float4*)dataManager.SpotsBuffer->getCudaPtr() : nullptr;

    if(dataManager.useEnvmap() && dataManager.envmapData){

        auto& envmap = perBatchData.envmap;
        auto& envmapData = *dataManager.envmapData;
        for(int i=0; i<6; i++){
            envmap.coarse_occupancy[i] = (int*)envmapData.coarse_occupancy[i].getCudaPtr();
            envmap.coarse_occupancy_masks[i] = (uint64_t*)envmapData.coarse_occupancy_masks[i].getCudaPtr();
        }
        envmap.fine_occupancy = (int*)envmapData.fine_occupancy.getCudaPtr();
        envmap.fine_occupancy_neighbors = (int*)envmapData.fine_occupancy_neighbors.getCudaPtr();
        envmap.fine_occupancy_masks = (uint64_t*)envmapData.fine_occupancy_masks.getCudaPtr();

        envmap.tsdfs = (void*)envmapData.tsdfs.getCudaPtr();
        envmap.convolved_tsdfs = (void*)envmapData.convolved_tsdfs.getCudaPtr();
        envmap.tsdfs_adam_g1 = (void*)envmapData.tsdfs_adam_g1.getCudaPtr();
        envmap.tsdfs_adam_g2 = (void*)envmapData.tsdfs_adam_g2.getCudaPtr();
        envmap.tsdfs_grads = (void*)envmapData.tsdfs_grads.getCudaPtr();
        envmap.convolved_tsdfs_grads = (void*)envmapData.convolved_tsdfs_grads.getCudaPtr();

        envmap.features = (void*)envmapData.features.getCudaPtr();
        envmap.convolved_features = (void*)envmapData.convolved_features.getCudaPtr();
        envmap.features_adam_g1 = (void*)envmapData.features_adam_g1.getCudaPtr();
        envmap.features_adam_g2 = (void*)envmapData.features_adam_g2.getCudaPtr();
        envmap.features_grads = (void*)envmapData.features_grads.getCudaPtr();
        envmap.convolved_features_grads = (void*)envmapData.convolved_features_grads.getCudaPtr();

        envmap.angular_features = (void*)envmapData.angular_features.getCudaPtr();
        envmap.angular_features_adam_g1 = (void*)envmapData.angular_features_adam_g1.getCudaPtr();
        envmap.angular_features_adam_g2 = (void*)envmapData.angular_features_adam_g2.getCudaPtr();
        envmap.angular_features_grads = (void*)envmapData.angular_features_grads.getCudaPtr();
        envmap.angular_features_averaged_grads = (void*)envmapData.angular_features_averaged_grads.getCudaPtr();

        envmap.angular_features_tex = envmapData.angular_features_lerp->getCudaTexObj();
        envmap.angular_features_surf = envmapData.angular_features_lerp->getCudaSurfObj();
        envmap.packed_angular_features_half_dims = envmapData.packed_angular_features_half_dims;

        envmap.predictions = envmapData.predictions.getCudaPtr();
        envmap.predictions_grads = envmapData.predictions_grads.getCudaPtr();

        envmap.visibility = (int*)envmapData.visibility.getCudaPtr();

        envmap.occupancy_tiles = (EnvmapBlock*)envmapData.occupancy_tiles.getCudaPtr();
        envmap.voxel_tiles = (EnvmapBlock*)envmapData.voxel_tiles.getCudaPtr();
        envmap.voxel_masks = (uint64_t*)envmapData.voxel_masks.getCudaPtr();
        envmap.voxel_lerp_masks = (uint64_t*)envmapData.voxel_lerp_masks.getCudaPtr();

        envmap.free_occupancy_tiles = (int*)envmapData.free_occupancy_tiles.getCudaPtr();
        envmap.free_voxel_tiles = (int*)envmapData.free_voxel_tiles.getCudaPtr();

        envmap.free_tiles_count = (int2*)envmapData.free_tiles_count.getCudaPtr();

        envmap.allocate_or_delete_stack = (EnvmapAllocInfo*)envmapData.allocate_or_delete_stack.getCudaPtr();
        envmap.allocate_or_delete_current_stack_size = (int*)envmapData.allocate_or_delete_current_stack_size.getCudaPtr();
        envmap.allocate_or_delete_max_stack_size = envmapData.allocate_or_delete_max_stack_size;

        envmap.num_voxel_tiles = envmapData.num_voxel_tiles;
        envmap.num_occupancy_tiles = envmapData.num_occupancy_tiles;

        envmap.SH_Order = envmapData.SH_Order;
        envmap.center = toFloat3(envmapData.center);
        envmap.half_extents = toFloat3(envmapData.half_extents);
        envmap.far_planes = toFloat3(envmapData.far_planes);
        envmap.near_planes = toFloat3(envmapData.near_planes);

        for(int i=0; i<6; i++){
            envmap.frustum_proj[i] = toFloat4(envmapData.frustum_proj[i]);
            envmap.frustum_voxel_res[i] = toInt4(envmapData.frustum_voxel_res[i]);
            envmap.frustum_fine_res[i] = toInt4(envmapData.frustum_fine_res[i]);
            envmap.frustum_coarse_res[i] = toInt4(envmapData.frustum_coarse_res[i]);
            envmap.frustum_coarser_res[i] = toInt4(envmapData.frustum_coarser_res[i]);
        }

        envmap.mlp.coeffs = (float*)envmapData.mlp.coeffs.getCudaPtr();
        envmap.mlp.coeffs_16f = (short*)envmapData.mlp.coeffs_16f.getCudaPtr();
        envmap.mlp.coeffs_adam_g1 = (float*)envmapData.mlp.coeffs_adam_g1.getCudaPtr();
        envmap.mlp.coeffs_adam_g2 = (float*)envmapData.mlp.coeffs_adam_g2.getCudaPtr();
        envmap.mlp.coeffs_grads = (float*)envmapData.mlp.coeffs_grads.getCudaPtr();

        envmap.learningRate = hyperparameters.LearningRate;
        envmap.biasCorrections = toFloat2(hyperparameters.BiasCorrections);
        envmap.beta = toFloat2(hyperparameters.beta);

        envmap.EnvmapSmoothness = hyperparameters.EnvmapSmoothness;
        envmap.EnvmapEikonal = hyperparameters.EnvmapEikonal;

    }

}

void PrepareCudaData::prepareCamData(const CamBatch& batch, int batch_index, bool SparseMode){
    const int camIndex = batch.cameras[batch_index];

    const bool useEnvmap = dataManager.useEnvmap();
    auto& perCamData = cudaUniforms.perCamData = {};
    perCamData.SparseMode = SparseMode;
    perCamData.UseBackgrounds = dataManager.useBackgrounds();
    perCamData.use_envmap = useEnvmap;
    perCamData.camIndex = camIndex;
    perCamData.train_background_shadowmaps = perCamData.UseBackgrounds && dataManager.trainBackgroundShadowMaps();

    const auto& imgLod = dataManager.getCurrentImageLOD();
    const CameraInfo& camInfo = imgLod.cameras.at(camIndex);
    const auto& camData = dataManager.getSceneUniforms().cameraData[camIndex];

    perCamData.imageSizeAtLOD = make_int2(camInfo.width, camInfo.height);

    perCamData.half_prec = camInfo.texture ? camInfo.texture->getData().internalFormat == GL_RGBA16F : false;
    perCamData.surf_gtPixels = camInfo.texture ? camInfo.texture->getCudaSurfObj() : 0;
    if(perCamData.UseBackgrounds){
        perCamData.surf_bgPixels = camInfo.background->getCudaSurfObj();
    }

    if(SparseMode){
        perCamData.tiles_count = batch.tiles_counts[batch_index];
        perCamData.tile_descriptor_offset = batch.tile_descriptor_offsets[batch_index];
        perCamData.tile_buffer_offset = batch.tile_buffer_offsets[batch_index];
        perCamData.tileDescriptors2D = (void*)imgLod.tileDescriptors2D.getCudaPtr();
        perCamData.num_tiles_descriptors = (int)imgLod.tileDescriptors2D.getSize();
        perCamData.gtPixels = (void *)imgLod.tiles2D.getCudaPtr();
        perCamData.cinf_transmittance = (void*)imgLod.cinf_transmittance.getCudaPtr();
        perCamData.rendered_color_transmittance = imgLod.rendered_color_transmittance.getCudaPtr();
        perCamData.dLoss_dCinf_transmittance = (void*)imgLod.dLoss_dCinf_transmittance.getCudaPtr();
        perCamData.surf_occupancy = imgLod.cameras[camIndex].occupancy->getCudaSurfObj();
    }else{
        perCamData.tiles_count = ((perCamData.imageSizeAtLOD.x + 7) / 8) * ((perCamData.imageSizeAtLOD.y + 7) / 8);
        const auto& dense_cinf_transmittance = *imgLod.dense_cinf_transmittance[batch_index];
        perCamData.surfSizes = toInt2(dense_cinf_transmittance.getSize());
        perCamData.surf_Cinf_Tinf = dense_cinf_transmittance.getCudaSurfObj();
        perCamData.surf_dLoss_dCinf_Tinf = imgLod.dense_dLoss_dCinf_transmittance[batch_index]->getCudaSurfObj();
        perCamData.surf_Lo_Tinf = imgLod.dense_rendered_color_transmittance[batch_index]->getCudaSurfObj();
        if(useEnvmap) {
            perCamData.envmap_surf_Cinf_Tinf = imgLod.dense_envmap_cinf_transmittance[batch_index]->getCudaSurfObj();
            perCamData.envmap_surf_dLoss_dCinf_Tinf = imgLod.dense_envmap_dLoss_dCinf_transmittance[batch_index]->getCudaSurfObj();
        }
    }

    if(perCamData.train_background_shadowmaps){
        perCamData.background_shadowmap = imgLod.cameras[camIndex].background_shadowmap->getCudaSurfObj();
        perCamData.background_shadowmap_grad = (float*)imgLod.cameras[camIndex].background_shadowmap_grad.getCudaPtr();
        perCamData.background_shadowmap_adam = imgLod.cameras[camIndex].background_shadowmap_adam->getCudaSurfObj();
    }

    perCamData.RemoveDistortion = false;
    perCamData.ImageLOD = dataManager.getCurrentLOD();
    perCamData.K = toFloat4(camData.K);
    perCamData.distortion1 = toFloat4(camData.distortion1);
    perCamData.distortion2 = toFloat4(camData.distortion2);

    const mat3x4& M = camData.cameraTransform;
    perCamData.R0 = make_float3(M[0][0], M[1][0], M[2][0]);
    perCamData.R1 = make_float3(M[0][1], M[1][1], M[2][1]);
    perCamData.R2 = make_float3(M[0][2], M[1][2], M[2][2]);
    const vec3 T = vec3(M[0][3], M[1][3], M[2][3]);
    const vec3 camCenter = -mat3(M) * T;
    perCamData.camCenter = toFloat3(camCenter);

    perCamData.PROJECTION_MODEL = dataManager.encodingData.PROJECTION_MODEL;

    perCamData.mousePos = make_int2(-1, -1);
    perCamData.dda_data = nullptr;
    perCamData.envmap_dda_data = nullptr;
    perCamData.dda_max_iterations = 0;
    perCamData.otherRenderMode = 0;

    perCamData.firstSpot = camInfo.firstSpot;
    perCamData.numSpots = (int)camInfo.spots.size();

    perCamData.Visualization = false;
    perCamData.BackgroundColor = toFloat4(dataManager.getBaseBackgroundColor());
    perCamData.applyColorCorrection = dataManager.getOptimizeColorCorrection();

    perCamData.Visualization_SH_Order = dataManager.getAngularFeaturesSHOrder();

    perCamData.steps_counter = nullptr;
}

void PrepareCudaData::prepareCamDataForRender(
        int camIndex,
        int ImageLOD,
        int color_correct_camera,
        bool useBackground,
        vec4 BackgroundColor,
        bool applyColorCorrection,
        int renderMode, // Final Color (color correct + bg) / CINF / Tinf
        int otherRenderMode, // color / normal / ndotv
        int Visualization_SH_Order,
        TexturePtr& dst,
        TexturePtr& dst_envmap,
        bool RemoveDistortion,
        bool RemoveGround,
        float GroundHeight,
        ivec2 mousePos,
        BindlessBuffer<vec4>& dda_buffer,
        BindlessBuffer<ivec4>& volume_render_steps_counter_buffer)
{
    auto& perCamData = cudaUniforms.perCamData = {};

    const bool useEnvmap = dataManager.useEnvmap();
    perCamData.use_envmap = useEnvmap;
    perCamData.SparseMode = false;
    perCamData.UseBackgrounds = dataManager.useBackgrounds() && useBackground;
    perCamData.camIndex = color_correct_camera;

    if(dst){
        perCamData.imageSizeAtLOD = make_int2(dst->getWidth(), dst->getHeight());
    }else{
        perCamData.imageSizeAtLOD = make_int2(0,0);
    }
    perCamData.ImageLOD = ImageLOD;

    if(perCamData.UseBackgrounds){
        auto& bg = dataManager.imageLODs[ImageLOD].cameras.at(perCamData.camIndex).background;
        perCamData.surf_bgPixels = bg->getCudaSurfObj();
        perCamData.half_prec = bg->getData().internalFormat == GL_RGBA16F;
    }

    perCamData.tiles_count =
            ((perCamData.imageSizeAtLOD.x + 7) / 8) *
            ((perCamData.imageSizeAtLOD.y + 7) / 8);
    perCamData.surfSizes = perCamData.imageSizeAtLOD;
    perCamData.surf_Cinf_Tinf = dst ? dst->getCudaSurfObj() : 0ULL;
    perCamData.surf_Lo_Tinf = dst ? dst->getCudaSurfObj() : 0ULL;
    if(dst_envmap){
        perCamData.envmap_surf_Cinf_Tinf = dst_envmap->getCudaSurfObj();
    }

    const auto& camData = dataManager.getSceneUniforms().cameraData[camIndex];
    perCamData.RemoveDistortion = RemoveDistortion;
    perCamData.K = toFloat4(camData.K);
    perCamData.distortion1 = toFloat4(camData.distortion1);
    perCamData.distortion2 = toFloat4(camData.distortion2);

    const mat3x4& M = camData.cameraTransform;
    perCamData.R0 = make_float3(M[0][0], M[1][0], M[2][0]);
    perCamData.R1 = make_float3(M[0][1], M[1][1], M[2][1]);
    perCamData.R2 = make_float3(M[0][2], M[1][2], M[2][2]);
    const vec3 T = vec3(M[0][3], M[1][3], M[2][3]);
    const vec3 camCenter = -mat3(M) * T;
    perCamData.camCenter = toFloat3(camCenter);


    perCamData.PROJECTION_MODEL = dataManager.encodingData.PROJECTION_MODEL;

    perCamData.mousePos = toInt2(mousePos);
    perCamData.dda_data = (float4*)dda_buffer.getCudaPtr();
    perCamData.dda_max_iterations = dda_buffer.getSize() / 3;
    if(dataManager.useEnvmap() && dataManager.envmapData){
        perCamData.envmap_dda_data = (float4*)dataManager.envmapData->envmap_dda_data.getCudaPtr();
    }
    perCamData.otherRenderMode = otherRenderMode;

    perCamData.firstSpot = 0;
    perCamData.numSpots = 0;

    perCamData.Visualization = true;
    perCamData.BackgroundColor = toFloat4(BackgroundColor);
    perCamData.renderMode = renderMode;
    perCamData.applyColorCorrection = applyColorCorrection;
    perCamData.RemoveGround = RemoveGround;
    perCamData.GroundHeight = GroundHeight;

    perCamData.Visualization_SH_Order = clamp(Visualization_SH_Order, 0, dataManager.getAngularFeaturesSHOrder());
    perCamData.steps_counter = (int4*)volume_render_steps_counter_buffer.getCudaPtr();

}

void PrepareCudaData::mapResources(){
    checkCudaErrors(cudaGraphicsMapResources(1, &dummy.getCudaResource()));
}

void PrepareCudaData::unmapResources() {
    checkCudaErrors(cudaGraphicsUnmapResources(1, &dummy.getCudaResource()));
}
