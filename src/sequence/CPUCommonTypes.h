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

#ifndef SEQUENCE_CPUCOMMONTYPES_H_
#define SEQUENCE_CPUCOMMONTYPES_H_

#include <string>
#include <vector>
#include <memory>
#include <assert.h>
#include <numbers>
#include <mutex>
#include <filesystem>

#include "../glm/vec3.hpp"
#include "../glm/vec4.hpp"
#include "../glm/mat3x3.hpp"
#include "../glm/gtc/matrix_transform.hpp"
#include "../glm/gtc/type_precision.hpp"
#include "../glm/detail/type_half.hpp"
#include "../glm/gtc/packing.hpp"

#include "../rendering_base/openglObjects.h"
#include "../rendering_base/Texture2D.h"
#include "../rendering_base/Texture2DArray.h"
#include "../rendering_base/Texture1D.h"
#include "../rendering_base/BindlessBuffer.h"
#include "../rendering_base/Texture3D.h"
#include "../rendering_base/BindlessTexture3DArray.h"

#include "../imgui/imgui.h"

#include "../../resources/shaders/common/GPUCommonTypes.h"
#include "HyperParameterScheduling.h"

inline void HelpMarker(const char *desc, bool sameLine=true) {
	if(sameLine)ImGui::SameLine();
	ImGui::TextDisabled("(?)");
	if (ImGui::IsItemHovered()) {
		ImGui::BeginTooltip();
		ImGui::PushTextWrapPos(ImGui::GetFontSize() * 35.0f);
		ImGui::TextUnformatted(desc);
		ImGui::PopTextWrapPos();
		ImGui::EndTooltip();
	}
}

inline void HelpMarkerLeft(const char *desc) {
	ImGui::TextDisabled("(?)");
	if (ImGui::IsItemHovered()) {
		ImGui::BeginTooltip();
		ImGui::PushTextWrapPos(ImGui::GetFontSize() * 35.0f);
		ImGui::TextUnformatted(desc);
		ImGui::PopTextWrapPos();
		ImGui::EndTooltip();
	}
	ImGui::SameLine();
}

std::string prettyPrintQuantity(size_t count);
std::string prettyPrintTime(double ms);

typedef std::unique_ptr<RenderingBase::Texture2D> TexturePtr;
typedef std::vector<TexturePtr> TextureVector;

//https://stackoverflow.com/questions/2342162/stdstring-formatting-like-sprintf
template<typename ... Args>
static inline std::string string_format( const std::string& format, Args ... args )
{
    int size_s = std::snprintf( nullptr, 0, format.c_str(), args ... ) + 1; // Extra space for '\0'
    if( size_s <= 0 ){
    	throw std::string( "Error during formatting." );
    }
    auto size = static_cast<size_t>( size_s );
    std::unique_ptr<char[]> buf = std::make_unique<char[]>( size );
    std::snprintf( buf.get(), size, format.c_str(), args ... );

    return std::string(buf.get());
}

enum PROJECTION_TYPE{
	UNKNOWN = 0,
	PROJECTION_OPENCV = 1,
	PROJECTION_FOURDVIEW = 2
};


struct CameraInfo{
	int ID = 0;
	std::string path;
	std::string fileformat;
    std::string silhouettePath;
    std::string maskPath;
    std::string maskFormat;
	int beginId = 0;
	int endId = 0;
	int width = 0;
	int height = 0;
	glm::mat3 K;
	glm::mat3 R;
	glm::vec3 T;
	std::vector<float> distortion;
    int firstSpot=0;
    std::vector<vec4> spots; // (x, y, r, 0)

	glm::mat3 K_backup;
	glm::mat3 R_backup;
	glm::vec3 T_backup;
	std::vector<float> distortion_backup;
	PROJECTION_TYPE projection_model = UNKNOWN;

	TexturePtr texture;
	TexturePtr occupancy;
	RenderingBase::Texture2D* background = nullptr;

    TexturePtr background_shadowmap;
    BindlessBuffer<float> background_shadowmap_grad;
    TexturePtr background_shadowmap_adam;

	CameraInfo() = default;
	~CameraInfo() = default;

	CameraInfo(int id, std::string path,
               std::string fileNameFormat,
               std::string silhouettePath,
               std::string maskPath,
               std::string maskFormat,
               int beginId, int endId);

	CameraInfo(const CameraInfo&);
	CameraInfo& operator=(const CameraInfo&);

	CameraData toCameraData() const;
	ImageData toImageData() const;

	std::string pathOfNthImage(const std::string &sequenceDir, int t,
			bool silhouette, bool mask) const;
	void applyTransform(glm::mat3 rotation, glm::vec3 translation, float scale, int LOD);
	glm::vec3 center() const;
	glm::ivec2 size() const;
	glm::vec3 dir() const;

	/**
	 * coords in [0, image_size] returns in [-1, 1]
	 */
	glm::vec2 toNDC(glm::vec2 Pixel, bool undistort = true) const;
	glm::vec2 toPixels(glm::vec2 NDCPixel, bool distort = true) const;


	glm::vec3 project(glm::vec3 position) const;
	glm::vec3 unproject(glm::vec2 coords, float depth) const;
	glm::vec3 unproject(glm::vec2 coords) const;

    glm::vec3 getCamCenter() const;
    glm::vec3 getCamRay() const;
	glm::vec2 getImageSize() const;

	bool isInsideImageRange(glm::vec2 pixelUV, glm::vec2 image_size);
	bool isInsideImageRange(glm::vec2 pixelUV, glm::vec2 image_size,
			float margin);

	glm::mat3 projectJacobian(glm::vec3 X) const;
	glm::mat3 unprojectJacobian(glm::vec2 ndc, float depth) const;
};

struct SequenceInfo{
	std::vector<CameraInfo> cameras;
	int nbCameras;
	float record_fps;
	int beginId;
	int endId;
	std::string sequenceDir;
	std::string silhouettesDir;
	bool hasSilhouettes;
    bool hasMasks;
	PROJECTION_TYPE projection_model;
    int numSpots;
    std::string schedule_file;
};


struct ImageLOD{
	std::vector<CameraInfo> cameras = {};

	int TotalDepthTiles=0;
	std::vector<int> depthTilesPerCameras = {};
	std::vector<int> cumulatedDepthTilesPerCameras = {};

	BindlessBuffer<TileDescriptor2D> tileDescriptors2D; 	// buffer descriptor for the 2d tiles
	BindlessBuffer<f16vec4> tiles2D; 					  	// ground truth color
	BindlessBuffer<f16vec4> rendered_color_transmittance;	// final color (after exposure correction) to be compared with the ground truth
    BindlessBuffer<f16vec4> cinf_transmittance;             // integrated color (before exposure correction)
    BindlessBuffer<f16vec4> dLoss_dCinf_transmittance;      // derivative of the loss with respect to the integrated color and transmittance

    // Same as above but for dense images instead of sparse images (when skipping the visual hull)
    std::vector<TexturePtr> dense_rendered_color_transmittance;
    std::vector<TexturePtr> dense_cinf_transmittance;
    std::vector<TexturePtr> dense_dLoss_dCinf_transmittance;
    std::vector<TexturePtr> dense_envmap_cinf_transmittance;
    std::vector<TexturePtr> dense_envmap_dLoss_dCinf_transmittance;

    int getNBCameras() const{
		return (int)cameras.size();
	}

};

struct ImageLoadingTask{
	int camIndex;
	int timestamp;
	RenderingBase::Texture2D::TextureData result;
};

bool AABB_contains(const AABB &first, const AABB &other);
bool AABB_intersects(const AABB &first, const AABB &other);
float AABB_surfaceArea(const AABB &first);
AABB AABB_unionAABB(AABB &box1, AABB &box2);

enum RENDER_PROJECTION_TYPE{
	PROJECT_ON_2D_CANVAS = 0,
	PROJECT_ON_3D_CANVAS = 1
};


const int dda_buffer_max_samples = 400;
const std::string exportFileFormat = "plyb";

const bool SortDepthTilesByMortonOrder = false;

struct Stats{
	int iterations;
	double elapsedTime;
	double vramUsage;
};

class CPUCommonTypes {
public:
	CPUCommonTypes();
	virtual ~CPUCommonTypes();
};

struct MLPCPU{
	BindlessBuffer<char> mlp_buffer;
    BindlessBuffer<char> color_correct_buffer;
    BindlessBuffer<char> camera_latent_codes_buffer;

	void init(int nbCams, int MLP_SURFACE_FEATURES, int MLP_ANGULAR_FEATURES, bool perCamLatentCode, bool disable_fresnel_term);
    void saveToDisk(std::basic_ostream<char>& f);
    void loadFromDisk(std::basic_istream<char>& f, bool makeResident, GLuint gpuBuffID);
};

struct UpscaleEnvmapCPU{
    BindlessBuffer<float16_t> convolved_tsdfs;
    BindlessBuffer<f16vec4> convolved_features;

    std::unique_ptr<Texture3D> angular_features_lerp;
    int packed_angular_features_half_dims;

    // 6 3D Arrays for the 6 frustums, arranged in 4x4x4 blocks
    BindlessBuffer<int> coarse_occupancy[6];
    BindlessBuffer<uint64_t> coarse_occupancy_masks[6];

    // list of 4x4x4 occupancy tiles
    BindlessBuffer<int> fine_occupancy;
    BindlessBuffer<uint64_t> fine_occupancy_masks;
    BindlessBuffer<uint64_t> voxel_masks;

    int num_voxel_tiles;      // Number of allocated voxel tiles
    int num_occupancy_tiles;  // Number of allocated occupancy tiles

    ivec4 frustum_voxel_res[6];   // size of each frustum in voxels (x, y, depth)
    ivec4 frustum_fine_res[6];    // size of each frustum in voxels (x, y, depth)
    ivec4 frustum_coarse_res[6];  // size of each frustum in voxels (x, y, depth)
    ivec4 frustum_coarser_res[6]; // size of each frustum in voxels (x, y, depth)

};

struct EnvmapCPU{

    // 6 3D Arrays for the 6 frustums, arranged in 4x4x4 blocks
    BindlessBuffer<int> coarse_occupancy[6];
    BindlessBuffer<uint64_t> coarse_occupancy_masks[6];

    // list of 4x4x4 occupancy tiles
    BindlessBuffer<int> fine_occupancy;
    BindlessBuffer<int> fine_occupancy_neighbors;
    BindlessBuffer<uint64_t> fine_occupancy_masks;

    // 1 opacity value per voxel
    BindlessBuffer<float16_t> tsdfs;
    BindlessBuffer<float16_t> convolved_tsdfs;
    BindlessBuffer<float16_t> tsdfs_adam_g1;
    BindlessBuffer<float16_t> tsdfs_adam_g2;
    BindlessBuffer<float16_t> tsdfs_grads;
    BindlessBuffer<float16_t> convolved_tsdfs_grads;

    // 4 features per voxel
    BindlessBuffer<f16vec4> features;
    BindlessBuffer<f16vec4> convolved_features;
    BindlessBuffer<f16vec4> features_adam_g1;
    BindlessBuffer<f16vec4> features_adam_g2;
    BindlessBuffer<f16vec4> features_grads;
    BindlessBuffer<f16vec4> convolved_features_grads;

    // SH basis on the 8 corners of each occupancy tile
    BindlessBuffer<f16vec4> angular_features;
    BindlessBuffer<f16vec4> angular_features_adam_g1;
    BindlessBuffer<f16vec4> angular_features_adam_g2;
    BindlessBuffer<f16vec4> angular_features_grads;
    BindlessBuffer<f16vec4> angular_features_averaged_grads;

    // Hardware accelerated trilinear interpolation
    std::unique_ptr<Texture3D> angular_features_lerp;
    int packed_angular_features_half_dims;

    // (opacity, rgb) tuple
    BindlessBuffer<f16vec4> predictions;
    BindlessBuffer<f16vec4> predictions_grads;

    // 1 bit per voxel tile for visibility culling
    BindlessBuffer<int> visibility;

    BindlessBuffer<i16vec4> occupancy_tiles;      // (x, y, z, face) for each occupancy tile
    BindlessBuffer<i16vec4> voxel_tiles;          // (x, y, z, face) for each voxel tile
    BindlessBuffer<uint64_t> voxel_masks;         // 1 bit per voxel
    BindlessBuffer<uint64_t> voxel_lerp_masks;    // 1 bit per voxel

    BindlessBuffer<int> free_occupancy_tiles;     // stack of indices
    BindlessBuffer<int> free_voxel_tiles;         // stack of indices

    ivec2 free_tiles_count_cpu;
    BindlessBuffer<int> free_tiles_count;         // 2 ints, stack sizes for free occupancy and voxel tiles

    BindlessBuffer<int> allocate_or_delete_stack;  // structs of 8 ints
    BindlessBuffer<int> allocate_or_delete_current_stack_size; // single int
    int allocate_or_delete_max_stack_size;

    int num_voxel_tiles;      // Number of allocated voxel tiles
    int num_occupancy_tiles;  // Number of allocated occupancy tiles

    int SH_Order;             // The number of sh coeffs per sh basis is the square of this value
    vec3 center;              // position of the center of the volume
    vec3 half_extents;        // half size of the volume
    vec3 far_planes;
    vec3 near_planes;

    vec4 frustum_proj[6];         // OpenGL proj mat of each frustum (fx, fy, k1, k2)
    ivec4 frustum_voxel_res[6];   // size of each frustum in voxels (x, y, depth)
    ivec4 frustum_fine_res[6];    // size of each frustum in voxels (x, y, depth)
    ivec4 frustum_coarse_res[6];  // size of each frustum in voxels (x, y, depth)
    ivec4 frustum_coarser_res[6]; // size of each frustum in voxels (x, y, depth)

    BindlessBuffer<vec4> envmap_dda_data;

    struct EnvmapMLP{
        // 16 by 16 MLP, two layers
        // num coeffs = 16*16 + 16*16 + 16*3
        BindlessBuffer<float> coeffs;
        BindlessBuffer<float16_t> coeffs_16f;
        BindlessBuffer<float> coeffs_adam_g1;
        BindlessBuffer<float> coeffs_adam_g2;
        BindlessBuffer<float> coeffs_grads;
    };

    EnvmapMLP mlp;

    void init(vec3 center, vec3 half_extents,
            ivec3 resolution,
            int depth_voxels,
            float far_plane, int SH_Order);
    UpscaleEnvmapCPU prepareUpscaleData();
    void allocateUpscaledGrid(int num_occupancy_tiles, int num_voxel_tiles);

    void readSparseGridInfo();

    EnvmapGPU toGL();
};

#endif /* SEQUENCE_CPUCOMMONTYPES_H_ */
