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

/*
 * CommonUniforms.h
 *
 *	This file contains all the definitions of all the structs used in the program on the GPU side.
 *
 *  Created on: 23 sept. 2022
 *      Author: Briac
 */

#ifndef GPUCOMMONTYPES_H_
#define GPUCOMMONTYPES_H_

#include "./GLSLDefines.h"
#include "HandleTypes.h"
#include "MLP_Defines.h"

//////////////////////////// Constants

const int DEPTHMAP_TILE_WIDTH = 8;  // don't change this
const int DEPTHMAP_TILE_SIZE = DEPTHMAP_TILE_WIDTH * DEPTHMAP_TILE_WIDTH;  // don't change this

const int MAX_CAMERAS = 512; // up to 512
const int MAX_LODS = 8; 	 // don't change this
const int MAX_SURFACE_FEATURE_BANDS = 3; // don't change this
const int MAX_ANGULAR_FEATURE_BANDS = 3; // don't change this
const int ALLOCATED = 1;       // don't change this
const int NOT_ALLOCATED = -1;  // don't change this

////////////////////////////// Structs

/**
 *  Each image is cut in 2D tiles.
 *	Describes the contents of a tile
 */
struct TileDescriptor2D{
	i16vec2 tileCoords;//coordinates of the tile in the image
	int16_t foregroundPixelCount;//number of actual foreground pixels in the tile
	int16_t camIndex;//index of the camera
};

static inline TileDescriptor2D default_TileDescriptor2D(){
	TileDescriptor2D d;
	d.tileCoords = i16vec2(0);
	d.foregroundPixelCount = int16_t(0);
	d.camIndex = int16_t(0);
	return d;
}

/**
 * Each foreground point having at least one background neighbor is a BorderPoint
 */
struct BorderPoint{
	vec4 uv_viewpoint_type;
};

struct TileDescriptor3D{
	ivec4 activeCameras;
};

static inline TileDescriptor3D default_TileDescriptor3D(){
	TileDescriptor3D d;
	d.activeCameras = ivec4(0);
	return d;
}

struct Vertex{
	vec4 p;
	vec4 n;
};

struct segment {
	vec2 a, b;
};

static inline segment default_segment(){
	segment s;
	s.a = s.b = vec2(0.0f);
	return s;
}

struct AABB{
	vec2 minCorner;
	vec2 maxCorner;
};

struct BVHNode{
	AABB bounds;
	int childL;
	int childR;
	int parent;
	int handle;
};

static inline BVHNode default_BVHNode(){
	BVHNode n;
	n.bounds.minCorner = n.bounds.maxCorner = vec2(0.0f);
	n.childL = n.childR = n.parent = n.handle = -1;
	return n;
}

struct CameraData{
	vec4 K;			    // vec4(cx, cy, fx, fy)
	vec4 distortion1;   // vec4(k1, k2, 0, 0)
	ivec4 distortion2;   // vec4(numSpots, firstSpot, w, h)
	mat3x4 cameraTransform; //transposed
};

struct ImageData{
	texture_handle texture;
	texture_handle occupancy;
	texture_handle background;
};

struct BlockDescriptor{
	ivec3 globalCoords; // coordinates of the block in the global grid
	int allocated;      // 1 if allocated else -1
};

struct BlockDescriptorLevel{
	buffer_handle compressedOccupancy;  // 1 bit per texel of the occupancy texture
    buffer_handle inoutFlags;           // 1 if outside, 0 else
	texture_handle occupancy;			// invalid for the last one
	buffer_handle blocks;               // invalid for the first one
	buffer_handle free_blocks_array;	// invalid for the first one
	int* free_blocks_count;             // invalid for the first one
	int capacity;                       // number of block descriptors
	int compressedOccupancyTextureSide; // side length of the compressed occupancy texture
};

struct FeaturesGPU{
    buffer_handle features[MAX_SURFACE_FEATURE_BANDS];
    buffer_handle features16f[MAX_SURFACE_FEATURE_BANDS];
    buffer_handle features_adam_g1[MAX_SURFACE_FEATURE_BANDS];
    buffer_handle features_adam_g2[MAX_SURFACE_FEATURE_BANDS];
    buffer_handle features_grads[MAX_SURFACE_FEATURE_BANDS];
};

struct AngularFeaturesGPU{
    buffer_handle features[MAX_ANGULAR_FEATURE_BANDS];
    buffer_handle features16f[MAX_ANGULAR_FEATURE_BANDS];
    texture_handle packed_features16f[MAX_ANGULAR_FEATURE_BANDS];
    buffer_handle features_adam_g1[MAX_ANGULAR_FEATURE_BANDS];
    buffer_handle features_adam_g2[MAX_ANGULAR_FEATURE_BANDS];
    buffer_handle features_grads[MAX_ANGULAR_FEATURE_BANDS];
};

struct PreviousLODGPU{
    BlockDescriptorLevel blockDescriptorLevel[3];
    buffer_handle compressedOccupancyInterpolation; // compressed occupancy for interpolation, 1 bit / voxel
    texture_handle tsdf;                            // Truncated signed-distance function
    texture_handle convolved_tsdf;                  // Smoothed tsdf used for marching cubes and regularizations
    FeaturesGPU features;
    AngularFeaturesGPU angular_features;

    ivec3 voxels_per_side;
    float voxel_size;
    vec3 minCorner;
    int padding;
};

struct SparseGridGPU{
    BlockDescriptorLevel blockDescriptorLevel[3];   // The sparse grid uses 3 levels of indirection
    buffer_handle compressedOccupancyInterpolation; // compressed occupancy for interpolation, 1 bit / voxel
    buffer_handle visibilityCounters;               // counts the number of cameras seeing the voxel in the current batch

    texture_handle fineOccupancyNeighbors1;         // direct neighbors of a voxel tile
    texture_handle fineOccupancyNeighbors2;

    texture_handle tsdf;                            // Truncated signed-distance function
    texture_handle convolved_tsdf;                  // Smoothed tsdf used for marching cubes and regularizations
    texture_handle convolved_tsdf2;                 // tsdf convolved twice

    ivec3 voxels_per_side;                          // Number of voxels along each axis
    float voxel_size;                               // Side length of a voxel

    texture_handle adam_g1;                         // ADAM first moment
    texture_handle adam_g2;                         // ADAM second moment

    texture_handle tsdf_grads;                      // Gradients with respect to convolved_tsdf
    texture_handle convolved_tsdf_grads;            // Convolution of tsdf_grads

    texture_handle voxels_colors;                   // Tuple (tsdf, predicted_colors)
    texture_handle convolved_voxels_colors;         // Convolution of voxels_colors
    buffer_handle voxels_colors_grads_linear;       // Gradients with respect to voxels_colors

    texture_handle normals;                         // Normals of the convolved tsdf obtained with finite differences
    texture_handle normals_grads;                   // Gradients with respect to the normal

    buffer_handle vertices;                  		// Marching cubes output

    FeaturesGPU features;                           // Tensor factorization of the volume
    AngularFeaturesGPU angular_features;            // Tensor factorization of a neural reflection probe

	buffer_handle mlp;
    buffer_handle perCamLatentCode;
    buffer_handle frustumTileVisibility;            // 1 bit / tile to encode visibility by view frustum

	// min corner of the grid, in the scene reference frame
	vec3 minCorner;
    int AngularFeaturesSHCoeffs;                    // Number of SH coeffs for the angular features, the square of the SH order

    // Size of the volume. Not all dimensions have to be equal.
	vec3 volumeExtents;
    int packedAngularFeaturesTexHalfWidth;

};

struct LevelOfDetail{
	ImageData* imageData; // array of size MAX_CAMERAS
    uint64_t padding;

	buffer_handle tileDescriptors2D;
	buffer_handle tiles2D; // ground truth

	int NumTiles2D;
	int Padd1;
	int Padd2;
	int Padd3;

	buffer_handle rendered_color_transmittance;   // outgoing radiance to be compared with the ground truth
	buffer_handle cinf_transmittance;
	buffer_handle dLoss_dCinf_transmittance;      // derivatives of the photometric loss with respect to the rendered color of each ray, as well as the transmittance
    buffer_handle envmap_cinf_transmittance;
    buffer_handle envmap_dLoss_dCinf_transmittance;
};

struct VisualHullDataHandles{
	texture_handle occupancy;//Each texel is a pointer to the depth tile
	texture_handle compressed_occupancy;
};

struct VisualHullData{
	buffer_handle tileDescriptors2D;    // array of TileDescriptor2D
	buffer_handle tiles_depth2D;        // depthmaps of the visual hull
	buffer_handle borderPixels;

	buffer_handle bvhNodes;
	buffer_handle segments;

    VisualHullDataHandles* handles;    // array of size MAX_CAMERAS
    uint64_t padding;
};

struct EnvmapGPU{

    buffer_handle coarse_occupancy[6];
    buffer_handle coarse_occupancy_masks[6];

    buffer_handle fine_occupancy;
    buffer_handle fine_occupancy_neighbors;
    buffer_handle fine_occupancy_masks;

    buffer_handle tsdfs;
    buffer_handle convolved_tsdfs;
    buffer_handle tsdfs_adam_g1;
    buffer_handle tsdfs_adam_g2;
    buffer_handle tsdfs_grads;
    buffer_handle convolved_tsdfs_grads;

    buffer_handle features;
    buffer_handle convolved_features;
    buffer_handle features_adam_g1;
    buffer_handle features_adam_g2;
    buffer_handle features_grads;
    buffer_handle convolved_features_grads;

    buffer_handle angular_features;
    buffer_handle angular_features_adam_g1;
    buffer_handle angular_features_adam_g2;
    buffer_handle angular_features_grads;
    buffer_handle angular_features_averaged_grads;

    texture_handle angular_features_tex;

    buffer_handle predictions;
    buffer_handle predictions_grads;

    buffer_handle visibility;

    buffer_handle occupancy_tiles;
    buffer_handle voxel_tiles;
    buffer_handle voxel_masks;
    buffer_handle voxel_lerp_masks;

    buffer_handle free_occupancy_tiles;
    buffer_handle free_voxel_tiles;

    buffer_handle free_tiles_count;

    buffer_handle allocate_or_delete_stack;
    buffer_handle allocate_or_delete_current_stack_size;

    int num_voxel_tiles;
    int num_occupancy_tiles;
    int packed_angular_features_half_dims;
    int padd0;

    vec3 center;
    int SH_Order;
    vec3 half_extents;
    int allocate_or_delete_max_stack_size;

    vec4 frustum_proj[6];
    ivec4 frustum_voxel_res[6];
    ivec4 frustum_fine_res[6];
    ivec4 frustum_coarse_res[6];
    ivec4 frustum_coarser_res[6];

    buffer_handle mlp_coeffs;
    buffer_handle mlp_coeffs_16f;
    buffer_handle mlp_coeffs_adam_g1;
    buffer_handle mlp_coeffs_adam_g2;
    buffer_handle mlp_coeffs_grads;

};


struct Hyperparameters{
    int iteration; // iteration within lod
    float LearningRate;
    float MLPLearningRate;
    float PhotometricLossWeight;

    vec2 beta;
    vec2 MLPbeta;

    vec2 BiasCorrections;
    vec2 MLPBiasCorrections;

    float PhotometricLossEpsilon;
    float EikonalReg;
    float SmoothNormalReg;
    float MaskRegularization;

    float BinarizationReg2D;
    float BinarizationReg3D;
    float NonStickRegularization;
    float GaussianKernelSigma;

    float InvCamsInBatch;
    float TSDFSmoothingReg;
    float ColorSmoothingReg;
    float OutsideMaskLossWeight;

    float FeaturesLaplacianReg;
    int MLP_SURFACE_FEATURES;
    int MLP_ANGULAR_FEATURES;
    int overall_iteration;

    float ColorCorrectSmoothnessReg;
    float MaskCarvingReg;
    float Density;
    float TSDFInverseSlope;

    float MinStepSize;
    float MaxStepSize;
    float TransmittanceStep;
    float AngularFeaturesSpatialSmoothness;

    float AngularFeaturesAngularSmoothness;
    float EnvmapSmoothness;
    float EnvmapEikonal;
    float padd0;

    vec4 gaussian_weights;

    // Cameras active in the current batch
    ivec4 activeCameras[4];
};


struct SceneUniforms{
	CameraData cameraData[MAX_CAMERAS]; // array of size MAX_CAMERAS
//    uint64_t padding;

	LevelOfDetail lods[MAX_LODS];

	VisualHullData visualHullData;

    buffer_handle spotsBuffer;

	int NumCameras;
	int CURRENT_LOD;   // image level of detail, in [0, MAX_LODs-1]
	int SELECTED_LOD;  // image level of detail, in [0, MAX_LODs-1]
	int CURRENT_MAX_LODs; // total image levels of detail

	int PROJECTION_MODEL;
    int UsePerCamLatentCode;
    int padd0;
    int padd1;

    Hyperparameters hyperparameters;

};

////////////////////////  Functions

static inline int divUp(int n, int m){
	return (n + m - 1) / m;
}

static inline int roundUp(int n, int m){
	return divUp(n, m) * m;
}

static inline ivec2 divUp(ivec2 n, int m){
	return (n + m - 1) / m;
}

static inline ivec2 roundUp(ivec2 n, int m){
	return divUp(n, m) * m;
}

static inline ivec3 divUp(ivec3 n, int m){
	return (n + m - 1) / m;
}

static inline ivec3 roundUp(ivec3 n, int m){
	return divUp(n, m) * m;
}

static inline vec3 rgb2hsv(vec3 c)
{
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.z, c.y, K.w, K.z), vec4(c.y, c.z, K.x, K.y), step(c.z, c.y));
    vec4 q = mix(vec4(p.x, p.y, p.w, c.x), vec4(c.x, p.y, p.z, p.x), step(p.x, c.x));

    float d = q.x - min(q.w, q.y);
    float e = 1.0e-10f;
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

static inline bool isCameraActive(ivec4 activeCameras, int camIndex){
	return (activeCameras[camIndex/32] & (1<<(camIndex%32))) != 0;
}

#ifdef CPP
static inline void setCameraActive(ivec4& activeCameras, int camIndex, bool b){
	activeCameras[camIndex/32] ^= (-int(b) ^ activeCameras[camIndex/32]) & (1 << (camIndex % 32));
}
#else
void setCameraActive(___inout ivec4 activeCameras, int camIndex, bool b){
	activeCameras[camIndex/32] ^= (-int(b) ^ activeCameras[camIndex/32]) & (1 << (camIndex % 32));
}
#endif

static inline vec3 hsv2rgb(vec3 c)
{
    vec4 K = vec4(1.0f, 2.0f / 3.0f, 1.0f / 3.0f, 3.0f);
    vec3 p = abs(fract(vec3(c.x) + vec3(K)) * 6.0f - vec3(K.w));
    return c.z * mix(vec3(K.x), clamp(p - vec3(K.x), vec3(0.0f), vec3(1.0f)), c.y);
}


static inline uint16_t float16BitsToUint16(float16_t v) {
  return uint16_t(packFloat2x16(f16vec2(v, float16_t(0.0f))));
}

static inline float16_t uint16BitsToFloat16(uint16_t v) {
  return unpackFloat2x16(uint(v)).x;
}

const float encodeScaling = 1<<14;
static inline uint32_t encodeSignedFloat8(vec4 v){
	v *= encodeScaling;
	f16vec4 v2 = f16vec4(v);
	uvec4 r = uvec4(
			uint(float16BitsToUint16(v2.x)) >> 8u,
			uint(float16BitsToUint16(v2.y)) >> 8u,
			uint(float16BitsToUint16(v2.z)) >> 8u,
			uint(float16BitsToUint16(v2.w)) >> 8u
		);

	return r.x | (r.y << 8) | (r.z << 16) | (r.w << 24);
}

static inline vec4 decodeSignedFloat8(uint32_t r0){
	u16vec4 r = u16vec4(r0 & 0xFF, (r0 >> 8) & 0xFF, (r0 >> 16) & 0xFF, (r0 >> 24) & 0xFF);
	r = u16vec4(r.x << 8, r.y << 8, r.z << 8, r.w << 8);
	f16vec4 v2 = f16vec4(
			uint16BitsToFloat16(r.x),
			uint16BitsToFloat16(r.y),
			uint16BitsToFloat16(r.z),
			uint16BitsToFloat16(r.w)
		);
	return vec4(v2) / encodeScaling;
}

/**
 * Packs an ivec3 into a 32 bit integer
 */
static inline int packivec3(ivec3 c){
	int k = 0;
	k = bitfieldInsert(k, c.x, 0, 10);
	k = bitfieldInsert(k, c.y, 10, 10);
	k = bitfieldInsert(k, c.z, 20, 10);
	return k;
}
/**
 * Unpacks a 32 bit integer into an ivec3
 */
static inline ivec3 unpackivec3(int k){
	uvec3 c;
	c.x = bitfieldExtract(uint(k), 0, 10);
	c.y = bitfieldExtract(uint(k), 10, 10);
	c.z = bitfieldExtract(uint(k), 20, 10);
	return ivec3(c);
}

static inline ivec3 unwind3D(int k, int S){
	// k = x + y * S + z * S * S
	const int S2 = S*S;
	ivec3 C;
	C.z = k / S2;
	C.y = (k - C.z * S2) / S;
	C.x = (k - C.y * S - C.z * S2);
	return C;
}

static inline int wind3D(ivec3 c, int S){
	return c.x + (c.y  + c.z * S) * S;
}
static inline uint wind3D(uvec3 c, uint S){
    return c.x + (c.y  + c.z * S) * S;
}
static inline ivec2 unwind2D(int k, int S){
	// k = x + y * S
	ivec2 C;
	C.y = k / S;
	C.x = k - C.y * S;
	return C;
}

static inline int wind2D(ivec2 c, int S){
	return c.x + c.y * S;
}

/**
 * transform the offset in a cube of side (2 + left_margin + right_margin) to a linear index.
 *
 */
static inline int toSharedIndex(ivec3 coord, ivec3 offset, const int left_margin, const int right_margin){
	const int margin = left_margin + right_margin;
	ivec3 coords = coord + offset + ivec3(left_margin);
	return wind3D(coords, 2 + margin);
}

static inline float max3(vec3 v){
	return max(v.x, max(v.y, v.z));
}

static inline float min3(vec3 v){
	return min(v.x, min(v.y, v.z));
}

static inline int min3(ivec3 v){
    return min(v.x, min(v.y, v.z));
}

static inline int max3(ivec3 v){
    return max(v.x, max(v.y, v.z));
}


static inline u8vec4 UnpackUint4x8(uint v){
	u8vec4 A;
	A.x = uint8_t((v >> 0)  & 255u);
	A.y = uint8_t((v >> 8)  & 255u);
	A.z = uint8_t((v >> 16) & 255u);
	A.w = uint8_t((v >> 24) & 255u);
	return A;
}

static inline uint PackUint4x8(u8vec4 A){
	uint v = uint(A.x) | (uint(A.y) << 8) | (uint(A.z) << 16) | (uint(A.w) << 24);
	return v;
}

static inline bool checkMask(const uvec2 mask, const u16vec3 subCoords){ // in [0, 3]
    const uint n = (subCoords.x<<0u) | (subCoords.y<<2u) | (subCoords.z<<4u);
    return ((n >= 32u ? mask.y : mask.x) & (1u<<(n%32u))) != 0;
}

static inline bool checkMask(const uint64_t mask, const ivec3 subCoords){ // in [0, 3]
    const int n = (subCoords.x<<0) | (subCoords.y<<2) | (subCoords.z<<4);
    return (mask & (uint64_t(1)<<n)) != 0;
}

static inline bool checkMask(const uint64_t mask, const int n){ // in [0, 63]
    return (mask & (uint64_t(1)<<n)) != 0;
}
static inline bool checkMask(const uint64_t mask, const uint n){ // in [0, 63]
    return (mask & (uint64_t(1)<<n)) != 0;
}

static inline uint64_t subgroupShuffleU64(uint64_t value, uint id){
    uvec2 v = unpackUint2x32(value);
    v = subgroupShuffle(v, id);
    return packUint2x32(v);
}

////////////////////////  Buffer bindings


struct debugStruct{
	int line;  // line of the error
	int index; // index of the error
	int size;  // size of the buffer
	int floatData; // 1 if the debug info should be interpreted as ints, 2 if the debug info should be interpreted as floats
	ivec4 data; // additional debug info
};

// Set this to one to enable bounds checks at each buffer read or write
#define BoundsCheck 0
#if BoundsCheck
    #define BoundsCheckError 1
    #ifndef __cplusplus
        layout(std430, binding = 15) restrict buffer DebugBlock
            {
                uint32_t debugStructsCount;
                uint32_t debugStructsPadding0;
                uint32_t debugStructsPadding1;
                uint32_t debugStructsPadding2;
                ivec4 debugStructsPadding3;
                debugStruct debugStructsArray[];
            };
            void reportBufferError(int line, int64_t index, int64_t size){
                uint n = atomicAdd(debugStructsCount, 1u);
                debugStructsArray[n].line = line;
                debugStructsArray[n].index = int(index);
                debugStructsArray[n].size = int(size);
                debugStructsArray[n].floatData = 0;
            }
            void reportBufferError(int line, int64_t index, int64_t size, ivec4 intData){
                uint n = atomicAdd(debugStructsCount, 1u);
                debugStructsArray[n].line = line;
                debugStructsArray[n].index = int(index);
                debugStructsArray[n].size = int(size);
                debugStructsArray[n].floatData = 1;
                debugStructsArray[n].data = intData;
            }
            void reportBufferError(int line, int64_t index, int64_t size, vec4 floatData){
                uint n = atomicAdd(debugStructsCount, 1u);
                debugStructsArray[n].line = line;
                debugStructsArray[n].index = int(index);
                debugStructsArray[n].size = int(size);
                debugStructsArray[n].floatData = 2;
                debugStructsArray[n].data = floatBitsToInt(floatData);
            }
    #else
            inline void reportBufferError(int line, int64_t index, int64_t size){
            }
            inline void reportBufferError(int line, int64_t index, int64_t size, ivec4 intData){
            }
            inline void reportBufferError(int line, int64_t index, int64_t size, vec4 floatData){
            }
    #endif

    #define TestBounds(index, size) (index >= 0 && index < size) ? (true) : (reportBufferError(__LINE__, index, size),false)
    #define reportFalse(predicate) (predicate) ? (predicate) : (reportBufferError(__LINE__, 0, 0),false)
    #define PtrLoad(ptr, index, size, default_res) (((index) >= 0 && (index) < size) ? ptr[(index)] : (reportBufferError(__LINE__, (index), size), default_res))
    #define ArrayLoad(type, buf, index, default_res) ((index >= 0 && index < buf.size) ? ((restrict type*)buf.ptr)[index] : (reportBufferError(__LINE__, index, buf.size), default_res))
    #define ArrayStore(type, buf, index, val) if(index >= 0 && index < buf.size) { ((restrict type*)buf.ptr)[index] = val; }else{ reportBufferError(__LINE__, index, buf.size); };
    #define ArrayStoreField(type, field, buf, index, val) if(index >= 0 && index < buf.size) { ((restrict type*)buf.ptr)[index].field = val; }else{ reportBufferError(__LINE__, index, buf.size); };
#else
    #define reportFalse(predicate) true
	#define TestBounds(index, size) true
	#define PtrLoad(ptr, index, size, default_res) ptr[index]
	#define ArrayLoad(type, buf, index, default_res) ((restrict type*)buf.ptr)[index]
	#define ArrayStore(type, buf, index, val) ((restrict type*)buf.ptr)[index] = val
	#define ArrayStoreField(type, field, buf, index, val) ((restrict type*)buf.ptr)[index].field = val

    inline void reportBufferError(int line, int64_t index, int64_t size){
    }
    inline void reportBufferError(int line, int64_t index, int64_t size, ivec4 intData){
    }
    inline void reportBufferError(int line, int64_t index, int64_t size, vec4 floatData){
    }
#endif



#endif /* GPUCOMMONTYPES_H_ */
