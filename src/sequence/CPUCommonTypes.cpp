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

#include <random>
#include "CPUCommonTypes.h"
#include "../glm/gtx/matrix_interpolation.hpp"
#include "cuda/CudaInputData.h"

#ifdef Success
#undef Success
#endif
#include <eigen3/Eigen/SVD>
#include <eigen3/Eigen/Dense>

std::string prettyPrintQuantity(size_t count){
	std::stringstream ss;
	ss <<std::fixed <<std::setprecision(2);

	int n = (int)log10(count) / 3;

	if(n > 0 && n <= 3){
		ss <<count * pow(10, -n * 3);
	}else{
		ss <<count;
	}

	switch(n){
	case 1:
		ss <<" k";
		break;
	case 2:
		ss <<" M";
		break;
	case 3:
		ss <<" G";
		break;
	default:
		ss <<" ";
	}

	return ss.str();
}

std::string prettyPrintTime(double ms){
    std::stringstream ss;
    ss <<std::fixed <<std::setprecision(2);

    if(ms < 1.0f){
        ss <<ms*1000.0f <<"µs";
    }else if(ms < 1000.0f){
        ss <<ms <<"ms";
    }else if(ms < 60*1000){
        ss <<ms/1000 <<"s";
    }else if(ms < 60*60*1000){
        ss <<ms/(60*1000) <<"min";
    }else{
        ss <<ms/(60*60*1000) <<"h";
    }

    return ss.str();
}


std::string CameraInfo::pathOfNthImage(const std::string &sequenceDir,
		int t, bool silhouette, bool mask) const {
	assert(t >= beginId && t <= endId);
	std::string imgPath = "";
    if(silhouette) {
        imgPath = silhouettePath + "/" + string_format(fileformat, t);
    }else if(mask){
        imgPath = maskPath + "/" + string_format(maskFormat, t);
    } else{
        imgPath = path + "/" + string_format(fileformat, t);
    }
	std::filesystem::path path(imgPath); // Construct the path from a string.
	if (path.is_absolute()) {
		return imgPath;
	} else {
		return sequenceDir + "/" + imgPath;
	}
}


void CameraInfo::applyTransform(glm::mat3 rotation,
		glm::vec3 translation, float scale, int LOD) {

	K = this->K_backup;
	R = R_backup * rotation;
	T = (T_backup + R_backup * translation) / scale;
	distortion = distortion_backup;

}

glm::vec3 CameraInfo::center() const {
	return -glm::transpose(R) * T;
}

glm::ivec2 CameraInfo::size() const {
	return glm::ivec2(width, height);
}

glm::vec3 CameraInfo::dir() const {
	return glm::transpose(R)[2];
}

glm::vec2 CameraInfo::toNDC(glm::vec2 Pixel, bool undistort) const {
	glm::vec4 distortion1 = glm::vec4(distortion.at(0), distortion.at(1),
			distortion.at(2), distortion.at(3));
	glm::vec4 K = glm::vec4(this->K[0][0], this->K[1][1], this->K[2][0],
			this->K[2][1]);
	switch (projection_model) {
	case PROJECTION_FOURDVIEW: {
		float fx = K.x;
		float fy = K.y;
		float cx = K.z;
		float cy = K.w;
		float k1 = distortion1.x;
		float k2 = distortion1.y;
		float cx_dist = distortion1.z;
		float cy_dist = distortion1.w;
		if (undistort) {
			float dxl = Pixel.x - cx_dist;
			float dyl = Pixel.y - cy_dist;
			// rd = ru * (1 + k1 * ru2 + k2 * ru4)
			float rd = (float)sqrt(dxl * dxl + dyl * dyl) / 1000.0f;
			float ru = rd;
			for (int i = 0; i < 5; i++) {
				//Newton's method
				float ru2 = ru * ru;
				float ru3 = ru * ru2;
				float ru4 = ru2 * ru2;
				float f = ru * (1.0f + k1 * ru2 + k2 * ru4) - rd;
				float fprime = 1.0f + 3.0f * k1 * ru2 + 4 * k2 * ru3;
				ru -= f / fprime;
				;
			}
			Pixel = glm::vec2(cx_dist, cy_dist)
					+ glm::vec2(dxl, dyl) * ru / std::max(rd, 1.0E-6f); //Avoid division by zero
		}
		return glm::vec2(Pixel.x - cx, Pixel.y - cy) / glm::vec2(fx, fy);
	}
	case PROJECTION_OPENCV: {
		float fx = K.x;
		float fy = K.y;
		float cx = K.z;
		float cy = K.w;
		float k1 = distortion1.x;
		float k2 = distortion1.y;
		float x_distorted = (Pixel.x - cx) / fx;
		float y_distorted = (Pixel.y - cy) / fy;
		glm::vec2 coordsNDC = glm::vec2(x_distorted, y_distorted);
		if (undistort) {
			float rDist = sqrt(
					x_distorted * x_distorted + y_distorted * y_distorted);
			float r = rDist;
			for (int i = 0; i < 5; i++) {
				//Newton's method
				float r2 = r * r;
				float f = r * (1.0f + r2 * (k1 + r2 * k2)) - rDist;
				float fprime = 1.0f + r2 * (3.0f * k1 + r2 * 5.0f * k2);
				r -= f / fprime;
			}
			float s = r / std::max(rDist, 1.0E-6f);
			coordsNDC *= s;
		}
		return coordsNDC;
	}
	default:
		throw "unknown projection model";
	}
}

glm::vec2 CameraInfo::toPixels(glm::vec2 NDCPixel, bool distort) const {
	glm::vec4 distortion1 = glm::vec4(distortion.at(0), distortion.at(1),
			distortion.at(2), distortion.at(3));
	glm::vec4 K = glm::vec4(this->K[0][0], this->K[1][1], this->K[2][0],
			this->K[2][1]);
	switch (projection_model) {
	case PROJECTION_FOURDVIEW: {
		float fx = K.x;
		float fy = K.y;
		float cx = K.z;
		float cy = K.w;
		float k1 = distortion1.x;
		float k2 = distortion1.y;
		float cx_dist = distortion1.z;
		float cy_dist = distortion1.w;
		NDCPixel = glm::vec2(fx * NDCPixel.x + cx, fy * NDCPixel.y + cy);
		if (distort) {
			float dx = (NDCPixel.x - cx_dist) / 1000.0f;
			float dy = (NDCPixel.y - cy_dist) / 1000.0f;
			float r2 = dx * dx + dy * dy;
			float l = 1.0f + r2 * (k1 + r2 * k2);
			//Distorted coordinates
			float x_predicted = cx_dist + dx * l * 1000.0f;
			float y_predicted = cy_dist + dy * l * 1000.0f;
			NDCPixel = glm::vec2(x_predicted, y_predicted);
		}
		return NDCPixel;
	}
	case PROJECTION_OPENCV: {
		float fx = K.x;
		float fy = K.y;
		float cx = K.z;
		float cy = K.w;
		float k1 = distortion1.x;
		float k2 = distortion1.y;
		if (distort) {
			float r2 = NDCPixel.x * NDCPixel.x + NDCPixel.y * NDCPixel.y;
			float l = 1.0f + r2 * (k1 + r2 * k2);
			NDCPixel *= l;
		}
		NDCPixel = glm::vec2(fx * NDCPixel.x + cx, fy * NDCPixel.y + cy);
		return NDCPixel;
	}
	default: {
		throw "unknown projection model";
	}
	}
}

glm::vec3 CameraInfo::project(glm::vec3 position) const {
	return R * position + T;
}

glm::vec3 CameraInfo::unproject(glm::vec2 coords) const {
	glm::mat4 cameraTransform = glm::mat4(R);
	cameraTransform[3] = glm::vec4(T, 1.0);
	glm::vec4 p = glm::inverse(cameraTransform) * glm::vec4(coords, 1.0, 0.0);
	return glm::normalize(glm::vec3(p.x, p.y, p.z));
}

glm::vec3 CameraInfo::unproject(glm::vec2 coords, float depth) const {
	glm::mat4 cameraTransform = glm::mat4(R);
	cameraTransform[3] = glm::vec4(T, 1.0);
	glm::vec4 p = glm::inverse(cameraTransform)
			* glm::vec4(coords * depth, depth, 1.0);
	return glm::vec3(p.x, p.y, p.z);
}

glm::vec3 CameraInfo::getCamCenter() const {
	return glm::vec3(-glm::inverse(R) * T);
}

glm::vec3 CameraInfo::getCamRay() const {
    return glm::vec3(glm::transpose(R)[2]);
}

glm::vec2 CameraInfo::getImageSize() const {
	glm::vec2 image_size = glm::vec2(width, height);
	return image_size;
}

bool CameraInfo::isInsideImageRange(glm::vec2 pixelUV,
		glm::vec2 image_size, float margin) {
	return pixelUV.x > margin && pixelUV.x < image_size.x - margin
			&& pixelUV.y > margin && pixelUV.y < image_size.y - margin;
}

bool CameraInfo::isInsideImageRange(glm::vec2 pixelUV,
		glm::vec2 image_size) {
	return pixelUV.x > 0.0f && pixelUV.x < image_size.x && pixelUV.y > 0.0f
			&& pixelUV.y < image_size.y;
}

glm::mat3 CameraInfo::projectJacobian(glm::vec3 X) const {
	glm::mat3 J(0.0f);
	glm::vec3 X_ = R * X + T;
	float x = X_.x / X_.z;
	float y = X_.y / X_.z;
	float z = X_.z;
	glm::mat3 DivMat = glm::mat3(+1.0f / z, 0, 0, 0, +1.0f / z, 0, -x / z,
			-y / z, 1);
	glm::vec4 distortion1 = glm::vec4(distortion.at(0), distortion.at(1),
			distortion.at(2), distortion.at(3));
	glm::vec4 K = glm::vec4(this->K[0][0], this->K[1][1], this->K[2][0],
			this->K[2][1]);
	switch (projection_model) {
	case PROJECTION_FOURDVIEW: {
		float fx = K.x;
		float fy = K.y;
		float cx = K.z;
		float cy = K.w;
		float k1 = distortion1.x;
		float k2 = distortion1.y;
		float cx_dist = distortion1.z;
		float cy_dist = distortion1.w;
		glm::mat3 KMat = glm::mat3(fx, 0, 0, 0, fy, 0, 0, 0, 1);
		x = fx * x + cx;
		y = fy * y + cy;
		float dx = (x - cx_dist) / 1000.0f;
		float dy = (y - cy_dist) / 1000.0f;
		float dx2 = dx * dx;
		float dy2 = dy * dy;
		float dxy = dx * dy;
		float r2 = dx2 + dy2;
		float l = 1.0f + r2 * (k1 + r2 * k2);
		float two_dl = 2.0f * (k1 + 2.0f * r2 * k2);
		float a = l + dx2 * two_dl;
		float b = l + dy2 * two_dl;
		float c = dxy * two_dl;
		glm::mat3 DistMat = glm::mat3(a, c, 0, c, b, 0, 0, 0, 1);
		J = DistMat * KMat * DivMat;
		break;
	}
	case PROJECTION_OPENCV: {
		float fx = K.x;
		float fy = K.y;
		float k1 = distortion1.x;
		float k2 = distortion1.y;
		float x2 = x * x;
		float y2 = y * y;
		float xy = x * y;
		float r2 = x2 + y2;
		float l = 1.0f + r2 * (k1 + r2 * k2);
		float two_dl = 2.0f * (k1 + 2.0f * r2 * k2);
		float a = l + x2 * two_dl;
		float b = l + y2 * two_dl;
		float c = xy * two_dl;
		glm::mat3 DistMat = glm::mat3(a, c, 0, c, b, 0, 0, 0, 1);
		glm::mat3 KMat = glm::mat3(fx, 0, 0, 0, fy, 0, 0, 0, 1);
		J = KMat * DistMat * DivMat;
		break;
	}
	default: {
		throw "unknown projection model";
	}
	}
	return J; // * R;
}

glm::mat3 CameraInfo::unprojectJacobian(glm::vec2 ndc,
		float depth) const {
	glm::mat3 J(0.0f);
	float x = ndc.x;
	float y = ndc.y;
	float z = depth;
	glm::mat3 DivMatInv = glm::mat3(z, 0, 0, 0, z, 0, x, y, 1);
	glm::vec4 distortion1 = glm::vec4(distortion.at(0), distortion.at(1),
			distortion.at(2), distortion.at(3));
	glm::vec4 K = glm::vec4(this->K[0][0], this->K[1][1], this->K[2][0],
			this->K[2][1]);
	switch (projection_model) {
	case PROJECTION_FOURDVIEW: {
		float fx = K.x;
		float fy = K.y;
		float cx = K.z;
		float cy = K.w;
		float k1 = distortion1.x;
		float k2 = distortion1.y;
		float cx_dist = distortion1.z;
		float cy_dist = distortion1.w;
		glm::mat3 KMatInv = glm::mat3(1.0f / fx, 0, 0, 0, 1.0f / fy, 0, 0, 0,
				1);
		x = fx * x + cx;
		y = fy * y + cy;
		float dx = (x - cx_dist) / 1000.0f;
		float dy = (y - cy_dist) / 1000.0f;
		float dx2 = dx * dx;
		float dy2 = dy * dy;
		float dxy = dx * dy;
		float r2 = dx2 + dy2;
		float l = 1.0f + r2 * (k1 + r2 * k2);
		float two_dl = 2.0f * (k1 + 2.0f * r2 * k2);
		float a = l + dx2 * two_dl;
		float b = l + dy2 * two_dl;
		float c = dxy * two_dl;
		float invD = 1.0f / (a * b - c * c);
		glm::mat3 DistMatInv = glm::mat3(b * invD, -c * invD, 0, -c * invD,
				a * invD, 0, 0, 0, 1);
		J = DivMatInv * KMatInv * DistMatInv;
		break;
	}
	case PROJECTION_OPENCV: {
		float fx = K.x;
		float fy = K.y;
		float k1 = distortion1.x;
		float k2 = distortion1.y;
		float x2 = x * x;
		float y2 = y * y;
		float xy = x * y;
		float r2 = x2 + y2;
		float l = 1.0f + r2 * (k1 + r2 * k2);
		float two_dl = 2.0f * (k1 + 2.0f * r2 * k2);
		float a = l + x2 * two_dl;
		float b = l + y2 * two_dl;
		float c = xy * two_dl;
		float invD = 1.0f / (a * b - c * c);
		glm::mat3 DistMatInv = glm::mat3(b * invD, -c * invD, 0, -c * invD,
				a * invD, 0, 0, 0, 1);
		glm::mat3 KMatInv = glm::mat3(1.0f / fx, 0, 0, 0, 1.0f / fy, 0, 0, 0,
				1);
		J = DivMatInv * DistMatInv * KMatInv;
		break;
	}
	default: {
		throw "unknown projection model";
	}
	}
	return J; // glm::transpose(R) * J;
}


bool AABB_contains(const AABB &first, const AABB &other) {
	if (first.minCorner.x <= other.minCorner.x && first.maxCorner.x >= other.maxCorner.x) {
		if (first.minCorner.y <= other.minCorner.y
				&& first.maxCorner.y >= other.maxCorner.y) {
			return true;
		}
	}
	return false;
}

bool AABB_intersects(const AABB &first, const AABB &other) {
	if (first.maxCorner.x > other.minCorner.x && first.minCorner.x < other.maxCorner.x) {
		if (first.maxCorner.y > other.minCorner.y
				&& first.minCorner.y < other.maxCorner.y) {
			return true;
		}
	}
	return false;
}

float AABB_surfaceArea(const AABB &first) {
	float dx = first.maxCorner.x - first.minCorner.x;
	float dy = first.maxCorner.y - first.minCorner.y;
	return dx + dy;
}

AABB AABB_unionAABB(AABB &box1, AABB &box2) {
	glm::vec2 minCorner = glm::min(box1.minCorner, box2.minCorner);
	glm::vec2 maxCorner = glm::max(box1.maxCorner, box2.maxCorner);
	return AABB { minCorner, maxCorner };
}

CPUCommonTypes::CPUCommonTypes() {
}

CPUCommonTypes::~CPUCommonTypes() {
}

CameraData CameraInfo::toCameraData() const{
	CameraData data;
	data.K = glm::vec4(K[0][0], K[1][1], K[2][0], K[2][1]);
	data.distortion1 = glm::vec4(distortion[0], distortion[1],
			distortion[2], distortion[3]);
	data.distortion2 = glm::ivec4(int(spots.size()), firstSpot, width,
			height);
	glm::mat4x3 cameraTransform = glm::mat4x3(R);
	cameraTransform[3] = T;
	data.cameraTransform = glm::transpose(cameraTransform);
	return data;
}

ImageData CameraInfo::toImageData() const{
	ImageData data;

	data.texture = texture ? texture_handle{texture->getTextureHandle(), texture->getImageHandle()} : texture_handle{};
	data.occupancy = occupancy ? texture_handle{occupancy->getTextureHandle(), occupancy->getImageHandle()} : texture_handle{};
	data.background = background ? texture_handle{background->getTextureHandle(), background->getImageHandle()} : texture_handle{};

	return data;
}

CameraInfo::CameraInfo(const CameraInfo& other) :
	ID(other.ID),
	path(other.path),
	fileformat(other.fileformat),
	silhouettePath(other.silhouettePath),
    maskPath(other.maskPath),
    maskFormat(other.maskFormat),
	beginId(other.beginId),
	endId(other.endId),
	width(other.width),
	height(other.height),
	K(other.K),
	R(other.R),
	T(other.T),
	distortion(other.distortion),
    firstSpot(other.firstSpot),
    spots(other.spots),
	K_backup(other.K_backup),
	R_backup(other.R_backup),
	T_backup(other.T_backup),
	distortion_backup(other.distortion_backup),
	projection_model(other.projection_model),
	texture(nullptr),
	occupancy(nullptr),
	background(nullptr)

{

}

CameraInfo& CameraInfo::operator=(const CameraInfo& other) {
	this->ID=other.ID;
	this->path=other.path;
	this->fileformat=other.fileformat;
	this->silhouettePath=other.silhouettePath;
    this->maskPath=other.maskPath;
    this->maskFormat=other.maskFormat;
	this->beginId=other.beginId;
	this->endId=other.endId;
	this->width=other.width;
	this->height=other.height;
	this->K=other.K;
	this->R=other.R;
	this->T=other.T;
	this->distortion=other.distortion;
    this->firstSpot=other.firstSpot;
    this->spots=other.spots;
	this->K_backup=other.K_backup;
	this->R_backup=other.R_backup;
	this->T_backup=other.T_backup;
	this->distortion_backup=other.distortion_backup;
	this->projection_model=other.projection_model;
	this->texture=nullptr;
	this->occupancy=nullptr;
	this->background=nullptr;

	return *this;
}

CameraInfo::CameraInfo(int id, std::string path,
                       std::string fileNameFormat,
                       std::string silhouettePath,
                       std::string maskPath,
                       std::string maskFormat,
                       int beginId, int endId) :
		ID(id),
		path(path),
		fileformat(fileNameFormat),
		silhouettePath(silhouettePath),
        maskPath(maskPath),
        maskFormat(maskFormat),
		beginId(beginId),
		endId(endId)
{
}

void MLPCPU::init(int nbCams, int MLP_SURFACE_FEATURES, int MLP_ANGULAR_FEATURES, bool perCamLatentCode, bool disable_fresnel_term) {

    const uint64_t seed = 123456; // std::random_device{}();
	std::mt19937 e(seed);
    const float s = 0.4f;
    const float s2 = 0.1f;
    std::uniform_real_distribution<> dist(-s, +s);
    std::uniform_real_distribution<> dist2(-s2, +s2);

    MLP_Data mlp = {};

    for(int r=0; r<NEURONS; r++){
        for(int c=0; c<MLP_Input_size; c++){
            bool unused = (c >= MLP_SURFACE_FEATURES && c < 12) || (c >= 12+MLP_ANGULAR_FEATURES && c < 24) || (c==25 || c==24) || (c == 31 && perCamLatentCode);
            unused = unused || (disable_fresnel_term && c >= 26 && c < 31);
            mlp.A16f[r][c] = float16_t(mlp.A[r][c] = unused ? 0.0f : (float)dist(e)).f;
        }
    }
    for(int r=0; r<NEURONS; r++){
        for(int c=0; c<NEURONS; c++){
            const bool unused = (c == 31 && perCamLatentCode);
            mlp.B16f[r][c] = float16_t(mlp.B[r][c] = unused ? 0.0f : (float)dist(e)).f;
        }
    }
    for(int r=0; r<MLP_Output_size; r++){
        for(int c=0; c<NEURONS; c++){
            const bool unused = false;
            mlp.C16f[r][c] =  float16_t(mlp.C[r][c] = unused ? 0.0f : (float)dist(e)).f;
        }
    }

    mlp_buffer.setElementSize(sizeof(MLP_Data));
    mlp_buffer.storeData((char*)&mlp, 1, GL_MAP_READ_BIT, true);

    ColorCorrectionData correction = {};
    for(int r=0; r<CURVE_POINTS; r++){
        float u = float(r) / float(CURVE_POINTS-1);
//        u = pow(u, 1.0f / 2.2f);
        correction.curve[r] = {u, u, u};
        correction.convolved_curve[r] = {u, u, u};
    }

    std::vector<ColorCorrectionData> vec(nbCams, correction);
    color_correct_buffer.setElementSize(sizeof(ColorCorrectionData));
    color_correct_buffer.storeData((char*)vec.data(), nbCams, GL_MAP_READ_BIT, true);

    std::vector<CameraLatentCode> codes_vec(nbCams);
    if(perCamLatentCode){
        for(int cam=0; cam<nbCams; cam++){
            for(int i=0; i<64; i++){
                codes_vec[cam].code[i] = (float)dist(e);
            }
        }
    }
    camera_latent_codes_buffer.setElementSize(sizeof(CameraLatentCode));
    camera_latent_codes_buffer.storeData((char*)codes_vec.data(), nbCams, GL_MAP_READ_BIT, true);

}

void MLPCPU::saveToDisk(std::basic_ostream<char>& f){
    mlp_buffer.saveToDisk(f);
    color_correct_buffer.saveToDisk(f);
    camera_latent_codes_buffer.saveToDisk(f);
}

void MLPCPU::loadFromDisk(std::basic_istream<char>& f, bool makeResident, GLuint gpuBuffID){
    mlp_buffer.updateFromDisk(f, makeResident, gpuBuffID);
//    color_correct_buffer.updateFromDisk(f, makeResident, gpuBuffID);
    color_correct_buffer.updateFromDisk(f, makeResident, -1);
    camera_latent_codes_buffer.updateFromDisk(f, makeResident, gpuBuffID);

//    MLP_Data data = *(MLP_Data*)glMapNamedBuffer(mlp_buffer.getID(), GL_READ_ONLY);
//    glUnmapNamedBuffer(mlp_buffer.getID());
//
//    Eigen::MatrixXf m;
//    m.resize(32, 32);
//
//    for(int r=0; r<32; r++){
//        for(int c=0; c<32; c++){
//            m(r, c) = data.A[r][c];
//        }
//    }
//
//    Eigen::JacobiSVD<Eigen::MatrixXf> svd;
//    svd.compute(m, Eigen::ComputeThinV | Eigen::ComputeThinU);
//    std::cout << "A singular values:" << std::endl;
//    for(int i=0; i<32; i++){
//        std::cout <<i <<": " <<svd.singularValues()(i) <<std::endl;
//    }
//
//    for(int r=0; r<32; r++){
//        for(int c=0; c<32; c++){
//            m(r, c) = data.B[r][c];
//        }
//    }
//
//    svd.compute(m, Eigen::ComputeThinV | Eigen::ComputeThinU);
//    std::cout << "B singular values:" << std::endl;
//    for(int i=0; i<32; i++){
//        std::cout <<i <<": " <<svd.singularValues()(i) <<std::endl;
//    }


}

void EnvmapCPU::init(vec3 center, vec3 half_extents,
                     ivec3 resolution,
                     int depth_voxels,
                     float far_plane, int SH_Order) {

    this->center = center;
    this->half_extents = half_extents;
    this->SH_Order = SH_Order;

    resolution += 1; // add 1 for interpolation along the shared sides of the frustums

    // +X
    frustum_voxel_res[0] = ivec4(resolution.z, resolution.y, depth_voxels, 0);
    // -X
    frustum_voxel_res[1] = ivec4(resolution.z, resolution.y, depth_voxels, 0);
    // +Y
    frustum_voxel_res[2] = ivec4(resolution.z, resolution.x, depth_voxels, 0);
    // -Y
    frustum_voxel_res[3] = ivec4(resolution.z, resolution.x, depth_voxels, 0);
    // +Z
    frustum_voxel_res[4] = ivec4(resolution.x, resolution.y, depth_voxels, 0);
    // -Z
    frustum_voxel_res[5] = ivec4(resolution.x, resolution.y, depth_voxels, 0);

    num_voxel_tiles = 0;
    num_occupancy_tiles = 0;
    for(int i=0; i<6; i++){
        frustum_fine_res[i] = (frustum_voxel_res[i] + 3) / 4;
        frustum_coarse_res[i] = (frustum_fine_res[i] + 3) / 4;
        frustum_coarser_res[i] = (frustum_coarse_res[i] + 3) / 4;

        num_voxel_tiles += frustum_fine_res[i].x * frustum_fine_res[i].y * frustum_fine_res[i].z;
        num_occupancy_tiles += frustum_coarse_res[i].x * frustum_coarse_res[i].y * frustum_coarse_res[i].z;
    }

    auto product = [](ivec4 dims){
        return dims.x * dims.y * dims.z;
    };
    auto list3D = [](ivec4 dims){
        std::vector<uvec3> coords;
        coords.reserve(dims.x * dims.y * dims.z);
        for(int k=0; k < dims.z; k++) {
            for (int j = 0; j < dims.y; j++) {
                for (int i = 0; i < dims.x; i++) {
                    coords.emplace_back(i, j, k);
                }
            }
        }
        return coords;
    };

    const size_t N = 64 * num_voxel_tiles;
    const size_t M = SH_Order * SH_Order * 8 * num_occupancy_tiles;

    std::vector<i16vec4> occupancy_tiles_vec(num_occupancy_tiles, i16vec4(-1));
    std::vector<uint64_t> fine_occupancy_masks_vec(num_occupancy_tiles);

    std::vector<int> fine_occupancy_vec(num_occupancy_tiles * 64, -1);

    std::vector<i16vec4> voxel_tiles_vec(num_voxel_tiles, i16vec4(-1));
    std::vector<uint64_t> voxel_masks_vec(num_voxel_tiles);

    const auto listTile3D = list3D(ivec4(4,4,4,0));

    uint idx_s2 = 0, idx_s4 = 0;
    for(int face=0; face<6; face++){
        std::vector<int> coarse_occupancy_vec(product(frustum_coarser_res[face]) * 64, -1);
        std::vector<uint64_t> coarse_occupancy_masks_vec(product(frustum_coarser_res[face]));

        for(const uvec3 c6 : list3D(frustum_coarser_res[face])){
            const uint idx_s6 = c6.x +
                                c6.y * frustum_coarser_res[face].x +
                                c6.z * frustum_coarser_res[face].x * frustum_coarser_res[face].y;

            uint64_t mask_s4 = 0;
            for(uvec3 c4 : listTile3D){
                c4 += c6 * 4u;
                const uint suffix_s4 =  wind3D(c4 & 3u, 4u);
                const bool ok_s4 = all(lessThan(c4, uvec3(frustum_coarse_res[face])));
                if(ok_s4){
                    mask_s4 |= uint64_t(ok_s4) << suffix_s4;
                    uint64_t mask_s2 = 0;
                    for(uvec3 c2 : listTile3D){
                        c2 += c4 * 4u;
                        const uint suffix_s2 =  wind3D(c2 & 3u, 4u);
                        const bool ok_s2 = all(lessThan(c2, uvec3(frustum_fine_res[face])));
                        if(ok_s2){
                            mask_s2 |= uint64_t(ok_s2) << suffix_s2;
                            uint64_t mask_s0 = 0;
                            for(uvec3 c0 : listTile3D){
                                c0 += c2 * 4u;
                                const uint suffix_s0 =  wind3D(c0 & 3u, 4u);
                                const bool ok_s0 = all(lessThan(c0, uvec3(frustum_voxel_res[face])));
                                mask_s0 |= uint64_t(ok_s0) << suffix_s0;
                            }
                            voxel_tiles_vec[idx_s2] = i16vec4(c2.x, c2.y, c2.z, face);
                            voxel_masks_vec[idx_s2] = mask_s0;
                            fine_occupancy_vec[(idx_s4 << 6) | suffix_s2] = idx_s2;
                            idx_s2++;
                        }
                    }
                    occupancy_tiles_vec[idx_s4] = i16vec4(c4.x, c4.y, c4.z, face);
                    fine_occupancy_masks_vec[idx_s4] = mask_s2;
                    coarse_occupancy_vec[(idx_s6 << 6) | suffix_s4] = idx_s4;

                    idx_s4++;
                }
            }
            coarse_occupancy_masks_vec[idx_s6] = mask_s4;
        }

        coarse_occupancy[face].storeData(coarse_occupancy_vec.data(), coarse_occupancy_vec.size(), 0, true, false);
        coarse_occupancy_masks[face].storeData(coarse_occupancy_masks_vec.data(), coarse_occupancy_vec.size(), 0, true, false);
    }

    const int neg_one = -1;

    fine_occupancy.storeData(fine_occupancy_vec.data(), fine_occupancy_vec.size(), 0, true, false);
    fine_occupancy_neighbors.storeData(nullptr, fine_occupancy_vec.size()*8, 0, true, false);
    fine_occupancy_neighbors.clear(GL_R32I, GL_RED_INTEGER, GL_INT, &neg_one);
    fine_occupancy_masks.storeData(fine_occupancy_masks_vec.data(), fine_occupancy_masks_vec.size(), 0, true, false);

    occupancy_tiles.storeData(occupancy_tiles_vec.data(), occupancy_tiles_vec.size(), 0, true, false);
    voxel_tiles.storeData(voxel_tiles_vec.data(), voxel_tiles_vec.size(), 0, true, false);
    voxel_masks.storeData(voxel_masks_vec.data(), voxel_masks_vec.size(), 0, true, false);
    voxel_lerp_masks.storeData(nullptr, voxel_masks_vec.size(), 0, true, true);

    tsdfs.storeData(nullptr, N, 0, true, true);
    convolved_tsdfs.storeData(nullptr, N, 0, true, true);
    tsdfs_adam_g1.storeData(nullptr, N, 0, true, true);
    tsdfs_adam_g2.storeData(nullptr, N, 0, true, true);
    tsdfs_grads.storeData(nullptr, N, 0, true, true);
    convolved_tsdfs_grads.storeData(nullptr, N, 0, true, true);

    {
        std::vector<f16vec4> f_vec(N, f16vec4(vec4(0.0f)));
        const uint64_t seed = 123456; // std::random_device{}();
        std::mt19937 e(seed);
        const float s = 0.4f;
        std::uniform_real_distribution<> dist(-s, +s);

        for(int i=0; i<N; i++){
            f_vec[i] = f16vec4(vec4((float)dist(e), (float)dist(e), (float)dist(e), (float)dist(e)));
        }
        features.storeData(f_vec.data(), N, 0, true, false);
        convolved_features.storeData(f_vec.data(), N, 0, true, false);
    }

    features_adam_g1.storeData(nullptr, N, 0, true, true);
    features_adam_g2.storeData(nullptr, N, 0, true, true);
    features_grads.storeData(nullptr, N, 0, true, true);
    convolved_features_grads.storeData(nullptr, N, 0, true, true);

    {
        std::vector<f16vec4> f_vec(M, f16vec4(vec4(0.0f)));
        const uint64_t seed = 123456; // std::random_device{}();
        std::mt19937 e(seed);
        const float s = 0.4f;
        std::uniform_real_distribution<> dist(-s, +s);

        for(int i=0; i<M; i++){
            f_vec[i] = f16vec4(vec4((float)dist(e), (float)dist(e), (float)dist(e), (float)dist(e)));
        }
        angular_features.storeData(f_vec.data(), M, 0, true, false);
    }
    angular_features_adam_g1.storeData(nullptr, M, 0, true, true);
    angular_features_adam_g2.storeData(nullptr, M, 0, true, true);
    angular_features_grads.storeData(nullptr, M, 0, true, true);
    angular_features_averaged_grads.storeData(nullptr, M, 0, true, true);

    const f16vec4 zero_h4 = f16vec4(vec4(0));
    packed_angular_features_half_dims = (int)ceil(sqrt(num_occupancy_tiles));
    angular_features_lerp = std::make_unique<Texture3D>(
            2*packed_angular_features_half_dims,
            2*packed_angular_features_half_dims,
            2*SH_Order*SH_Order,
            GL_RGBA16F,
            GL_RGBA, GL_HALF_FLOAT,
            true, &zero_h4,
            true,
            GL_NEAREST, GL_LINEAR, GL_CLAMP_TO_EDGE
            );
    angular_features_lerp->createBindlessHandles();
    angular_features_lerp->makeTextureHandleResident(true);
    angular_features_lerp->makeImageHandleResident(true, GL_READ_WRITE);

    predictions.storeData(nullptr, N, 0, true, true);
    predictions_grads.storeData(nullptr, N, 0, true, true);

    visibility.storeData(nullptr, (num_voxel_tiles+31) / 32, 0, true, true);

    free_occupancy_tiles.storeData(nullptr, num_occupancy_tiles, 0, true, false);
    free_occupancy_tiles.clear(GL_R32I, GL_RED_INTEGER, GL_INT, &neg_one);
    free_voxel_tiles.storeData(nullptr, num_voxel_tiles, 0, true, false);
    free_occupancy_tiles.clear(GL_R32I, GL_RED_INTEGER, GL_INT, &neg_one);
    free_tiles_count.storeData(nullptr, 2, GL_MAP_READ_BIT, true, true);


    allocate_or_delete_max_stack_size = 1'000'000;
    allocate_or_delete_stack.storeData(nullptr, 8*allocate_or_delete_max_stack_size, 0, true, false);
    allocate_or_delete_stack.clear(GL_R32I, GL_RED_INTEGER, GL_INT, &neg_one);
    allocate_or_delete_current_stack_size.storeData(nullptr, 2, GL_MAP_READ_BIT, true, true);

    // mlp
    {
        const uint64_t seed = 123456; // std::random_device{}();
        std::mt19937 e(seed);
        const float s = 0.4f;
        std::uniform_real_distribution<> dist(-s, +s);

        const int num_weights = 16*16 + 16*16 + 16*3;
        std::vector<float> weights(num_weights);
        std::vector<float16_t> weights_16f(num_weights);

        for(int i=0; i<num_weights; i++){
            weights_16f[i] = float16_t(weights[i] = (float)dist(e));
        }

        mlp.coeffs.storeData(weights.data(), num_weights, 0, true, false, true);
        mlp.coeffs_16f.storeData(weights_16f.data(), num_weights, 0, true, false, true);
        mlp.coeffs_adam_g1.storeData(nullptr, num_weights, 0, true, true, true);
        mlp.coeffs_adam_g2.storeData(nullptr, num_weights, 0, true, true, true);
        mlp.coeffs_grads.storeData(nullptr, num_weights, 0, true, true, true);
    }

    const auto make_proj = [](float w, float h, float n, float f){
        return vec4(2.0f*n/w, 2.0f*n/h, -(f+n)/(f-n), -2.0f*f*n/(f-n));
    };

    // projective projection
    {

        if(far_plane <= std::max(half_extents.x, std::max(half_extents.y, half_extents.z))){
            throw std::string("Far plane is too small. It must be bigger than the biggest half scene extent.");
        }

        far_planes = vec3();
        if(half_extents.x >= half_extents.y && half_extents.x >= half_extents.z){
            far_planes.x = far_plane;
            far_planes.y = (half_extents.y / half_extents.x) * far_plane;
            far_planes.z = (half_extents.z / half_extents.x) * far_plane;
        }else if(half_extents.y >= half_extents.x && half_extents.y >= half_extents.z){
            far_planes.x = (half_extents.x / half_extents.y) * far_plane;
            far_planes.y = far_plane;
            far_planes.z = (half_extents.z / half_extents.y) * far_plane;
        }else{
            far_planes.x = (half_extents.x / half_extents.z) * far_plane;
            far_planes.y = (half_extents.y / half_extents.z) * far_plane;
            far_planes.z = far_plane;
        }

        frustum_proj[0] = make_proj(half_extents.z * 2.0f, half_extents.y * 2.0f, half_extents.x, far_planes.x);
        frustum_proj[1] = make_proj(half_extents.z * 2.0f, half_extents.y * 2.0f, half_extents.x, far_planes.x);
        frustum_proj[2] = make_proj(half_extents.z * 2.0f, half_extents.x * 2.0f, half_extents.y, far_planes.y);
        frustum_proj[3] = make_proj(half_extents.z * 2.0f, half_extents.x * 2.0f, half_extents.y, far_planes.y);
        frustum_proj[4] = make_proj(half_extents.x * 2.0f, half_extents.y * 2.0f, half_extents.z, far_planes.z);
        frustum_proj[5] = make_proj(half_extents.x * 2.0f, half_extents.y * 2.0f, half_extents.z, far_planes.z);
        near_planes = vec3(half_extents);

    }

    envmap_dda_data.storeData(nullptr, 3*dda_buffer_max_samples, GL_MAP_READ_BIT, true, true);
}


UpscaleEnvmapCPU EnvmapCPU::prepareUpscaleData(){
    UpscaleEnvmapCPU upscaleData = {};
    upscaleData.convolved_tsdfs = std::move(convolved_tsdfs);
    upscaleData.convolved_features = std::move(convolved_features);
    upscaleData.angular_features_lerp = std::move(angular_features_lerp);
    upscaleData.packed_angular_features_half_dims = packed_angular_features_half_dims;
    upscaleData.num_voxel_tiles = num_voxel_tiles;
    upscaleData.num_occupancy_tiles = num_occupancy_tiles;
    for(int i=0; i<6; i++){
        upscaleData.coarse_occupancy[i] = std::move(coarse_occupancy[i]);
        upscaleData.coarse_occupancy_masks[i] = std::move(coarse_occupancy_masks[i]);
        upscaleData.frustum_voxel_res[i] = frustum_voxel_res[i];
        upscaleData.frustum_fine_res[i] = frustum_fine_res[i];
        upscaleData.frustum_coarse_res[i] = frustum_coarse_res[i];
        upscaleData.frustum_coarser_res[i] = frustum_coarser_res[i];
    }
    upscaleData.fine_occupancy = std::move(fine_occupancy);
    upscaleData.fine_occupancy_masks = std::move(fine_occupancy_masks);
    upscaleData.voxel_masks = std::move(voxel_masks);

    return upscaleData;

}

void EnvmapCPU::allocateUpscaledGrid(int num_occupancy_tiles, int num_voxel_tiles) {

    auto product = [](ivec4 dims){
        return dims.x * dims.y * dims.z;
    };

    const int neg_one = -1;

    for(int i=0; i<6; i++){
        // take into account the added voxel used for interpolation before multiplying by two.
        frustum_voxel_res[i] = ivec4(ivec3(2*(frustum_voxel_res[i]-1) + 1), 0);
        frustum_fine_res[i] = (frustum_voxel_res[i] + 3) / 4;
        frustum_coarse_res[i] = (frustum_fine_res[i] + 3) / 4;
        frustum_coarser_res[i] = (frustum_coarse_res[i] + 3) / 4;


        coarse_occupancy[i].storeData(nullptr, product(frustum_coarser_res[i]) * 64, 0, true, false);
        coarse_occupancy[i].clear(GL_R32I, GL_RED_INTEGER, GL_INT, &neg_one);
        coarse_occupancy_masks[i].storeData(nullptr, product(frustum_coarser_res[i]), 0, true, true);
    }

    this->num_occupancy_tiles = num_occupancy_tiles;
    this->num_voxel_tiles = num_voxel_tiles;

    fine_occupancy.storeData(nullptr, num_occupancy_tiles * 64, 0, true, false);
    fine_occupancy_neighbors.storeData(nullptr, num_occupancy_tiles * 64 * 8, 0, true, false);
    fine_occupancy_masks.storeData(nullptr, num_occupancy_tiles, 0, true, true);
    occupancy_tiles.storeData(nullptr, num_occupancy_tiles, 0, true, false);

    voxel_tiles.storeData(nullptr, num_voxel_tiles, 0, true, false);
    voxel_masks.storeData(nullptr, num_voxel_tiles, 0, true, true);
    voxel_lerp_masks.storeData(nullptr, num_voxel_tiles, 0, true, true);

    fine_occupancy.clear(GL_R32I, GL_RED_INTEGER, GL_INT, &neg_one);
    fine_occupancy_neighbors.clear(GL_R32I, GL_RED_INTEGER, GL_INT, &neg_one);
    occupancy_tiles.clear(GL_R32I, GL_RED_INTEGER, GL_INT, &neg_one);
    voxel_tiles.clear(GL_R32I, GL_RED_INTEGER, GL_INT, &neg_one);

    const f16vec4 zero_h4 = f16vec4(vec4(0));
    packed_angular_features_half_dims = (int)ceil(sqrt(num_occupancy_tiles));
    angular_features_lerp = std::make_unique<Texture3D>(
            2*packed_angular_features_half_dims,
            2*packed_angular_features_half_dims,
            2*SH_Order*SH_Order,
            GL_RGBA16F,
            GL_RGBA, GL_HALF_FLOAT,
            true, &zero_h4,
            true,
            GL_NEAREST, GL_LINEAR, GL_CLAMP_TO_EDGE
    );
    angular_features_lerp->createBindlessHandles();
    angular_features_lerp->makeTextureHandleResident(true);
    angular_features_lerp->makeImageHandleResident(true, GL_READ_WRITE);

    const size_t N = 64 * num_voxel_tiles;
    const size_t M = SH_Order * SH_Order * 8 * num_occupancy_tiles;

    tsdfs.storeData(nullptr, N, 0, true, true);
    convolved_tsdfs.storeData(nullptr, N, 0, true, true);
    tsdfs_adam_g1.storeData(nullptr, N, 0, true, true);
    tsdfs_adam_g2.storeData(nullptr, N, 0, true, true);
    tsdfs_grads.storeData(nullptr, N, 0, true, true);
    convolved_tsdfs_grads.storeData(nullptr, N, 0, true, true);

    features.storeData(nullptr, N, 0, true, true);
    convolved_features.storeData(nullptr, N, 0, true, true);
    features_adam_g1.storeData(nullptr, N, 0, true, true);
    features_adam_g2.storeData(nullptr, N, 0, true, true);
    features_grads.storeData(nullptr, N, 0, true, true);
    convolved_features_grads.storeData(nullptr, N, 0, true, true);

    predictions.storeData(nullptr, N, 0, true, true);
    predictions_grads.storeData(nullptr, N, 0, true, true);

    angular_features.storeData(nullptr, M, 0, true, true);
    angular_features_adam_g1.storeData(nullptr, M, 0, true, true);
    angular_features_adam_g2.storeData(nullptr, M, 0, true, true);
    angular_features_grads.storeData(nullptr, M, 0, true, true);
    angular_features_averaged_grads.storeData(nullptr, M, 0, true, true);

    visibility.storeData(nullptr, (num_voxel_tiles+31)/32, 0, true, true);

    // all tiles are freed by default
    std::vector<int> tile_indices;
    free_tiles_count_cpu = ivec2(num_occupancy_tiles, num_voxel_tiles);
    free_tiles_count.storeData(&free_tiles_count_cpu.x, 2, GL_MAP_READ_BIT, true, false);

    tile_indices = std::vector<int>(num_occupancy_tiles);
    for(int i=0; i<num_occupancy_tiles; i++){
        tile_indices[i] = num_occupancy_tiles-1 - i;
    }
    free_occupancy_tiles.storeData(tile_indices.data(), num_occupancy_tiles, 0, true, false);

    tile_indices = std::vector<int>(num_voxel_tiles);
    for(int i=0; i<num_voxel_tiles; i++){
        tile_indices[i] = num_voxel_tiles-1 - i;
    }
    free_voxel_tiles.storeData(tile_indices.data(), num_voxel_tiles, 0, true, false);


}

void EnvmapCPU::readSparseGridInfo(){
    int* ptr = (int*)glMapNamedBuffer(free_tiles_count.getID(), GL_READ_ONLY);
    free_tiles_count_cpu = ivec2(ptr[0], ptr[1]);
    glUnmapNamedBuffer(free_tiles_count.getID());
}

EnvmapGPU EnvmapCPU::toGL() {
    EnvmapGPU data{};

    for(int i=0; i<6; i++){
        data.coarse_occupancy[i] = coarse_occupancy[i].toBufferHandle();
        data.coarse_occupancy_masks[i] = coarse_occupancy_masks[i].toBufferHandle();
    }

    data.fine_occupancy = fine_occupancy.toBufferHandle();
    data.fine_occupancy_neighbors = fine_occupancy_neighbors.toBufferHandle();
    data.fine_occupancy_masks = fine_occupancy_masks.toBufferHandle();

    data.tsdfs = tsdfs.toBufferHandle();
    data.convolved_tsdfs = convolved_tsdfs.toBufferHandle();
    data.tsdfs_adam_g1 = tsdfs_adam_g1.toBufferHandle();
    data.tsdfs_adam_g2 = tsdfs_adam_g2.toBufferHandle();
    data.tsdfs_grads = tsdfs_grads.toBufferHandle();
    data.convolved_tsdfs_grads = convolved_tsdfs_grads.toBufferHandle();

    data.features = features.toBufferHandle();
    data.convolved_features = convolved_features.toBufferHandle();
    data.features_adam_g1 = features_adam_g1.toBufferHandle();
    data.features_adam_g2 = features_adam_g2.toBufferHandle();
    data.features_grads = features_grads.toBufferHandle();
    data.convolved_features_grads = convolved_features_grads.toBufferHandle();

    data.angular_features = angular_features.toBufferHandle();
    data.angular_features_adam_g1 = angular_features_adam_g1.toBufferHandle();
    data.angular_features_adam_g2 = angular_features_adam_g2.toBufferHandle();
    data.angular_features_grads = angular_features_grads.toBufferHandle();
    data.angular_features_averaged_grads = angular_features_averaged_grads.toBufferHandle();

    data.angular_features_tex = angular_features_lerp->getHandles();

    data.predictions = predictions.toBufferHandle();
    data.predictions_grads = predictions_grads.toBufferHandle();

    data.visibility = visibility.toBufferHandle();

    data.occupancy_tiles = occupancy_tiles.toBufferHandle();
    data.voxel_tiles = voxel_tiles.toBufferHandle();
    data.voxel_masks = voxel_masks.toBufferHandle();
    data.voxel_lerp_masks = voxel_lerp_masks.toBufferHandle();

    data.free_occupancy_tiles = free_occupancy_tiles.toBufferHandle();
    data.free_voxel_tiles = free_voxel_tiles.toBufferHandle();
    data.free_tiles_count = free_tiles_count.toBufferHandle();

    data.allocate_or_delete_stack = allocate_or_delete_stack.toBufferHandle();
    data.allocate_or_delete_current_stack_size = allocate_or_delete_current_stack_size.toBufferHandle();

    data.num_voxel_tiles = num_voxel_tiles;
    data.num_occupancy_tiles = num_occupancy_tiles;
    data.packed_angular_features_half_dims = packed_angular_features_half_dims;

    data.center = center;
    data.SH_Order = SH_Order;
    data.half_extents = half_extents;
    data.allocate_or_delete_max_stack_size = allocate_or_delete_max_stack_size;

    for(int i=0; i<6; i++){
        data.frustum_proj[i] = frustum_proj[i];
        data.frustum_voxel_res[i] = frustum_voxel_res[i];
        data.frustum_fine_res[i] = frustum_fine_res[i];
        data.frustum_coarse_res[i] = frustum_coarse_res[i];
        data.frustum_coarser_res[i] = frustum_coarser_res[i];
    }

    data.mlp_coeffs = mlp.coeffs.toBufferHandle();
    data.mlp_coeffs_16f = mlp.coeffs_16f.toBufferHandle();
    data.mlp_coeffs_adam_g1 = mlp.coeffs_adam_g1.toBufferHandle();
    data.mlp_coeffs_adam_g2 = mlp.coeffs_adam_g2.toBufferHandle();
    data.mlp_coeffs_grads = mlp.coeffs_grads.toBufferHandle();

    return data;
}
