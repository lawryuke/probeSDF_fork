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

#ifndef MYPROJECT_COMMON_CUH
#define MYPROJECT_COMMON_CUH


#include "helper_math.h"
#include "helper_cuda.h"
#include "../../opengl_loader/glad/glad.h"
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cuda_gl_interop.h>
#include <surface_indirect_functions.h>

__device__ inline __half2 lerp(__half2 v0, __half2 v1, __half2 t) {
    return __hfma2(t, v1, __hfma2(-t, v0, v0));
}

struct __align__(8) Half4
{
    __half2 xy;
    __half2 zw;

    inline explicit Half4() = default;

    __device__ inline explicit Half4(__half x, __half y, __half z, __half w) : xy(make_half2(x, y)), zw(make_half2(z, w)) {
    }
    __device__ inline explicit Half4(__half2 xy, __half2 zw) : xy(xy), zw(zw) {
    }
    __device__ inline explicit Half4(__half x) : xy(__half2half2(x)), zw(__half2half2(x)) {
    }
    __device__ inline explicit Half4(float x) : Half4(make_float4(x)) {
    }
    __device__ inline explicit Half4(float x, float3 y) : Half4(make_float4(x, y.x, y.y, y.z)) {
    }
    __device__ inline explicit Half4(float3 x, float y) : Half4(make_float4(x.x, x.y, x.z, y)) {
    }
    __device__ inline explicit Half4(float x, float y, float z, float w) : Half4(make_float4(x, y, z, w)) {
    }
    __device__ inline explicit Half4(float4 v) {
        xy = __floats2half2_rn(v.x, v.y);
        zw = __floats2half2_rn(v.z, v.w);
    }
    __device__ inline float4 to_float4() const{
        float2 fxy = __half22float2(xy);
        float2 fzw = __half22float2(zw);
        return make_float4(fxy.x, fxy.y, fzw.x, fzw.y);
    }

    __device__ inline __half x() const{
        return __low2half(xy);
    }
    __device__ inline __half y() const{
        return __high2half(xy);
    }
    __device__ inline __half z() const{
        return __low2half(zw);
    }
    __device__ inline __half w() const{
        return __high2half(zw);
    }

    __device__ inline float xf() const{
        return __low2float(xy);
    }
    __device__ inline float yf() const{
        return __high2float(xy);
    }
    __device__ inline float zf() const{
        return __low2float(zw);
    }
    __device__ inline float wf() const{
        return __high2float(zw);
    }

    __device__ inline __half2 xx() const{
        return __low2half2(xy);
    }
    __device__ inline __half2 yy() const{
        return __high2half2(xy);
    }
    __device__ inline __half2 zz() const{
        return __low2half2(zw);
    }
    __device__ inline __half2 ww() const{
        return __high2half2(zw);
    }
};

__device__ inline Half4 lerp(Half4 v0, Half4 v1, Half4 t) {
    return Half4(
            lerp(v0.xy, v1.xy, t.xy),
            lerp(v0.zw, v1.zw, t.zw));
}
__device__ inline Half4 lerp(Half4 v0, Half4 v1, float t) {
    __half2 t2 = __float2half2_rn(t);
    return Half4(
            lerp(v0.xy, v1.xy, t2),
            lerp(v0.zw, v1.zw, t2));
}

inline __device__ float4 sqrtf(float4 v)
{
    return make_float4(sqrtf(v.x), sqrtf(v.y), sqrtf(v.z), sqrtf(v.w));
}
inline __device__ float4 rsqrtf(float4 v)
{
    return make_float4(rsqrtf(v.x), rsqrtf(v.y), rsqrtf(v.z), rsqrtf(v.w));
}

inline __device__ Half4 sqrtf(Half4 v)
{
    return Half4(h2sqrt(v.xy), h2sqrt(v.zw));
}
inline __device__ Half4 rsqrtf(Half4 v)
{
    return Half4(h2rsqrt(v.xy), h2rsqrt(v.zw));
}

inline __device__ Half4 __shfl_xor_sync(const unsigned mask, const Half4 var, const int delta, const int width) {
    Half4 h;
    h.xy = __shfl_xor_sync(mask, var.xy, delta, width);
    h.zw = __shfl_xor_sync(mask, var.zw, delta, width);

//    uint64_t m;
//    memcpy(&m, &var, 8);
//    m = __shfl_xor_sync(mask, m, delta, width);
//    memcpy(&h, &m, 8);

    return h;
}

#define __HALF2_TO_CUI(var) *(reinterpret_cast<const uint*>(&(var)))
inline __device__ void global_atomicAdd_half2(__half2 * __restrict__ ptr, const __half2 value)
{
    // Using a regular __half2 atomicAdd does not generate the correct instructions, we use an asm statement instead.
    // Vector atomics is only supported for sm90 so with use 2 f16x2 atomics to handle one half4.
    asm volatile("cvta.global.u64 %0, %0;\n red.relaxed.global.add.noftz.f16x2 [%0], %1;" :: "l"(ptr), "r"(__HALF2_TO_CUI(value)) : "memory");
}

inline __device__ void global_atomicAdd(Half4* __restrict__ address, const Half4& h){
    global_atomicAdd_half2(&address->xy, h.xy);
    global_atomicAdd_half2(&address->zw, h.zw);
}

inline __device__ void global_atomicAdd(Half4& address, const Half4& h){
    global_atomicAdd(&address, h);
}

inline __device__ __half2 dot_h2(const Half4& a, const Half4& b)
{
    return __hfma2(a.xy, b.xy, __hmul2(a.zw, b.zw));
}
inline __device__ __half dot_h(const Half4& a, const Half4& b)
{
    __half2 r = dot_h2(a, b);
    return r.x + r.y;
}
inline __device__ __half2 dot_fma(const Half4& a, const Half4& b, __half2 c)
{
    __hfma2(a.xy, b.xy, c);
    __hfma2(a.zw, b.zw, c);
    return c;
}
inline __device__ Half4 hfma4(const Half4& a, const Half4& b, Half4& c)
{
    __hfma2(a.xy, b.xy, c.xy);
    __hfma2(a.zw, b.zw, c.zw);
    return c;
}

inline __device__ Half4 operator/(const Half4& a, const Half4& b)
{
    return Half4{__h2div(a.xy, b.xy), __h2div(a.zw, b.zw)};
}
inline __device__ Half4 operator*(const Half4& a, const Half4& b)
{
    return Half4{__hmul2(a.xy, b.xy), __hmul2(a.zw, b.zw)};
}
inline __device__ Half4 operator*(const Half4& a, const __half b)
{
    __half2 h2b = make_half2(b, b);
    return Half4{__hmul2(a.xy, h2b), __hmul2(a.zw, h2b)};
}
inline __device__ Half4 operator*(const Half4& a, const float b)
{
    return a * __float2half(b);
}
inline __device__ Half4 operator*=(Half4& a, const Half4& b)
{
    a.xy = __hmul2(a.xy, b.xy);
    a.zw = __hmul2(a.zw, b.zw);
    return a;
}
inline __device__ Half4 operator*=(Half4& a, const __half b)
{
    __half2 h2b = make_half2(b, b);
    a.xy = __hmul2(a.xy, h2b);
    a.zw = __hmul2(a.zw, h2b);
    return a;
}
inline __device__ Half4 operator+(const Half4& a, const Half4& b)
{
    return Half4{__hadd2(a.xy, b.xy), __hadd2(a.zw, b.zw)};
}
inline __device__ Half4 operator+=(Half4& a, const Half4& b)
{
    a.xy = __hadd2(a.xy, b.xy);
    a.zw = __hadd2(a.zw, b.zw);
    return a;
}inline __device__ Half4 operator-(const Half4& a, const Half4& b)
{
    return Half4{__hsub2(a.xy, b.xy), __hsub2(a.zw, b.zw)};
}
inline __device__ Half4 operator-=(Half4& a, const Half4& b)
{
    a.xy = __hsub2(a.xy, b.xy);
    a.zw = __hsub2(a.zw, b.zw);
    return a;
}

inline __device__ bool operator==(const Half4& a, const Half4& b)
{
    return a.xy == b.xy && a.zw == b.zw;
}

__device__ inline float sign(float f){
    return f > 0.0f ? 1.0f : -1.0f;
}
__device__ inline __half2 sign(__half2 f){
    const __half2 z = make_half2(__float2half(0.0f), __float2half(0.0f));
    return __hge2(f, z) - __hle2(f, z);
}

__device__ inline Half4 sign(Half4 f){
    return Half4(sign(f.xy), sign(f.zw));
}

__device__ inline Half4 abs(Half4 f){
    return Half4(__habs2(f.xy), __habs2(f.zw));
}
__device__ inline Half4 min(Half4 f1, Half4 f2){
    return Half4(__hmin2(f1.xy, f2.xy), __hmin2(f1.zw, f2.zw));
}
__device__ inline Half4 max(Half4 f1, Half4 f2){
    return Half4(__hmax2(f1.xy, f2.xy), __hmax2(f1.zw, f2.zw));
}

const float softplus_beta = 2.0f;
const float inverse_softplus_beta = 1.0f / softplus_beta;
const float softplus_threshold = 10.0f;

__device__ inline float softplus(const float value) {
    return value * softplus_beta > softplus_threshold ? value : (1.0f / softplus_beta) * logf(1.0f + expf(value * softplus_beta));
}
__device__ inline float softplus(const float value, float& d_value) {
    const bool big = value * softplus_beta > 20.0f;
    const float e = expf(value * softplus_beta);
    d_value = big ? 1.0f : e / (1.0f + e);
    return big ? value : (1.0f / softplus_beta) * logf(1.0f + e);
}
__device__ inline __half2 softplus(__half2 value) {
    const __half2 softplus_beta2 = __float2half2_rn(softplus_beta);
    const __half2 inverse_softplus_beta2 = __float2half2_rn(inverse_softplus_beta);
    const __half2 softplus_threshold2 = __float2half2_rn(softplus_threshold);
    const __half2 Zero_h2 = __float2half2_rn(0.0f);
    const __half2 One_h2 = __float2half2_rn(1.0f);

    const __half2 m = __hge2(value * softplus_beta2, softplus_threshold2);
    const __half2 u = inverse_softplus_beta2 * h2log(One_h2 + h2exp(value * softplus_beta2));
    if(m.x == Zero_h2.x) value.x = u.x;
    if(m.y == Zero_h2.y) value.y = u.y;
    return value;
}
__device__ inline __half2 d_softplus(__half2 value, __half2& d_value) {
    const __half2 softplus_beta2 = __float2half2_rn(softplus_beta);
    const __half2 inverse_softplus_beta2 = __float2half2_rn(inverse_softplus_beta);
    const __half2 softplus_threshold2 = __float2half2_rn(softplus_threshold);
    const __half2 Zero_h2 = __float2half2_rn(0.0f);
    const __half2 One_h2 = __float2half2_rn(1.0f);

    const __half2 m = __hge2(value * softplus_beta2, softplus_threshold2);
    const __half2 e = h2exp(value * softplus_beta2);
    const __half2 u = inverse_softplus_beta2 * h2log(One_h2 + e);
    d_value = e / (One_h2 + e);
    if(m.x == Zero_h2.x) value.x = u.x;
    if(m.y == Zero_h2.y) value.y = u.y;
    if(m.x != Zero_h2.x) d_value.x = One_h2.x;
    if(m.y != Zero_h2.y) d_value.y = One_h2.y;
    return value;
}

__device__ inline Half4 softplus_yzw(Half4 value) {
    const __half x = value.xy.x;
    value.xy = softplus(value.xy);
    value.zw = softplus(value.zw);
    value.xy.x = x;
    return value;
}
__device__ inline Half4 d_softplus_yzw(Half4 value, Half4& d_value) {
    const __half x = value.xy.x;
    value.xy = d_softplus(value.xy, d_value.xy);
    value.zw = d_softplus(value.zw, d_value.zw);
    value.xy.x = x;
    d_value.xy.x = x;
    return value;
}

__device__ inline float sigmoid(float value) {
    const bool big = value > 10.0f;
    const float e = expf(value);
    float res = e / (1.0f + e);
    if(big) res = 1.0f;
    return res;
}
__device__ inline float d_sigmoid(float value, float& d_value) {
    const bool big = value > 10.0f;
    const float e = expf(value);
    float res = e / (1.0f + e);

    if(big) res = 1.0f;
    d_value = value - value * value;
    return res;
}

__device__ inline __half2 sigmoid(__half2 value) {
    const __half2 big = __hge2(value, __float2half2_rn(10.0f));
    const __half2 e = h2exp(value);

    __half2 res = e / (__float2half2_rn(1.0f) + e);

    if(big.x) res.x = __float2half(1.0f);
    if(big.y) res.y = __float2half(1.0f);
    return res;
}
__device__ inline __half2 d_sigmoid(__half2 value, __half2& d_value) {
    const __half2 big = __hge2(value, __float2half2_rn(10.0f));
    const __half2 e = h2exp(value);

    __half2 res = e / (__float2half2_rn(1.0f) + e);

    if(big.x) res.x = __float2half(1.0f);
    if(big.y) res.y = __float2half(1.0f);

    d_value = value - value * value;

    return res;
}

__device__ inline Half4 sigmoid_yzw(Half4 value) {
    const __half x = value.xy.x;
    value.xy = sigmoid(value.xy);
    value.zw = sigmoid(value.zw);
    value.xy.x = x;
    return value;
}

__device__ inline Half4 d_sigmoid_yzw(Half4 value, Half4& d_value) {
    const __half x = value.xy.x;
    value.xy = d_sigmoid(value.xy, d_value.xy);
    value.zw = d_sigmoid(value.zw, d_value.zw);
    value.xy.x = x;
    d_value.xy.x = __float2half(1.0f);
    return value;
}


__device__ inline int3 unwind3D(int k, int S) {
    // k = x + y * S + z * S * S
    const int S2 = S * S;
    int3 C;
    C.z = k / S2;
    C.y = (k - C.z * S2) / S;
    C.x = (k - C.y * S - C.z * S2);
    return C;
}
__device__ inline int wind3D(int3 c, int S){
    return c.x + (c.y  + c.z * S) * S;
}
__device__ inline uint wind3D(uint3 c, int S){
    return c.x + (c.y  + c.z * S) * S;
}
__device__ inline int2 unwind2D(int k, int S){
    int2 C;
    C.y = k / S;
    C.x = k - C.y * S;
    return C;
}
__device__ inline int wind2D(int x, int y, int S){
    return x + y * S;
}
__device__ inline int wind2D(int2 c, int S){
    return c.x + c.y * S;
}

__device__ inline bool checkCompressedOccupancy(const uint64_t compressedOccupancy, const int3 subCoords) { // in [0, 3]
    const int n = (subCoords.x << 0) | (subCoords.y << 2) | (subCoords.z << 4);
    return (compressedOccupancy & (1ULL << n)) != 0;
}

__device__ inline float3 toWorldCoord(float3 gridCoord, float voxel_size, float3 minCorner) {
    return gridCoord * voxel_size + minCorner;
}

__device__ inline Half4 read_half4_from_surface(cudaSurfaceObject_t surf, int x, int y, int z){
    uint2 ret = surf3Dread<uint2>(surf, x * sizeof(uint2), y, z);
    Half4 h{};
    memcpy(&h, &ret, sizeof(uint2));
    return h;
}
__device__ inline Half4 read_half4_from_surface(cudaSurfaceObject_t surf, int3 coords) {
    return read_half4_from_surface(surf, coords.x, coords.y, coords.z);
}

__device__ inline float4 read_float4_from_surface(cudaSurfaceObject_t surf, int x, int y, int z){
    return surf3Dread<float4>(surf, x * sizeof(float4), y, z);
}

__device__ inline float4 read_float4_from_surface(cudaSurfaceObject_t surf, int3 P){
    return surf3Dread<float4>(surf, P.x * sizeof(float4), P.y, P.z);
}

__device__ inline void write_half4_to_surface(cudaSurfaceObject_t surf, Half4 h, int x, int y, int z){
    uint2 value = make_uint2(0, 0);
    memcpy(&value, &h, sizeof(uint2));
    surf3Dwrite<uint2>(value, surf, x * sizeof(uint2), y, z);
}
__device__ inline void write_half4_to_surface(cudaSurfaceObject_t surf, Half4 h, int3 coords){
    write_half4_to_surface(surf, h, coords.x, coords.y, coords.z);
}

__device__ inline void write_half4_to_surface(cudaSurfaceObject_t surf, Half4 h, int x, int y){
    uint2 value = make_uint2(0, 0);
    memcpy(&value, &h, sizeof(uint2));
    surf2Dwrite<uint2>(value, surf, x * sizeof(uint2), y);
}
__device__ inline void write_half4_to_surface(cudaSurfaceObject_t surf, int2 coords, Half4 h){
    write_half4_to_surface(surf, h, coords.x, coords.y);
}

__device__ inline void write_float4_to_surface(cudaSurfaceObject_t surf, float4 v, int x, int y){
    surf2Dwrite<float4>(v, surf, x * sizeof(float4), y);
}
__device__ inline void write_float4_to_surface(cudaSurfaceObject_t surf, int3 coords, float4 value){
    surf3Dwrite<float4>(value, surf, coords.x * sizeof(float4), coords.y, coords.z);
}


__device__ inline float2 read_float2_from_surface(cudaSurfaceObject_t surf, int2 coords) {
    return surf2Dread<float2>(surf, coords.x * sizeof(float2), coords.y);
}
__device__ inline void write_float2_to_surface(cudaSurfaceObject_t surf, int2 coords, float2 value) {
    surf2Dwrite<float2>(value, surf, coords.x * sizeof(float2), coords.y);
}

__device__ inline void write_float_to_surface(cudaSurfaceObject_t surf, int2 coords, float value) {
    surf2Dwrite<float>(value, surf, coords.x * sizeof(float), coords.y);
}

__device__ inline uint read_uint_from_surface(cudaSurfaceObject_t surf, uint3 coords) {
    return surf3Dread<uint>(surf, coords.x * sizeof(int), coords.y, coords.z);
}
__device__ inline int read_int_from_surface(cudaSurfaceObject_t surf, uint3 coords) {
    return surf3Dread<int>(surf, coords.x * sizeof(int), coords.y, coords.z);
}
__device__ inline int read_int_from_surface(cudaSurfaceObject_t surf, int3 coords) {
    return surf3Dread<int>(surf, coords.x * sizeof(int), coords.y, coords.z);
}
__device__ inline int read_int_from_surface(cudaSurfaceObject_t surf, int x, int y) {
    return surf2Dread<int>(surf, x * sizeof(int), y);
}
__device__ inline int read_int_from_surface(cudaSurfaceObject_t surf, int2 coords) {
    return surf2Dread<int>(surf, coords.x * sizeof(int), coords.y);
}
__device__ inline int4 read_int4_from_surface(cudaSurfaceObject_t surf, int3 coords) {
    return surf3Dread<int4>(surf, coords.x * sizeof(int4), coords.y, coords.z);
}
__device__ inline uchar4 read_uchar4_from_surface(cudaSurfaceObject_t surf, int2 coords) {
    return surf2Dread<uchar4>(surf, coords.x * sizeof(uchar4), coords.y);
}
__device__ inline Half4 read_half4_from_surface(cudaSurfaceObject_t surf, int2 coords) {
    uint2 ret = surf2Dread<uint2>(surf, coords.x * sizeof(uint2), coords.y);
    Half4 h{};
    memcpy(&h, &ret, sizeof(uint2));
    return h;
}
__device__ inline void write_half_to_surface(cudaSurfaceObject_t surf, int3 coords, __half h){
    surf3Dwrite<ushort>(__half_as_ushort(h), surf, coords.x * sizeof(ushort), coords.y, coords.z);
}
__device__ inline __half read_half_from_surface(cudaSurfaceObject_t  surf, int x, int y, int z){
    ushort value = surf3Dread<ushort>(surf, x * sizeof(ushort), y, z);
    return __ushort_as_half(value);
}
__device__ inline __half read_half_from_surface(cudaSurfaceObject_t  surf, int3 coords){
    return read_half_from_surface(surf, coords.x, coords.y, coords.z);
}
__device__ inline float4 read_float4_from_surface(cudaSurfaceObject_t surf, int2 coords) {
    return surf2Dread<float4>(surf, coords.x * sizeof(float4), coords.y);
}
__device__ inline float read_float_from_surface(cudaSurfaceObject_t surf, int2 coords) {
    return surf2Dread<float>(surf, coords.x * sizeof(float), coords.y);
}
__device__ inline float read_float_from_surface(cudaSurfaceObject_t surf, int x, int y, int z) {
    return surf3Dread<float>(surf, x * sizeof(float), y, z);
}
__device__ inline float read_float_from_surface(cudaSurfaceObject_t surf, int3 coords) {
    return surf3Dread<float>(surf, coords.x * sizeof(float), coords.y, coords.z);
}
__device__ inline void write_float_to_surface(cudaSurfaceObject_t surf, int3 coords, float f) {
    surf3Dwrite<float>(f, surf, coords.x * sizeof(float), coords.y, coords.z);
}

__device__ inline float4 read_float4_from_texture(cudaTextureObject_t tex, int3 coords) {
    return tex3D<float4>(tex, coords.x, coords.y, coords.z);
}
__device__ inline int read_int_from_texture(cudaTextureObject_t tex, int3 coords) {
    return tex3D<int>(tex, coords.x, coords.y, coords.z);
}
__device__ inline uint read_uint_from_texture(cudaTextureObject_t tex, int3 coords) {
    return tex3D<uint>(tex, coords.x, coords.y, coords.z);
}

__device__ inline float4 read_float4_from_texture(cudaTextureObject_t tex, uint3 coords) {
    return tex3D<float4>(tex, coords.x, coords.y, coords.z);
}
__device__ inline int read_int_from_texture(cudaTextureObject_t tex, uint3 coords) {
    return tex3D<int>(tex, coords.x, coords.y, coords.z);
}
__device__ inline uint read_uint_from_texture(cudaTextureObject_t tex, uint3 coords) {
    return tex3D<uint>(tex, coords.x, coords.y, coords.z);
}


const int ALLOCATED = 1;


__device__ inline int2 operator/(const int2 a, const int b){
    return make_int2(a.x / b, a.y / b);
}
__device__ inline int2 operator%(const int2 a, const int b){
    return make_int2(a.x % b, a.y % b);
}

__host__ __device__ inline int3 make_int3(const int4 a){
    return make_int3(a.x, a.y, a.z);
}

__host__ __device__ inline int3 operator/(const int3 a, const int b){
    return make_int3(a.x / b, a.y / b, a.z / b);
}
__device__ inline int3 operator%(const int3 a, const int b){
    return make_int3(a.x % b, a.y % b, a.z % b);
}
__device__ inline int3 operator&(const int3 a, const int b){
    return make_int3(a.x & b, a.y & b, a.z & b);
}
__device__ inline int3 operator>>(const int3 a, const int b){
    return make_int3(a.x >> b, a.y >> b, a.z >> b);
}
__device__ inline int3 operator<<(const int3 a, const int b){
    return make_int3(a.x << b, a.y << b, a.z << b);
}
__device__ inline int3 operator|(const int3 a, const int3 b){
    return make_int3(a.x | b.x, a.y | b.y, a.z | b.z);
}
__device__ inline bool operator==(const int3 a, const int3 b){
    return a.x == b.x && a.y == b.y && a.z == b.z;
}
__device__ inline bool operator!=(const int3 a, const int3 b){
    return !(a==b);
}


__device__ inline uint3 operator/(const uint3 a, const uint b){
    return make_uint3(a.x / b, a.y / b, a.z / b);
}
__device__ inline uint3 operator%(const uint3 a, const uint b){
    return make_uint3(a.x % b, a.y % b, a.z % b);
}
__device__ inline uint3 operator&(const uint3 a, const uint b){
    return make_uint3(a.x & b, a.y & b, a.z & b);
}
__device__ inline uint3 operator>>(const uint3 a, const uint b){
    return make_uint3(a.x >> b, a.y >> b, a.z >> b);
}
__device__ inline uint3 operator<<(const uint3 a, const uint b){
    return make_uint3(a.x << b, a.y << b, a.z << b);
}
__device__ inline uint3 operator|(const uint3 a, const uint3 b){
    return make_uint3(a.x | b.x, a.y | b.y, a.z | b.z);
}
__device__ inline bool operator==(const uint3 a, const uint3 b){
    return a.x == b.x && a.y == b.y && a.z == b.z;
}
__device__ inline bool operator!=(const uint3 a, const uint3 b){
    return !(a==b);
}

__device__ inline bool operator==(const int2 a, const int2 b){
    return a.x == b.x && a.y == b.y;
}

__device__ inline bool operator==(float4 a, float4 b)
{
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

inline __host__ __device__ float4 make_float4(float x, float3 a)
{
    return make_float4(x, a.x, a.y, a.z);
}

__device__ inline float3 floor(float3 v){
    return make_float3(floor(v.x), floor(v.y), floor(v.z));
}
__device__ inline float3 ceil(float3 v){
    return make_float3(ceil(v.x), ceil(v.y), ceil(v.z));
}

__device__ inline bool isWithinBounds(const float3 coord, const float3 minCorner, const float3 maxCorner){
    return  coord.x >= minCorner.x && coord.x < maxCorner.x &&
            coord.y >= minCorner.y && coord.y < maxCorner.y &&
            coord.z >= minCorner.z && coord.z < maxCorner.z;
}

__device__ inline bool isWithinVolumeBounds(const int3 gridCoord, const int3 voxels_per_side){
    return  gridCoord.x >= 0 && gridCoord.x < voxels_per_side.x &&
            gridCoord.y >= 0 && gridCoord.y < voxels_per_side.y &&
            gridCoord.z >= 0 && gridCoord.z < voxels_per_side.z;
}

__device__ inline bool isWithinVolumeBoundsWithLerp(const int3 gridCoord, const int3 voxels_per_side){
    return  gridCoord.x >= 0 && gridCoord.x+1 < voxels_per_side.x &&
            gridCoord.y >= 0 && gridCoord.y+1 < voxels_per_side.y &&
            gridCoord.z >= 0 && gridCoord.z+1 < voxels_per_side.z;
}

__device__ inline uint bitfieldExtract(uint value, uint offset, uint bits){
    return (value >> offset) & (((1<<bits))-1);
}
__device__ inline uint bitfieldInsert(uint base, uint insert, uint offset, uint bits){
    uint mask = (~(0xffffffff << bits)) << offset;
    mask = ~mask;
    base &= mask;
    return base | (insert << offset);
}

__device__ inline int3 unpackivec3(int k){
    int3 c;
    c.x = bitfieldExtract(uint(k),  0u, 10u);
    c.y = bitfieldExtract(uint(k), 10u, 10u);
    c.z = bitfieldExtract(uint(k), 20u, 10u);
    return c;
}
__device__ inline uint3 unpackivec3(uint k){
    uint3 c;
    c.x = bitfieldExtract(k,  0u, 10u);
    c.y = bitfieldExtract(k, 10u, 10u);
    c.z = bitfieldExtract(k, 20u, 10u);
    return c;
}

__device__ inline int packivec3(int3 c){
    int k = 0;
    k = bitfieldInsert(k, c.x, 0, 10);
    k = bitfieldInsert(k, c.y, 10, 10);
    k = bitfieldInsert(k, c.z, 20, 10);
    return k;
}

struct Sin{
    __device__ inline float operator()(float f) const {
        const float PI_OVER_TWO = 1.5707963f;
        return sin(clamp(f, -PI_OVER_TWO, PI_OVER_TWO));
    }
    __device__ inline float d(float f) const {
        return sqrtf(1.0f - f*f);
    }
    __device__ inline __half2 operator()(__half2 f) const {
        const __half2 PI_OVER_TWO = __float2half2_rn(1.570f);
        return h2sin(__hmin2(__hmax2(f, -PI_OVER_TWO), PI_OVER_TWO));
    }
    __device__ inline __half2 d(__half2 f) const {
        return h2sqrt(__float2half2_rn(1.0f) - f*f);
    }
};

struct Tanh {
    __device__ inline float operator()(float f) const {
        return tanhf(f);
    }
    __device__ inline float d(float f) const {
        return 1.0f - f*f;
    }
    __device__ inline __half2 operator()(__half2 f) const {
        const __half2 delta = __float2half2_rn(10.0);
        const __half2 big = __hge2(f, delta);
        const __half2 small = __hle2(f, -delta);
        const __half2 e = h2exp(f);
        const __half2 inv_e = h2rcp(e);

        const __half2 ch = e + inv_e;
        const __half2 sh = e - inv_e;

        __half2 res = sh / ch;
        const __half2 s = big - small;
        if(big.x || small.x) res.x = s.x;
        if(big.y || small.y) res.y = s.y;
        return res;
    }
    __device__ inline __half2 d(__half2 f) const {
        return __float2half2_rn(1.0f) - f*f;
    }
};

struct Sigmoid{
    __device__ inline float operator()(float f) const {
        const bool big = f >= 10.0f;
        const float e = expf(f);
        float res = e / (1.0f + e);
        if(big) res = 1.0f;
        return res;
    }
    __device__ inline float d(float f) const {
        return f * (1.0f - f);
    }

    __device__ inline __half2 operator()(__half2 f) const {
        const __half2 delta = __float2half2_rn(10.0);
        const __half2 big = __hge2(f, delta);
        const __half2 e = h2exp(f);

        __half2 res = e * h2rcp(__float2half2_rn(1.0f) + e);

        if(big.x) res.x = __float2half(1.0f);
        if(big.y) res.y = __float2half(1.0f);
        return res;
    }
    __device__ inline __half2 d(__half2 f) const {
        return f * (__float2half2_rn(1.0f) - f);
    }
};

struct LeakyReLU {
    __device__ inline float operator()(float f) const {
        return max(f, 0.0f) + min(f, 0.0f) * 0.05f;
    }
    __device__ inline float d(float f) const {
        return f > 0.0f ? 1.0f : 0.05f;
    }
    __device__ inline __half2 operator()(__half2 f) const {
        return __hmax2(f, __float2half2_rn(0.0f)) + __hmin2(f, __float2half2_rn(0.0f)) * __float2half2_rn(0.05f);
    }
    __device__ inline __half2 d(__half2 f) const {
        return __hgt2(f,__float2half2_rn(0.0f)) + __hlt2(f,__float2half2_rn(0.0f)) * __float2half2_rn(0.05f);
    }
};

struct ReLU {
    __device__ inline float operator()(float f) const {
        return max(f, 0.0f);
    }
    __device__ inline float d(float f) const {
        return f > 0.0f ? 1.0f : 0.0f;
    }
    __device__ inline __half2 operator()(__half2 f) const {
        return __hmax2(f, __float2half2_rn(0.0f));
    }
    __device__ inline __half2 d(__half2 f) const {
        return __hgt2(f,__float2half2_rn(0.0f));
    }
};

struct Identity {
    __device__ inline __half operator()(__half f) const {
        return f;
    }
    __device__ inline __half d(__half f) const {
        return __float2half(1.0f);
    }
    __device__ inline float d(float f) const {
        return 1.0f;
    }
    __device__ inline __half2 operator()(__half2 f) const {
        return f;
    }
    __device__ inline __half2 d(__half2 f) const {
        return make_half2(__float2half(1.0f), __float2half(1.0f));
    }
};

__device__ inline __half2 warpReduce(__half2 value, uint mask){
    value += __shfl_xor_sync(mask, value,  1, 32);
    value += __shfl_xor_sync(mask, value,  2, 32);
    value += __shfl_xor_sync(mask, value,  4, 32);
    value += __shfl_xor_sync(mask, value,  8, 32);
    value += __shfl_xor_sync(mask, value, 16, 32);
    return value;
}

__device__ inline Half4 warpReduce(Half4 value, uint mask){
    value.xy = warpReduce(value.xy, mask);
    value.zw = warpReduce(value.zw, mask);
    return value;
}
__device__ inline float warpReduce(float value, uint mask){
    value += __shfl_xor_sync(mask, value,  1, 32);
    value += __shfl_xor_sync(mask, value,  2, 32);
    value += __shfl_xor_sync(mask, value,  4, 32);
    value += __shfl_xor_sync(mask, value,  8, 32);
    value += __shfl_xor_sync(mask, value, 16, 32);
    return value;
}
__device__ inline int warpReduce(int value, uint mask){
    value += __shfl_xor_sync(mask, value,  1, 32);
    value += __shfl_xor_sync(mask, value,  2, 32);
    value += __shfl_xor_sync(mask, value,  4, 32);
    value += __shfl_xor_sync(mask, value,  8, 32);
    value += __shfl_xor_sync(mask, value, 16, 32);
    return value;
}
__device__ inline int4 warpReduce(int4 value, uint mask){
    value.x = warpReduce(value.x, mask);
    value.y = warpReduce(value.y, mask);
    value.z = warpReduce(value.z, mask);
    value.w = warpReduce(value.w, mask);
    return value;
}

__device__ inline bool checkMask(const uint64_t mask, const int3 local_coords){
    const int n = wind3D(local_coords, 4);
    return (mask & (1ULL << n)) != 0;
}
__device__ inline bool checkMask(const uint64_t mask, const uint3 local_coords){
    const uint n = wind3D(local_coords, 4u);
    return (mask & (1ULL << n)) != 0;
}
__device__ inline bool checkMask(const uint64_t mask, const uint n){
    return (mask & (1ULL << n)) != 0;
}
// return the new value
__device__ inline uint64_t setMask(uint64_t* ptr, const int n, const bool b){
    if(b){
        const uint64_t mask = 1ULL << n;
        return atomicOr((unsigned long long *)ptr, mask) | mask;
    }else{
        const uint64_t mask = ~(1ULL << n);
        return atomicAnd((unsigned long long *)ptr, mask) & mask;
    }
}

__device__ inline __half2 subgroupClusteredAdd(__half2 value, int width){
    const uint mask = 0xFFFFFFFF;
    #pragma unroll
    for(int i=1; i<width; i*=2){
        value += __shfl_xor_sync(mask, value,  i, 32);
    }
    return value;
}

__device__ inline Half4 subgroupClusteredAdd(Half4 value, int width){
    return Half4(subgroupClusteredAdd(value.xy, width),
                 subgroupClusteredAdd(value.zw, width));
}

#endif //MYPROJECT_COMMON_CUH
