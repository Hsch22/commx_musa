// MUSA-CommX Vectorized Local Helpers (64-bit int64_t indexing safe for >2 GiB ZeRO-3 buckets).
#pragma once

#include "runtime/commx_common.h"

__global__ void commx_fp32_to_bf16_kernel(const float* __restrict__ src, __mt_bfloat16* __restrict__ dst, int64_t N) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t N4 = N >> 2;
    for (int64_t i = idx; i < N4; i += stride) {
        float4 v = *reinterpret_cast<const float4*>(src + (i << 2));
        uint2 o;
        __mt_bfloat16* b = reinterpret_cast<__mt_bfloat16*>(&o);
        b[0] = __float2bfloat16(v.x); b[1] = __float2bfloat16(v.y);
        b[2] = __float2bfloat16(v.z); b[3] = __float2bfloat16(v.w);
        *reinterpret_cast<uint2*>(dst + (i << 2)) = o;
    }
    for (int64_t i = (N4 << 2) + idx; i < N; i += stride) dst[i] = __float2bfloat16(src[i]);
}

__global__ void commx_bf16_add_inplace_kernel(__mt_bfloat16* __restrict__ dst, const __mt_bfloat16* __restrict__ src, int64_t N) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t N8 = N >> 3;
    for (int64_t i = idx; i < N8; i += stride) {
        int64_t off = i << 3;
        uint4 dv = *reinterpret_cast<const uint4*>(dst + off);
        uint4 sv = *reinterpret_cast<const uint4*>(src + off);
        __mt_bfloat16* db = reinterpret_cast<__mt_bfloat16*>(&dv);
        const __mt_bfloat16* sb = reinterpret_cast<const __mt_bfloat16*>(&sv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) db[k] = __float2bfloat16(__bfloat162float(db[k]) + __bfloat162float(sb[k]));
        *reinterpret_cast<uint4*>(dst + off) = dv;
    }
    for (int64_t i = (N8 << 3) + idx; i < N; i += stride) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

__global__ void commx_f32_scale_copy_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t N, float scale) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t N4 = N >> 2;
    for (int64_t i = idx; i < N4; i += stride) {
        float4 v = *reinterpret_cast<const float4*>(src + (i << 2));
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *reinterpret_cast<float4*>(dst + (i << 2)) = v;
    }
    for (int64_t i = (N4 << 2) + idx; i < N; i += stride) dst[i] = src[i] * scale;
}

extern "C" {

void commx_launch_fp32_to_bf16_vec(const void* src, void* dst, int64_t N, void* stream) {
    if (N <= 0) return;
    commx_fp32_to_bf16_kernel<<<240, 256, 0, (musaStream_t)stream>>>(
        (const float*)src, (__mt_bfloat16*)dst, N
    );
}

void commx_launch_bf16_add_inplace_vec(void* dst, const void* src, int64_t N, void* stream) {
    if (N <= 0) return;
    commx_bf16_add_inplace_kernel<<<240, 256, 0, (musaStream_t)stream>>>(
        (__mt_bfloat16*)dst, (const __mt_bfloat16*)src, N
    );
}

void commx_launch_f32_scale_copy_vec(const void* src, void* dst, int64_t N, float scale, void* stream) {
    if (N <= 0) return;
    commx_f32_scale_copy_kernel<<<240, 256, 0, (musaStream_t)stream>>>(
        (const float*)src, (float*)dst, N, scale
    );
}

}  // extern "C"
