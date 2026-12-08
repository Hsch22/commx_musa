// MUSA-CommX Engine A: Intra-Node 8-GPU 14-Link MT2 Full-Mesh Fused MP31 Kernels (Pull_V2 + Legacy v1).
//
// Pull_V2 design:
//   - Official mcclLsaBarrierSession<mcclCoopCta> (~2.3 us vs 5.8 us custom flag barrier)
//   - Low-register streaming peer pull loop (#pragma unroll 1, zero uint4[8] register bloat)
//   - 112-128 CTAs (~2 CTAs/MP saturating all 60 MPs on MTT S5000 / MP31)
//   - 64-bank SMEM row cache for fused ResidualAdd + RMSNorm + __stcs streaming remote stores
#pragma once

#include "runtime/commx_common.h"

struct Mt2PeerPtrs {
    void* ptr[COMMX_MAX_LOCAL_GPUS];
};

struct Mt2BarrierFlags {
    uint32_t* flags[COMMX_MAX_LOCAL_GPUS];
};

// Legacy v1 per-CTA barrier (preserved for backward-compatible v1 comparison / fallback)
__device__ __forceinline__ void mt2_cta_barrier(
    const Mt2BarrierFlags& bf,
    int local_rank,
    int local_world,
    uint32_t epoch
) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x < local_world) {
        int peer = threadIdx.x;
        volatile uint32_t* remote_slot =
            (volatile uint32_t*)(bf.flags[peer] + (int64_t)blockIdx.x * COMMX_MAX_LOCAL_GPUS + local_rank);
        *remote_slot = epoch;
        volatile uint32_t* local_slot =
            (volatile uint32_t*)(bf.flags[local_rank] + (int64_t)blockIdx.x * COMMX_MAX_LOCAL_GPUS + peer);
        while (*local_slot < epoch) {}
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
    __syncthreads();
}

// Kernel A1-v2 (Pull_V2): Fused MT2 ReduceScatter + BF16 GradAccum (default 128 CTAs)
__global__ void fused_mt2_reducescatter_bf16_accum_v2_kernel(
    mcclDevComm dev_comm,
    Mt2PeerPtrs src_peers,
    __mt_bfloat16* __restrict__ grad_accum,
    int64_t shard_elems,
    int local_rank,
    int local_world,
    int accum_overwrite
) {
    mcclLsaBarrierSession<mcclCoopCta> bar(mcclCoopCta(), dev_comm, mcclTeamTagLsa(), blockIdx.x);
    bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);

    const int64_t my_base = (int64_t)local_rank * shard_elems;
    const int64_t N8 = shard_elems >> 3;
    const int64_t chunk = (N8 + (int64_t)gridDim.x - 1) / (int64_t)gridDim.x;
    const int64_t beg = (int64_t)blockIdx.x * chunk;
    const int64_t end = (beg + chunk < N8) ? (beg + chunk) : N8;
    const int p0 = (local_rank + (int)blockIdx.x) % local_world;

    for (int64_t i = beg + threadIdx.x; i < end; i += blockDim.x) {
        const int64_t off = i << 3;
        const int64_t src_off = my_base + off;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

        if (!accum_overwrite) {
            uint4 pv = *reinterpret_cast<const uint4*>(grad_accum + off);
            const __mt_bfloat16* pb = reinterpret_cast<const __mt_bfloat16*>(&pv);
            a0 = __bfloat162float(pb[0]); a1 = __bfloat162float(pb[1]);
            a2 = __bfloat162float(pb[2]); a3 = __bfloat162float(pb[3]);
            a4 = __bfloat162float(pb[4]); a5 = __bfloat162float(pb[5]);
            a6 = __bfloat162float(pb[6]); a7 = __bfloat162float(pb[7]);
        }

        #pragma unroll 1
        for (int step = 0; step < local_world; ++step) {
            int p = (p0 + step) % local_world;
            const __mt_bfloat16* sp = reinterpret_cast<const __mt_bfloat16*>(src_peers.ptr[p]) + src_off;
            uint4 xv = *reinterpret_cast<const uint4*>(sp);
            const __mt_bfloat16* xb = reinterpret_cast<const __mt_bfloat16*>(&xv);
            a0 += __bfloat162float(xb[0]); a1 += __bfloat162float(xb[1]);
            a2 += __bfloat162float(xb[2]); a3 += __bfloat162float(xb[3]);
            a4 += __bfloat162float(xb[4]); a5 += __bfloat162float(xb[5]);
            a6 += __bfloat162float(xb[6]); a7 += __bfloat162float(xb[7]);
        }

        uint4 ov;
        __mt_bfloat16* ob = reinterpret_cast<__mt_bfloat16*>(&ov);
        ob[0] = __float2bfloat16(a0); ob[1] = __float2bfloat16(a1);
        ob[2] = __float2bfloat16(a2); ob[3] = __float2bfloat16(a3);
        ob[4] = __float2bfloat16(a4); ob[5] = __float2bfloat16(a5);
        ob[6] = __float2bfloat16(a6); ob[7] = __float2bfloat16(a7);
        *reinterpret_cast<uint4*>(grad_accum + off) = ov;
    }

    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (N8 << 3) + tid; i < shard_elems; i += stride) {
        float acc = accum_overwrite ? 0.f : __bfloat162float(grad_accum[i]);
        for (int step = 0; step < local_world; ++step) {
            int p = (p0 + step) % local_world;
            const __mt_bfloat16* base_p = reinterpret_cast<const __mt_bfloat16*>(src_peers.ptr[p]) + my_base;
            acc += __bfloat162float(base_p[i]);
        }
        grad_accum[i] = __float2bfloat16(acc);
    }

    bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);
}

// Kernel A2-v2: Fused FP32->BF16 Cast + MT2 Full-Mesh Push AllGather (default 112 CTAs + __stcs)
__global__ void fused_mt2_allgather_fp32_to_bf16_v2_kernel(
    mcclDevComm dev_comm,
    const float* __restrict__ local_fp32_shard,
    Mt2PeerPtrs dst_peers,
    int64_t shard_elems,
    int local_rank,
    int local_world
) {
    mcclLsaBarrierSession<mcclCoopCta> bar(mcclCoopCta(), dev_comm, mcclTeamTagLsa(), blockIdx.x);
    bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);

    const int64_t my_base = (int64_t)local_rank * shard_elems;
    const int64_t N8 = shard_elems >> 3;
    const int64_t chunk = (N8 + (int64_t)gridDim.x - 1) / (int64_t)gridDim.x;
    const int64_t beg = (int64_t)blockIdx.x * chunk;
    const int64_t end = (beg + chunk < N8) ? (beg + chunk) : N8;
    const int p0 = (local_rank + (int)blockIdx.x) % local_world;

    for (int64_t i = beg + threadIdx.x; i < end; i += blockDim.x) {
        const int64_t off = i << 3;
        float4 f0 = *reinterpret_cast<const float4*>(local_fp32_shard + off);
        float4 f1 = *reinterpret_cast<const float4*>(local_fp32_shard + off + 4);
        int4 ov;
        __mt_bfloat16* ob = reinterpret_cast<__mt_bfloat16*>(&ov);
        ob[0] = __float2bfloat16(f0.x); ob[1] = __float2bfloat16(f0.y);
        ob[2] = __float2bfloat16(f0.z); ob[3] = __float2bfloat16(f0.w);
        ob[4] = __float2bfloat16(f1.x); ob[5] = __float2bfloat16(f1.y);
        ob[6] = __float2bfloat16(f1.z); ob[7] = __float2bfloat16(f1.w);

        #pragma unroll 1
        for (int step = 0; step < local_world; ++step) {
            int p = (p0 + step) % local_world;
            __mt_bfloat16* dst_p = reinterpret_cast<__mt_bfloat16*>(dst_peers.ptr[p]) + my_base + off;
            if (p == local_rank) {
                *reinterpret_cast<int4*>(dst_p) = ov;
            } else {
                __stcs(reinterpret_cast<int4*>(dst_p), ov);
            }
        }
    }

    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (N8 << 3) + tid; i < shard_elems; i += stride) {
        __mt_bfloat16 b = __float2bfloat16(local_fp32_shard[i]);
        for (int step = 0; step < local_world; ++step) {
            int p = (p0 + step) % local_world;
            __mt_bfloat16* dst_p = reinterpret_cast<__mt_bfloat16*>(dst_peers.ptr[p]) + my_base;
            dst_p[i] = b;
        }
    }

    bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);
}

// Kernel A3-v2 (Pull_V2 Flagship TP/SP): Fused MT2 AllReduce/ReduceScatter + ResidualAdd + SMEM RMSNorm
__global__ void fused_mt2_allreduce_residual_rmsnorm_v2_kernel(
    mcclDevComm dev_comm,
    Mt2PeerPtrs partial_peers,
    const __mt_bfloat16* __restrict__ residual_in,
    const __mt_bfloat16* __restrict__ gamma,
    Mt2PeerPtrs res_out_peers,
    Mt2PeerPtrs norm_out_peers,
    int64_t M,
    int64_t D,
    float eps,
    int local_rank,
    int local_world,
    int sp_sharded_out,
    int use_smem
) {
    mcclLsaBarrierSession<mcclCoopCta> bar(mcclCoopCta(), dev_comm, mcclTeamTagLsa(), blockIdx.x);
    bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);

    extern __shared__ __mt_bfloat16 smem_row[];
    __shared__ float warp_sq[8];
    __shared__ float inv_rms_shared;

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    const int64_t D8 = D >> 3;
    const float inv_D = 1.0f / (float)D;
    const int p0 = (local_rank + (int)blockIdx.x) % local_world;

    const int64_t row_start = (M * (int64_t)local_rank) / (int64_t)local_world;
    const int64_t row_end   = (M * (int64_t)(local_rank + 1)) / (int64_t)local_world;

    __mt_bfloat16* local_res_out  = reinterpret_cast<__mt_bfloat16*>(res_out_peers.ptr[local_rank]);
    __mt_bfloat16* local_norm_out = reinterpret_cast<__mt_bfloat16*>(norm_out_peers.ptr[local_rank]);

    for (int64_t row = row_start + (int64_t)blockIdx.x; row < row_end; row += (int64_t)gridDim.x) {
        const int64_t in_row_off  = row * D;
        const int64_t out_row_off = sp_sharded_out ? ((row - row_start) * D) : in_row_off;
        float sq_sum = 0.0f;

        for (int64_t c8 = threadIdx.x; c8 < D8; c8 += blockDim.x) {
            const int64_t col = c8 << 3;
            const int64_t in_off = in_row_off + col;
            const int64_t out_off = out_row_off + col;

            uint4 rv = *reinterpret_cast<const uint4*>(residual_in + out_off);
            const __mt_bfloat16* rb = reinterpret_cast<const __mt_bfloat16*>(&rv);
            float a0 = __bfloat162float(rb[0]), a1 = __bfloat162float(rb[1]);
            float a2 = __bfloat162float(rb[2]), a3 = __bfloat162float(rb[3]);
            float a4 = __bfloat162float(rb[4]), a5 = __bfloat162float(rb[5]);
            float a6 = __bfloat162float(rb[6]), a7 = __bfloat162float(rb[7]);

            #pragma unroll 1
            for (int step = 0; step < local_world; ++step) {
                int p = (p0 + step) % local_world;
                const __mt_bfloat16* xp = reinterpret_cast<const __mt_bfloat16*>(partial_peers.ptr[p]) + in_off;
                uint4 xv = *reinterpret_cast<const uint4*>(xp);
                const __mt_bfloat16* xb = reinterpret_cast<const __mt_bfloat16*>(&xv);
                a0 += __bfloat162float(xb[0]); a1 += __bfloat162float(xb[1]);
                a2 += __bfloat162float(xb[2]); a3 += __bfloat162float(xb[3]);
                a4 += __bfloat162float(xb[4]); a5 += __bfloat162float(xb[5]);
                a6 += __bfloat162float(xb[6]); a7 += __bfloat162float(xb[7]);
            }

            uint4 ov;
            __mt_bfloat16* ob = reinterpret_cast<__mt_bfloat16*>(&ov);
            ob[0] = __float2bfloat16(a0); ob[1] = __float2bfloat16(a1);
            ob[2] = __float2bfloat16(a2); ob[3] = __float2bfloat16(a3);
            ob[4] = __float2bfloat16(a4); ob[5] = __float2bfloat16(a5);
            ob[6] = __float2bfloat16(a6); ob[7] = __float2bfloat16(a7);

            if (use_smem) {
                *reinterpret_cast<uint4*>(smem_row + col) = ov;
            }
            if (sp_sharded_out) {
                *reinterpret_cast<uint4*>(local_res_out + out_off) = ov;
            } else {
                #pragma unroll 1
                for (int step = 0; step < local_world; ++step) {
                    int p = (p0 + step) % local_world;
                    __mt_bfloat16* dp = reinterpret_cast<__mt_bfloat16*>(res_out_peers.ptr[p]) + out_off;
                    *reinterpret_cast<uint4*>(dp) = ov;
                }
            }

            float r0 = __bfloat162float(ob[0]), r1 = __bfloat162float(ob[1]);
            float r2 = __bfloat162float(ob[2]), r3 = __bfloat162float(ob[3]);
            float r4 = __bfloat162float(ob[4]), r5 = __bfloat162float(ob[5]);
            float r6 = __bfloat162float(ob[6]), r7 = __bfloat162float(ob[7]);
            sq_sum += r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4 + r5*r5 + r6*r6 + r7*r7;
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, offset);
        }
        if (lane == 0) warp_sq[warp_id] = sq_sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < num_warps; ++w) tot += warp_sq[w];
            inv_rms_shared = rsqrtf(tot * inv_D + eps);
        }
        __syncthreads();
        const float inv_rms = inv_rms_shared;

        for (int64_t c8 = threadIdx.x; c8 < D8; c8 += blockDim.x) {
            const int64_t col = c8 << 3;
            const int64_t out_off = out_row_off + col;
            uint4 rv = use_smem
                ? *reinterpret_cast<const uint4*>(smem_row + col)
                : *reinterpret_cast<const uint4*>(local_res_out + out_off);
            uint4 gv = *reinterpret_cast<const uint4*>(gamma + col);
            const __mt_bfloat16* rb = reinterpret_cast<const __mt_bfloat16*>(&rv);
            const __mt_bfloat16* gb = reinterpret_cast<const __mt_bfloat16*>(&gv);

            uint4 nv;
            __mt_bfloat16* nb = reinterpret_cast<__mt_bfloat16*>(&nv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                nb[k] = __float2bfloat16(__bfloat162float(rb[k]) * inv_rms * __bfloat162float(gb[k]));
            }

            if (sp_sharded_out) {
                *reinterpret_cast<uint4*>(local_norm_out + out_off) = nv;
            } else {
                #pragma unroll 1
                for (int step = 0; step < local_world; ++step) {
                    int p = (p0 + step) % local_world;
                    __mt_bfloat16* np = reinterpret_cast<__mt_bfloat16*>(norm_out_peers.ptr[p]) + out_off;
                    *reinterpret_cast<uint4*>(np) = nv;
                }
            }
        }
        __syncthreads();
    }

    bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);
}

// Legacy v1 kernels (preserved for ABI backward-compatibility & v1-vs-v2 regression comparisons)
__global__ void fused_mt2_reducescatter_bf16_accum_kernel(
    Mt2PeerPtrs src_peers, Mt2BarrierFlags bar_flags, __mt_bfloat16* __restrict__ grad_accum,
    int64_t shard_elems, int local_rank, int local_world, int accum_overwrite,
    uint32_t epoch_in, uint32_t epoch_out
) {
    mt2_cta_barrier(bar_flags, local_rank, local_world, epoch_in);
    const int64_t my_base = (int64_t)local_rank * shard_elems;
    const int64_t N8 = shard_elems >> 3;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int p0 = (local_rank + (int)blockIdx.x) % local_world;
    for (int64_t i = tid; i < N8; i += stride) {
        const int64_t off = i << 3;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        if (!accum_overwrite) {
            uint4 pv = *reinterpret_cast<const uint4*>(grad_accum + off);
            const __mt_bfloat16* pb = reinterpret_cast<const __mt_bfloat16*>(&pv);
            a0 = __bfloat162float(pb[0]); a1 = __bfloat162float(pb[1]); a2 = __bfloat162float(pb[2]); a3 = __bfloat162float(pb[3]);
            a4 = __bfloat162float(pb[4]); a5 = __bfloat162float(pb[5]); a6 = __bfloat162float(pb[6]); a7 = __bfloat162float(pb[7]);
        }
        #pragma unroll 1
        for (int step = 0; step < local_world; ++step) {
            int p = (p0 + step) % local_world;
            uint4 xv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __mt_bfloat16*>(src_peers.ptr[p]) + my_base + off);
            const __mt_bfloat16* b = reinterpret_cast<const __mt_bfloat16*>(&xv);
            a0 += __bfloat162float(b[0]); a1 += __bfloat162float(b[1]); a2 += __bfloat162float(b[2]); a3 += __bfloat162float(b[3]);
            a4 += __bfloat162float(b[4]); a5 += __bfloat162float(b[5]); a6 += __bfloat162float(b[6]); a7 += __bfloat162float(b[7]);
        }
        uint4 ov; __mt_bfloat16* ob = reinterpret_cast<__mt_bfloat16*>(&ov);
        ob[0] = __float2bfloat16(a0); ob[1] = __float2bfloat16(a1); ob[2] = __float2bfloat16(a2); ob[3] = __float2bfloat16(a3);
        ob[4] = __float2bfloat16(a4); ob[5] = __float2bfloat16(a5); ob[6] = __float2bfloat16(a6); ob[7] = __float2bfloat16(a7);
        *reinterpret_cast<uint4*>(grad_accum + off) = ov;
    }
    mt2_cta_barrier(bar_flags, local_rank, local_world, epoch_out);
}

__global__ void fused_mt2_allgather_fp32_to_bf16_kernel(
    const float* __restrict__ local_fp32_shard, Mt2PeerPtrs dst_peers, Mt2BarrierFlags bar_flags,
    int64_t shard_elems, int local_rank, int local_world, uint32_t epoch_in, uint32_t epoch_out
) {
    mt2_cta_barrier(bar_flags, local_rank, local_world, epoch_in);
    const int64_t my_base = (int64_t)local_rank * shard_elems;
    const int64_t N8 = shard_elems >> 3;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int p0 = (local_rank + (int)blockIdx.x) % local_world;
    for (int64_t i = tid; i < N8; i += stride) {
        const int64_t off = i << 3;
        float4 f0 = *reinterpret_cast<const float4*>(local_fp32_shard + off);
        float4 f1 = *reinterpret_cast<const float4*>(local_fp32_shard + off + 4);
        uint4 ov; __mt_bfloat16* ob = reinterpret_cast<__mt_bfloat16*>(&ov);
        ob[0] = __float2bfloat16(f0.x); ob[1] = __float2bfloat16(f0.y); ob[2] = __float2bfloat16(f0.z); ob[3] = __float2bfloat16(f0.w);
        ob[4] = __float2bfloat16(f1.x); ob[5] = __float2bfloat16(f1.y); ob[6] = __float2bfloat16(f1.z); ob[7] = __float2bfloat16(f1.w);
        for (int step = 0; step < local_world; ++step) {
            int p = (p0 + step) % local_world;
            *reinterpret_cast<uint4*>(reinterpret_cast<__mt_bfloat16*>(dst_peers.ptr[p]) + my_base + off) = ov;
        }
    }
    mt2_cta_barrier(bar_flags, local_rank, local_world, epoch_out);
}

__global__ void fused_mt2_allreduce_residual_rmsnorm_kernel(
    Mt2PeerPtrs partial_peers, Mt2BarrierFlags bar_flags,
    const __mt_bfloat16* __restrict__ residual_in, const __mt_bfloat16* __restrict__ gamma,
    Mt2PeerPtrs res_out_peers, Mt2PeerPtrs norm_out_peers,
    int64_t M, int64_t D, float eps, int local_rank, int local_world,
    int sp_sharded_out, int use_smem, uint32_t epoch_in, uint32_t epoch_out
) {
    mt2_cta_barrier(bar_flags, local_rank, local_world, epoch_in);
    extern __shared__ __mt_bfloat16 smem_row[];
    __shared__ float warp_sq[8];
    __shared__ float inv_rms_shared;
    const int lane = threadIdx.x & 31, warp_id = threadIdx.x >> 5, num_warps = blockDim.x >> 5;
    const int64_t D8 = D >> 3;
    const float inv_D = 1.0f / (float)D;
    const int p0 = (local_rank + (int)blockIdx.x) % local_world;
    const int64_t row_start = (M * (int64_t)local_rank) / (int64_t)local_world;
    const int64_t row_end   = (M * (int64_t)(local_rank + 1)) / (int64_t)local_world;
    __mt_bfloat16* local_res_out  = reinterpret_cast<__mt_bfloat16*>(res_out_peers.ptr[local_rank]);
    __mt_bfloat16* local_norm_out = reinterpret_cast<__mt_bfloat16*>(norm_out_peers.ptr[local_rank]);
    for (int64_t row = row_start + (int64_t)blockIdx.x; row < row_end; row += (int64_t)gridDim.x) {
        const int64_t in_row_off = row * D;
        const int64_t out_row_off = sp_sharded_out ? ((row - row_start) * D) : in_row_off;
        float sq_sum = 0.0f;
        for (int64_t c8 = threadIdx.x; c8 < D8; c8 += blockDim.x) {
            const int64_t col = c8 << 3, in_off = in_row_off + col, out_off = out_row_off + col;
            uint4 rv = *reinterpret_cast<const uint4*>(residual_in + out_off);
            const __mt_bfloat16* rb = reinterpret_cast<const __mt_bfloat16*>(&rv);
            float a0 = __bfloat162float(rb[0]), a1 = __bfloat162float(rb[1]), a2 = __bfloat162float(rb[2]), a3 = __bfloat162float(rb[3]);
            float a4 = __bfloat162float(rb[4]), a5 = __bfloat162float(rb[5]), a6 = __bfloat162float(rb[6]), a7 = __bfloat162float(rb[7]);
            #pragma unroll 1
            for (int step = 0; step < local_world; ++step) {
                int p = (p0 + step) % local_world;
                uint4 xv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __mt_bfloat16*>(partial_peers.ptr[p]) + in_off);
                const __mt_bfloat16* xb = reinterpret_cast<const __mt_bfloat16*>(&xv);
                a0 += __bfloat162float(xb[0]); a1 += __bfloat162float(xb[1]); a2 += __bfloat162float(xb[2]); a3 += __bfloat162float(xb[3]);
                a4 += __bfloat162float(xb[4]); a5 += __bfloat162float(xb[5]); a6 += __bfloat162float(xb[6]); a7 += __bfloat162float(xb[7]);
            }
            uint4 ov; __mt_bfloat16* ob = reinterpret_cast<__mt_bfloat16*>(&ov);
            ob[0] = __float2bfloat16(a0); ob[1] = __float2bfloat16(a1); ob[2] = __float2bfloat16(a2); ob[3] = __float2bfloat16(a3);
            ob[4] = __float2bfloat16(a4); ob[5] = __float2bfloat16(a5); ob[6] = __float2bfloat16(a6); ob[7] = __float2bfloat16(a7);
            if (use_smem) *reinterpret_cast<uint4*>(smem_row + col) = ov;
            if (sp_sharded_out) *reinterpret_cast<uint4*>(local_res_out + out_off) = ov;
            else for (int step = 0; step < local_world; ++step) {
                int p = (p0 + step) % local_world;
                *reinterpret_cast<uint4*>(reinterpret_cast<__mt_bfloat16*>(res_out_peers.ptr[p]) + out_off) = ov;
            }
            float r0 = __bfloat162float(ob[0]), r1 = __bfloat162float(ob[1]), r2 = __bfloat162float(ob[2]), r3 = __bfloat162float(ob[3]);
            float r4 = __bfloat162float(ob[4]), r5 = __bfloat162float(ob[5]), r6 = __bfloat162float(ob[6]), r7 = __bfloat162float(ob[7]);
            sq_sum += r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4 + r5*r5 + r6*r6 + r7*r7;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, offset);
        if (lane == 0) warp_sq[warp_id] = sq_sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < num_warps; ++w) tot += warp_sq[w];
            inv_rms_shared = rsqrtf(tot * inv_D + eps);
        }
        __syncthreads();
        const float inv_rms = inv_rms_shared;
        for (int64_t c8 = threadIdx.x; c8 < D8; c8 += blockDim.x) {
            const int64_t col = c8 << 3, out_off = out_row_off + col;
            uint4 rv = use_smem ? *reinterpret_cast<const uint4*>(smem_row + col)
                                : *reinterpret_cast<const uint4*>(local_res_out + out_off);
            uint4 gv = *reinterpret_cast<const uint4*>(gamma + col);
            const __mt_bfloat16* rb = reinterpret_cast<const __mt_bfloat16*>(&rv);
            const __mt_bfloat16* gb = reinterpret_cast<const __mt_bfloat16*>(&gv);
            uint4 nv; __mt_bfloat16* nb = reinterpret_cast<__mt_bfloat16*>(&nv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) nb[k] = __float2bfloat16(__bfloat162float(rb[k]) * inv_rms * __bfloat162float(gb[k]));
            if (sp_sharded_out) *reinterpret_cast<uint4*>(local_norm_out + out_off) = nv;
            else for (int step = 0; step < local_world; ++step) {
                int p = (p0 + step) % local_world;
                *reinterpret_cast<uint4*>(reinterpret_cast<__mt_bfloat16*>(norm_out_peers.ptr[p]) + out_off) = nv;
            }
        }
        __syncthreads();
    }
    mt2_cta_barrier(bar_flags, local_rank, local_world, epoch_out);
}

extern "C" {

int commx_launch_mt2_reducescatter_bf16_accum_v2(
    void* handle, const uint64_t* peer_src_ptrs, void* grad_accum,
    int64_t shard_elems, int local_rank, int local_world, int accum_overwrite,
    int num_ctas, void* stream
) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !h->has_intra_dev) return -99;
    if (local_world <= 0 || local_world > COMMX_MAX_LOCAL_GPUS) return -2;
    if (num_ctas <= 0) num_ctas = 128;
    if (num_ctas > h->intra_barrier_count) num_ctas = h->intra_barrier_count;
    Mt2PeerPtrs sp{};
    for (int i = 0; i < local_world; ++i) sp.ptr[i] = (void*)(uintptr_t)peer_src_ptrs[i];
    fused_mt2_reducescatter_bf16_accum_v2_kernel<<<num_ctas, 256, 0, (musaStream_t)stream>>>(
        h->intra_dev_comm, sp, (__mt_bfloat16*)grad_accum, shard_elems, local_rank, local_world, accum_overwrite
    );
    return (musaGetLastError() == musaSuccess) ? 0 : -1;
}

int commx_launch_mt2_allgather_fp32_to_bf16_v2(
    void* handle, const void* local_fp32_shard, const uint64_t* peer_dst_ptrs,
    int64_t shard_elems, int local_rank, int local_world, int num_ctas, void* stream
) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !h->has_intra_dev) return -99;
    if (local_world <= 0 || local_world > COMMX_MAX_LOCAL_GPUS) return -2;
    if (num_ctas <= 0) num_ctas = 112;
    if (num_ctas > h->intra_barrier_count) num_ctas = h->intra_barrier_count;
    Mt2PeerPtrs dp{};
    for (int i = 0; i < local_world; ++i) dp.ptr[i] = (void*)(uintptr_t)peer_dst_ptrs[i];
    fused_mt2_allgather_fp32_to_bf16_v2_kernel<<<num_ctas, 256, 0, (musaStream_t)stream>>>(
        h->intra_dev_comm, (const float*)local_fp32_shard, dp, shard_elems, local_rank, local_world
    );
    return (musaGetLastError() == musaSuccess) ? 0 : -1;
}

int commx_launch_mt2_allreduce_residual_rmsnorm_v2(
    void* handle, const uint64_t* peer_partial_ptrs, const void* residual_in, const void* gamma,
    const uint64_t* peer_res_out_ptrs, const uint64_t* peer_norm_out_ptrs,
    int64_t M, int64_t D, float eps, int local_rank, int local_world, int sp_sharded_out,
    int num_ctas, void* stream
) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !h->has_intra_dev) return -99;
    if (local_world <= 0 || local_world > COMMX_MAX_LOCAL_GPUS) return -2;
    if ((D & 7) != 0) return -3;
    if (num_ctas <= 0) num_ctas = sp_sharded_out ? 128 : 112;
    if (num_ctas > h->intra_barrier_count) num_ctas = h->intra_barrier_count;
    Mt2PeerPtrs pp{}, rp{}, np{};
    for (int i = 0; i < local_world; ++i) {
        pp.ptr[i] = (void*)(uintptr_t)peer_partial_ptrs[i];
        rp.ptr[i] = (void*)(uintptr_t)peer_res_out_ptrs[i];
        np.ptr[i] = (void*)(uintptr_t)peer_norm_out_ptrs[i];
    }
    int use_smem = (D <= 16384) ? 1 : 0;
    size_t smem_bytes = use_smem ? (size_t)D * sizeof(__mt_bfloat16) : 0;
    fused_mt2_allreduce_residual_rmsnorm_v2_kernel<<<num_ctas, 256, smem_bytes, (musaStream_t)stream>>>(
        h->intra_dev_comm, pp, (const __mt_bfloat16*)residual_in, (const __mt_bfloat16*)gamma,
        rp, np, M, D, eps, local_rank, local_world, sp_sharded_out, use_smem
    );
    return (musaGetLastError() == musaSuccess) ? 0 : -1;
}

int commx_launch_mt2_reducescatter_bf16_accum(
    const uint64_t* peer_src_ptrs, const uint64_t* peer_flag_ptrs, void* grad_accum,
    int64_t shard_elems, int local_rank, int local_world, int accum_overwrite,
    uint32_t epoch_in, uint32_t epoch_out, int num_ctas, void* stream
) {
    if (local_world <= 0 || local_world > COMMX_MAX_LOCAL_GPUS) return -2;
    if (num_ctas <= 0 || num_ctas > COMMX_MAX_BARRIER_CTAS) num_ctas = 14;
    Mt2PeerPtrs sp{}; Mt2BarrierFlags bf{};
    for (int i = 0; i < local_world; ++i) {
        sp.ptr[i] = (void*)(uintptr_t)peer_src_ptrs[i];
        bf.flags[i] = (uint32_t*)(uintptr_t)peer_flag_ptrs[i];
    }
    fused_mt2_reducescatter_bf16_accum_kernel<<<num_ctas, 256, 0, (musaStream_t)stream>>>(
        sp, bf, (__mt_bfloat16*)grad_accum, shard_elems, local_rank, local_world, accum_overwrite, epoch_in, epoch_out
    );
    return (musaGetLastError() == musaSuccess) ? 0 : -1;
}

int commx_launch_mt2_allgather_fp32_to_bf16(
    const void* local_fp32_shard, const uint64_t* peer_dst_ptrs, const uint64_t* peer_flag_ptrs,
    int64_t shard_elems, int local_rank, int local_world, uint32_t epoch_in, uint32_t epoch_out,
    int num_ctas, void* stream
) {
    if (local_world <= 0 || local_world > COMMX_MAX_LOCAL_GPUS) return -2;
    if (num_ctas <= 0 || num_ctas > COMMX_MAX_BARRIER_CTAS) num_ctas = 14;
    Mt2PeerPtrs dp{}; Mt2BarrierFlags bf{};
    for (int i = 0; i < local_world; ++i) {
        dp.ptr[i] = (void*)(uintptr_t)peer_dst_ptrs[i];
        bf.flags[i] = (uint32_t*)(uintptr_t)peer_flag_ptrs[i];
    }
    fused_mt2_allgather_fp32_to_bf16_kernel<<<num_ctas, 256, 0, (musaStream_t)stream>>>(
        (const float*)local_fp32_shard, dp, bf, shard_elems, local_rank, local_world, epoch_in, epoch_out
    );
    return (musaGetLastError() == musaSuccess) ? 0 : -1;
}

int commx_launch_mt2_allreduce_residual_rmsnorm(
    const uint64_t* peer_partial_ptrs, const uint64_t* peer_flag_ptrs,
    const void* residual_in, const void* gamma,
    const uint64_t* peer_res_out_ptrs, const uint64_t* peer_norm_out_ptrs,
    int64_t M, int64_t D, float eps, int local_rank, int local_world,
    int sp_sharded_out, uint32_t epoch_in, uint32_t epoch_out, int num_ctas, void* stream
) {
    if (local_world <= 0 || local_world > COMMX_MAX_LOCAL_GPUS) return -2;
    if ((D & 7) != 0) return -3;
    if (num_ctas <= 0 || num_ctas > 60) num_ctas = 56;
    Mt2PeerPtrs pp{}, rp{}, np{}; Mt2BarrierFlags bf{};
    for (int i = 0; i < local_world; ++i) {
        pp.ptr[i] = (void*)(uintptr_t)peer_partial_ptrs[i];
        rp.ptr[i] = (void*)(uintptr_t)peer_res_out_ptrs[i];
        np.ptr[i] = (void*)(uintptr_t)peer_norm_out_ptrs[i];
        bf.flags[i] = (uint32_t*)(uintptr_t)peer_flag_ptrs[i];
    }
    int use_smem = (D <= 16384) ? 1 : 0;
    size_t smem_bytes = use_smem ? (size_t)D * sizeof(__mt_bfloat16) : 0;
    fused_mt2_allreduce_residual_rmsnorm_kernel<<<num_ctas, 256, smem_bytes, (musaStream_t)stream>>>(
        pp, bf, (const __mt_bfloat16*)residual_in, (const __mt_bfloat16*)gamma,
        rp, np, M, D, eps, local_rank, local_world, sp_sharded_out, use_smem, epoch_in, epoch_out
    );
    return (musaGetLastError() == musaSuccess) ? 0 : -1;
}

}  // extern "C"
