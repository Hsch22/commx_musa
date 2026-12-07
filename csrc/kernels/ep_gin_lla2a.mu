// MUSA-CommX Engine C-Device: Intra-Node Release-Acquire LLA2A & Multi-Node GDAKI GIN RDMA Kernels.
#pragma once

#include "runtime/commx_common.h"

// C1: Intra-node 8-GPU Ultra-Low-Latency All-to-All over MCCL LLA2A symmetric resource buffer.
// Works around MCCL 2.30.4pre's torn st.volatile.v4.u32 / ld.volatile.v4.u32 without __threadfence_system()
// using explicit Release-Acquire payload-before-epoch ordering for bit-exact sub-10 us LL A2A.
__global__ void commx_lla2a_alltoall_u64_kernel(
    mcclDevComm dev_comm,
    mcclLLA2AHandle lla2a_handle,
    const uint64_t* __restrict__ send_buf,  // [gridDim.x][local_world][u64_per_peer]
    uint64_t* __restrict__ recv_buf,        // [gridDim.x][local_world][u64_per_peer]
    int u64_per_peer,
    int reps
) {
    const int nRanks = dev_comm.lsaSize;
    const int myRank = dev_comm.lsaRank;
    const int maxElts = nRanks * u64_per_peer;
    const int nSlots = lla2a_handle.nSlots;
    const mcclTeam lsa_team = mcclTeamLsa(dev_comm);

    uint4* local_hdr = (uint4*)mcclGetResourceBufferLocalPointer(dev_comm, lla2a_handle.bufHandle)
                     + (size_t)blockIdx.x * (size_t)(1 + 2 * nSlots);
    volatile uint32_t* hdr_epoch_ptr = reinterpret_cast<volatile uint32_t*>(local_hdr);
    uint32_t epoch = (*hdr_epoch_ptr) + 2u;

    uint4* peer_hdr[COMMX_MAX_LOCAL_GPUS];
    for (int p = 0; p < nRanks; ++p) {
        peer_hdr[p] = (uint4*)mcclGetResourceBufferPeerPointer(dev_comm, lla2a_handle.bufHandle, lsa_team, p)
                    + (size_t)blockIdx.x * (size_t)(1 + 2 * nSlots);
    }

    const int64_t cta_off = (int64_t)blockIdx.x * (int64_t)maxElts;
    const uint64_t* s = send_buf + cta_off;
    uint64_t* r = recv_buf + cta_off;

    for (int rep = 0; rep < reps; ++rep) {
        const size_t bank_off = 1ULL + (size_t)(epoch & 1u) * (size_t)nSlots;

        // 1. Write payload halves first (non-flag words 0 and 2)
        for (int idx = threadIdx.x; idx < maxElts; idx += blockDim.x) {
            int dst_peer = idx / u64_per_peer;
            int local_i  = idx % u64_per_peer;
            uint64_t val = s[idx];
            volatile uint32_t* slot = reinterpret_cast<volatile uint32_t*>(
                peer_hdr[dst_peer] + bank_off + (size_t)(myRank * u64_per_peer + local_i)
            );
            slot[0] = (uint32_t)(val & 0xffffffffULL);
            slot[2] = (uint32_t)(val >> 32);
        }
        // Release fence: guarantee payload visibility across MTLink before publishing epoch flag
        __threadfence_system();
        for (int idx = threadIdx.x; idx < maxElts; idx += blockDim.x) {
            int dst_peer = idx / u64_per_peer;
            int local_i  = idx % u64_per_peer;
            volatile uint32_t* slot = reinterpret_cast<volatile uint32_t*>(
                peer_hdr[dst_peer] + bank_off + (size_t)(myRank * u64_per_peer + local_i)
            );
            slot[3] = epoch;
        }

        // 2. Acquire poll on incoming epoch flag, then single acquire fence before reading payload
        for (int idx = threadIdx.x; idx < maxElts; idx += blockDim.x) {
            volatile uint32_t* slot = reinterpret_cast<volatile uint32_t*>(
                local_hdr + bank_off + (size_t)idx
            );
            #pragma unroll 1
            while (slot[3] != epoch) {
                // volatile poll bypasses L1 without spamming full system fences
            }
        }
        __threadfence_system();
        for (int idx = threadIdx.x; idx < maxElts; idx += blockDim.x) {
            volatile uint32_t* slot = reinterpret_cast<volatile uint32_t*>(
                local_hdr + bank_off + (size_t)idx
            );
            uint64_t lo = (uint64_t)slot[0];
            uint64_t hi = (uint64_t)slot[2];
            r[idx] = lo | (hi << 32);
        }

        __syncthreads();
        epoch += 1u;
    }

    if (threadIdx.x == 0) {
        *hdr_epoch_ptr = epoch - 2u;
    }
    __threadfence_system();
    __syncthreads();
}

// C2: Multi-Node GPU-Initiated RDMA Barrier (mcclGinBarrierSession<mcclCoopCta>)
template <int RailOnly>
__global__ void commx_gin_barrier_kernel(mcclDevComm dev_comm, int reps) {
    mcclGin gin(dev_comm, 0);
    if constexpr (RailOnly == 1) {
        mcclGinBarrierSession<mcclCoopCta> bar(mcclCoopCta(), gin, mcclTeamTagRail(), blockIdx.x);
        for (int r = 0; r < reps; ++r) {
            bar.sync(mcclCoopCta(), musa::memory_order_acq_rel, mcclGinFenceLevel::Relaxed);
        }
    } else {
        mcclGinBarrierSession<mcclCoopCta> bar(mcclCoopCta(), gin, mcclTeamTagWorld(), blockIdx.x);
        for (int r = 0; r < reps; ++r) {
            bar.sync(mcclCoopCta(), musa::memory_order_acq_rel, mcclGinFenceLevel::Relaxed);
        }
    }
}

// C3: Multi-Node GPU-Initiated RDMA Ring Put (CP Ring-Attn KV Relay via GDAKI)
// Explicitly tracks monotonic signal shadow via getSignalShadowPtr() + waitSignal()
// (workaround for stubbed increaseSignalShadow on MCCL 2.30.4pre).
__global__ void commx_gin_ring_put_kernel(
    mcclDevComm dev_comm,
    mcclWindow_t src_win,
    mcclWindow_t dst_win,
    size_t total_bytes,
    int dst_peer,
    int rail_only,
    int reps
) {
    const int n_ctas = gridDim.x;
    const int ctx_id = (dev_comm.ginContextCount > 0) ? (blockIdx.x % dev_comm.ginContextCount) : 0;
    const mcclGinSignal_t sig_id = (mcclGinSignal_t)blockIdx.x;

    mcclGin gin(dev_comm, ctx_id);
    mcclTeam team = rail_only ? mcclTeamRail(dev_comm) : mcclTeamWorld(dev_comm);

    const size_t chunk = ((total_bytes / (size_t)n_ctas) + 255ULL) & ~255ULL;
    const size_t off = (size_t)blockIdx.x * chunk;
    const size_t len = (off < total_bytes) ? ((off + chunk <= total_bytes) ? chunk : (total_bytes - off)) : 0;

    __shared__ uint64_t target_sig;
    for (int r = 0; r < reps; ++r) {
        gin.put(
            team, dst_peer,
            dst_win, off,
            src_win, off, len,
            mcclGin_SignalInc{sig_id},
            mcclGin_None{},
            mcclCoopCta()
        );
        if (threadIdx.x == 0) {
            uint64_t* sp = gin.getSignalShadowPtr(sig_id);
            uint64_t next_v = (*sp) + 1ULL;
            *sp = next_v;
            __threadfence_system();
            target_sig = next_v;
        }
        __syncthreads();
        gin.waitSignal(mcclCoopCta(), sig_id, target_sig);
        __threadfence_system();
        gin.flush(mcclCoopCta());
    }
}

// C4: Multi-Node GPU-Initiated RDMA All-to-All (Rail or World Team via GDAKI)
__global__ void commx_gin_alltoall_kernel(
    mcclDevComm dev_comm,
    mcclWindow_t src_win,
    mcclWindow_t dst_win,
    size_t bytes_per_peer,
    int rail_only,
    int reps
) {
    const int n_ctas = gridDim.x;
    const int ctx_id = (dev_comm.ginContextCount > 0) ? (blockIdx.x % dev_comm.ginContextCount) : 0;
    const mcclGinSignal_t sig_id = (mcclGinSignal_t)(8 + (blockIdx.x & 7));

    mcclGin gin(dev_comm, ctx_id);
    mcclTeam team = rail_only ? mcclTeamRail(dev_comm) : mcclTeamWorld(dev_comm);
    const int my_rank = team.rank;
    const int n_ranks = team.nRanks;

    const size_t slice = ((bytes_per_peer / (size_t)n_ctas) + 255ULL) & ~255ULL;
    const size_t slice_off = (size_t)blockIdx.x * slice;
    const size_t slice_len = (slice_off < bytes_per_peer)
        ? ((slice_off + slice <= bytes_per_peer) ? slice : (bytes_per_peer - slice_off))
        : 0;

    char* loc_src = (char*)mcclGetLocalPointer(src_win, (size_t)my_rank * bytes_per_peer + slice_off);
    char* loc_dst = (char*)mcclGetLocalPointer(dst_win, (size_t)my_rank * bytes_per_peer + slice_off);

    __shared__ uint64_t target_sig;
    for (int r = 0; r < reps; ++r) {
        for (int step = 1; step < n_ranks; ++step) {
            int peer = (my_rank + step) % n_ranks;
            size_t s_off = (size_t)peer * bytes_per_peer + slice_off;
            size_t d_off = (size_t)my_rank * bytes_per_peer + slice_off;
            gin.put(
                team, peer,
                dst_win, d_off,
                src_win, s_off, slice_len,
                mcclGin_SignalInc{sig_id},
                mcclGin_None{},
                mcclCoopCta()
            );
        }
        // Overlap local self-copy while remote RDMA puts are in flight
        const int64_t n16 = (int64_t)(slice_len >> 4);
        const uint4* sv = reinterpret_cast<const uint4*>(loc_src);
        uint4* dv = reinterpret_cast<uint4*>(loc_dst);
        for (int64_t i = threadIdx.x; i < n16; i += blockDim.x) {
            dv[i] = sv[i];
        }
        if (threadIdx.x == 0 && n_ranks > 1) {
            uint64_t* sp = gin.getSignalShadowPtr(sig_id);
            uint64_t next_v = (*sp) + (uint64_t)(n_ranks - 1);
            *sp = next_v;
            __threadfence_system();
            target_sig = next_v;
        }
        __syncthreads();
        if (n_ranks > 1) {
            gin.waitSignal(mcclCoopCta(), sig_id, target_sig);
            __threadfence_system();
            gin.flush(mcclCoopCta());
        }
    }
}

extern "C" {

int commx_launch_lla2a_alltoall_u64(
    void* handle, const void* send_buf, void* recv_buf, int u64_per_peer, int num_ctas, int reps, void* stream
) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !h->has_intra_dev || !h->has_intra_lla2a) return -99;
    if (num_ctas <= 0 || num_ctas > h->lla2a_blocks) num_ctas = h->lla2a_blocks;
    if (h->local_world * u64_per_peer > h->lla2a_slots) return -3;
    commx_lla2a_alltoall_u64_kernel<<<num_ctas, 256, 0, (musaStream_t)stream>>>(
        h->intra_dev_comm, h->intra_lla2a, (const uint64_t*)send_buf, (uint64_t*)recv_buf, u64_per_peer, reps
    );
    return (musaGetLastError() == musaSuccess) ? 0 : -1;
}

int commx_launch_gin_barrier(void* handle, int rail_only, int num_ctas, int reps, void* stream) {
    CommXHandle* h = (CommXHandle*)handle;
    const mcclDevComm* dc = select_gin_dev_comm(h, rail_only);
    if (!dc) return -99;
    if (rail_only) {
        commx_gin_barrier_kernel<1><<<num_ctas, 256, 0, (musaStream_t)stream>>>(*dc, reps);
    } else {
        commx_gin_barrier_kernel<0><<<num_ctas, 256, 0, (musaStream_t)stream>>>(*dc, reps);
    }
    return (musaGetLastError() == musaSuccess) ? 0 : -1;
}

int commx_launch_gin_ring_put(
    void* handle, int rail_only, void* src_win, void* dst_win, size_t total_bytes,
    int dst_peer, int num_ctas, int reps, void* stream
) {
    CommXHandle* h = (CommXHandle*)handle;
    const mcclDevComm* dcp = select_gin_dev_comm(h, rail_only);
    if (!dcp) return -99;
    mcclDevComm dc = *dcp;
    if (num_ctas <= 0) num_ctas = (dc.ginContextCount > 0) ? (int)dc.ginContextCount : 1;
    if (num_ctas > 8) num_ctas = 8;
    if (num_ctas > dc.ginSignalCount) num_ctas = dc.ginSignalCount;
    commx_gin_ring_put_kernel<<<num_ctas, 256, 0, (musaStream_t)stream>>>(
        dc, (mcclWindow_t)src_win, (mcclWindow_t)dst_win, total_bytes, dst_peer, rail_only, reps
    );
    return (musaGetLastError() == musaSuccess) ? 0 : -1;
}

int commx_launch_gin_alltoall(
    void* handle, int rail_only, void* src_win, void* dst_win, size_t bytes_per_peer,
    int num_ctas, int reps, void* stream
) {
    CommXHandle* h = (CommXHandle*)handle;
    const mcclDevComm* dcp = select_gin_dev_comm(h, rail_only);
    if (!dcp) return -99;
    mcclDevComm dc = *dcp;
    if (num_ctas <= 0) num_ctas = (dc.ginContextCount > 0) ? (int)dc.ginContextCount : 1;
    if (num_ctas > 8) num_ctas = 8;
    commx_gin_alltoall_kernel<<<num_ctas, 256, 0, (musaStream_t)stream>>>(
        dc, (mcclWindow_t)src_win, (mcclWindow_t)dst_win, bytes_per_peer, rail_only, reps
    );
    return (musaGetLastError() == musaSuccess) ? 0 : -1;
}

}  // extern "C"
