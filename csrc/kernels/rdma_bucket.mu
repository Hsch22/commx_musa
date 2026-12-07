// MUSA-CommX Engine B / Engine A-CE / Engine C Host Collectives (Direct MCCL).
// Supports Flat Multi-Rail Ring (WORLD), Intra-Node (INTRA), 8-Rail Split (RAIL), and Zero-MP Copy Engine (ACE_INTRA).
#pragma once

#include "runtime/commx_common.h"

extern "C" {

int commx_allgather_bf16(void* handle, int domain, const void* sendb, void* recvb, size_t sendcount, void* stream) {
    CommXHandle* h = (CommXHandle*)handle;
    COMMX_CHECK_MCCL(mcclAllGather(sendb, recvb, sendcount, mcclBfloat16, select_comm(h, domain), (musaStream_t)stream));
    return 0;
}

int commx_reducescatter_sum_bf16(void* handle, int domain, const void* sendb, void* recvb, size_t recvcount, void* stream) {
    CommXHandle* h = (CommXHandle*)handle;
    COMMX_CHECK_MCCL(mcclReduceScatter(sendb, recvb, recvcount, mcclBfloat16, mcclSum, select_comm(h, domain), (musaStream_t)stream));
    return 0;
}

int commx_broadcast_bf16(void* handle, int domain, void* buf, size_t count, int root, void* stream) {
    CommXHandle* h = (CommXHandle*)handle;
    COMMX_CHECK_MCCL(mcclBroadcast(buf, buf, count, mcclBfloat16, root, select_comm(h, domain), (musaStream_t)stream));
    return 0;
}

int commx_allreduce_bf16(void* handle, int domain, const void* sendb, void* recvb, size_t count, int op_avg, void* stream) {
    CommXHandle* h = (CommXHandle*)handle;
    mcclRedOp_t op = op_avg ? mcclAvg : mcclSum;
    COMMX_CHECK_MCCL(mcclAllReduce(sendb, recvb, count, mcclBfloat16, op, select_comm(h, domain), (musaStream_t)stream));
    return 0;
}

int commx_allreduce_f32(void* handle, int domain, const void* sendb, void* recvb, size_t count, int op_avg, void* stream) {
    CommXHandle* h = (CommXHandle*)handle;
    mcclRedOp_t op = op_avg ? mcclAvg : mcclSum;
    COMMX_CHECK_MCCL(mcclAllReduce(sendb, recvb, count, mcclFloat32, op, select_comm(h, domain), (musaStream_t)stream));
    return 0;
}

int commx_allreduce_f64(void* handle, int domain, const void* sendb, void* recvb, size_t count, int op_avg, void* stream) {
    CommXHandle* h = (CommXHandle*)handle;
    mcclRedOp_t op = op_avg ? mcclAvg : mcclSum;
    COMMX_CHECK_MCCL(mcclAllReduce(sendb, recvb, count, mcclFloat64, op, select_comm(h, domain), (musaStream_t)stream));
    return 0;
}

// Engine C Host Collectives: MoE EP AlltoAll / AlltoAllv & CP Ring-Attn P2P
int commx_alltoall_bf16(void* handle, int domain, const void* sendb, void* recvb, size_t count_per_rank, void* stream) {
    CommXHandle* h = (CommXHandle*)handle;
    COMMX_CHECK_MCCL(mcclAlltoAll(sendb, recvb, count_per_rank, mcclBfloat16, select_comm(h, domain), (musaStream_t)stream));
    return 0;
}

int commx_alltoallv_bf16(
    void* handle, int domain,
    const void* sendb, const int64_t* send_counts, const int64_t* send_displs,
    void* recvb, const int64_t* recv_counts, const int64_t* recv_displs,
    int nranks, void* stream
) {
    CommXHandle* h = (CommXHandle*)handle;
    mcclComm_t c = select_comm(h, domain);
    const __mt_bfloat16* sb = (const __mt_bfloat16*)sendb;
    __mt_bfloat16* rb = (__mt_bfloat16*)recvb;
    musaStream_t st = (musaStream_t)stream;

    COMMX_CHECK_MCCL(mcclGroupStart());
    for (int r = 0; r < nranks; ++r) {
        if (send_counts[r] > 0) {
            mcclResult_t sr = mcclSend(sb + send_displs[r], (size_t)send_counts[r], mcclBfloat16, r, c, st);
            if (sr != mcclSuccess) { mcclGroupEnd(); return -(int)sr - 1000; }
        }
        if (recv_counts[r] > 0) {
            mcclResult_t rr = mcclRecv(rb + recv_displs[r], (size_t)recv_counts[r], mcclBfloat16, r, c, st);
            if (rr != mcclSuccess) { mcclGroupEnd(); return -(int)rr - 1000; }
        }
    }
    COMMX_CHECK_MCCL(mcclGroupEnd());
    return 0;
}

int commx_ring_p2p_bf16(
    void* handle, int domain,
    const void* sendb, size_t send_count, int dst_rank,
    void* recvb, size_t recv_count, int src_rank,
    void* stream
) {
    CommXHandle* h = (CommXHandle*)handle;
    mcclComm_t c = select_comm(h, domain);
    musaStream_t st = (musaStream_t)stream;
    COMMX_CHECK_MCCL(mcclGroupStart());
    if (send_count > 0 && dst_rank >= 0) {
        mcclResult_t sr = mcclSend(sendb, send_count, mcclBfloat16, dst_rank, c, st);
        if (sr != mcclSuccess) { mcclGroupEnd(); return -(int)sr - 1000; }
    }
    if (recv_count > 0 && src_rank >= 0) {
        mcclResult_t rr = mcclRecv(recvb, recv_count, mcclBfloat16, src_rank, c, st);
        if (rr != mcclSuccess) { mcclGroupEnd(); return -(int)rr - 1000; }
    }
    COMMX_CHECK_MCCL(mcclGroupEnd());
    return 0;
}

}  // extern "C"
