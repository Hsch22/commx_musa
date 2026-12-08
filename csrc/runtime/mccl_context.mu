// MUSA-CommX Runtime: Communicator Lifecycle (World + Intra + 8-Rail + ACE/CE + Intra/GIN DevComms).
#pragma once

#include "runtime/commx_common.h"
#include "runtime/watchdog.mu"

extern "C" {

int commx_unique_id_size(void) { return (int)sizeof(mcclUniqueId); }

int commx_get_unique_id(void* out_bytes) {
    mcclUniqueId id;
    COMMX_CHECK_MCCL(mcclGetUniqueId(&id));
    memcpy(out_bytes, id.internal, sizeof(mcclUniqueId));
    return 0;
}

void* commx_init(const void* uid_bytes, int rank, int world, int local_rank, int local_world, int build_hier) {
    if (musaSetDevice(local_rank) != musaSuccess) return nullptr;
    // Preemptively enable MU_CTX_SYNC_MEMOPS during init (before concurrent ops) to align
    // synchronous RDMA/DMA visibility and avoid first-touch deadlocks (matching MTUCX practice).
    (void)muCtxSetFlags(MU_CTX_SYNC_MEMOPS);
    (void)musaGetLastError();
    mcclUniqueId id;
    memcpy(id.internal, uid_bytes, sizeof(mcclUniqueId));

    CommXHandle* h = new (std::nothrow) CommXHandle();
    if (!h) return nullptr;
    strncpy(h->wd_phase, "init", sizeof(h->wd_phase) - 1);
    h->rank = rank;
    h->world = world;
    h->local_rank = local_rank;
    h->local_world = local_world;
    h->node_rank = (local_world > 0) ? (rank / local_world) : 0;
    h->num_nodes = (local_world > 0) ? (world / local_world) : 1;

    mcclResult_t r = mcclCommInitRank(&h->world_comm, world, id, rank);
    if (r != mcclSuccess) {
        fprintf(stderr, "[MUSA-CommX] mcclCommInitRank(rank=%d/%d, dev=%d) failed: %d (%s)\n",
                rank, world, local_rank, (int)r, mcclGetErrorString(r));
        delete h;
        return nullptr;
    }

    if (build_hier && h->num_nodes > 1 && local_world > 1) {
        r = mcclCommSplit(h->world_comm, h->node_rank, h->local_rank, &h->intra_comm, nullptr);
        if (r != mcclSuccess) {
            fprintf(stderr, "[MUSA-CommX] mcclCommSplit(intra) failed: %d (%s)\n",
                    (int)r, mcclGetErrorString(r));
            h->intra_comm = nullptr;
        }
        r = mcclCommSplit(h->world_comm, h->local_rank, h->node_rank, &h->rail_comm, nullptr);
        if (r != mcclSuccess) {
            fprintf(stderr, "[MUSA-CommX] mcclCommSplit(rail) failed: %d (%s)\n",
                    (int)r, mcclGetErrorString(r));
            h->rail_comm = nullptr;
        }
    }
    (void)musaGetLastError();
    return h;
}

// Initialize Intra-Node Device Communicator (mcclLsaBarrierSession + optional mcclLLA2ASession)
int commx_init_intra_dev_comm(void* handle, int lsa_barrier_count, int lla2a_blocks, int lla2a_slots) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h) return -1;
    if (h->has_intra_dev) return 0;
    mcclComm_t c = select_intra_comm(h);
    if (!c) return -1;

    mcclDevCommRequirements_t req = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    req.lsaBarrierCount = (lsa_barrier_count > 0) ? lsa_barrier_count : 130;

    mcclDevResourceRequirements_t lla2a_req{};
    int want_lla2a = (lla2a_blocks > 0 && lla2a_slots > 0) ? 1 : 0;
    if (want_lla2a) {
        mcclResult_t lr = mcclLLA2ACreateRequirement(lla2a_blocks, lla2a_slots, &h->intra_lla2a, &lla2a_req);
        if (lr != mcclSuccess) {
            fprintf(stderr, "[MUSA-CommX] mcclLLA2ACreateRequirement(%d,%d) failed: %d (%s)\n",
                    lla2a_blocks, lla2a_slots, (int)lr, mcclGetErrorString(lr));
            (void)musaGetLastError();
            return -(int)lr - 1000;
        }
        req.resourceRequirementsList = &lla2a_req;
    }

    mcclResult_t r = mcclDevCommCreate(c, &req, &h->intra_dev_comm);
    (void)musaGetLastError();
    if (r != mcclSuccess) {
        fprintf(stderr, "[MUSA-CommX] mcclDevCommCreate(intra, lsaBar=%d, lla2a=%d) failed: %d (%s)\n",
                req.lsaBarrierCount, want_lla2a, (int)r, mcclGetErrorString(r));
        return -(int)r - 1000;
    }
    h->has_intra_dev = 1;
    h->intra_barrier_count = req.lsaBarrierCount;
    if (want_lla2a) {
        h->has_intra_lla2a = 1;
        h->lla2a_blocks = lla2a_blocks;
        h->lla2a_slots = lla2a_slots;
    }
    return 0;
}

// Initialize Intra-Node ACE / Copy Engine Communicator (Zero-MP Collectives)
int commx_init_ace_intra(void* handle, const void* intra_uid_bytes) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !intra_uid_bytes) return -1;
    if (h->ace_intra_comm) return 0;
    COMMX_CHECK_MUSA(musaSetDevice(h->local_rank));
    mcclUniqueId id;
    memcpy(id.internal, intra_uid_bytes, sizeof(mcclUniqueId));
    mcclResult_t r = mcclAceCommInitRank(&h->ace_intra_comm, h->local_world, id, h->local_rank);
    (void)musaGetLastError();
    if (r != mcclSuccess) {
        fprintf(stderr, "[MUSA-CommX] mcclAceCommInitRank(local=%d/%d) failed: %d (%s)\n",
                h->local_rank, h->local_world, (int)r, mcclGetErrorString(r));
        h->ace_intra_comm = nullptr;
        return -(int)r - 1000;
    }
    return 0;
}

int commx_ace_ce_enabled(void* handle, int* out_enabled) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !h->ace_intra_comm) { *out_enabled = 0; return -1; }
    mcclResult_t r = mcclCommCeEnabled(h->ace_intra_comm, out_enabled);
    return (r == mcclSuccess) ? 0 : (-(int)r - 1000);
}

// Initialize Multi-Node GIN (GDAKI RDMA) Device Communicator on world_comm
// rail_only == 1 -> MCCL_GIN_CONNECTION_RAIL (8-rail 1:1 cross-node)
// rail_only == 0 -> MCCL_GIN_CONNECTION_FULL (full world mesh; requires power-of-2 num_nodes on MCCL 2.30.4)
int commx_init_gin_dev_comm(
    void* handle, int rail_only, int gin_ctxs, int gin_sigs, int gin_cntrs, int gin_barriers,
    int* out_props6  // [0]=devApi, [1]=multimem, [2]=ginType, [3]=railedGinType, [4]=nLsaTeams, [5]=hostRma
) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !h->world_comm) return -1;
    mcclComm_t c = h->world_comm;

    mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
    if (mcclCommQueryProperties(c, &props) == mcclSuccess && out_props6) {
        out_props6[0] = props.deviceApiSupport;
        out_props6[1] = props.multimemSupport;
        out_props6[2] = (int)props.ginType;
        out_props6[3] = (int)props.railedGinType;
        out_props6[4] = props.nLsaTeams;
        out_props6[5] = props.hostRmaSupport;
    }

    mcclDevCommRequirements_t req = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    req.ginForceEnable = true;
    req.ginContextCount = (gin_ctxs > 0) ? gin_ctxs : 4;
    req.ginSignalCount = (gin_sigs > 0) ? gin_sigs : 16;
    req.ginCounterCount = (gin_cntrs > 0) ? gin_cntrs : 16;
    req.ginConnectionType = rail_only ? MCCL_GIN_CONNECTION_RAIL : MCCL_GIN_CONNECTION_FULL;
    if (rail_only) {
        req.railGinBarrierCount = (gin_barriers > 0) ? gin_barriers : 4;
    } else {
        req.worldGinBarrierCount = (gin_barriers > 0) ? gin_barriers : 4;
        req.railGinBarrierCount = (gin_barriers > 0) ? gin_barriers : 4;
    }
    // Do NOT override req.ginTrafficClass on MCCL 2.30.4pre: mcclGinGdakiCreateContext copies
    // ginTrafficClass into RoCE SL when MCCL_IB_SL=-1, causing mlx5 init2rtr syndrome 0xa3af1.
    // Rely on MCCL_IB_TC + MCCL_IB_SL=0 instead.

    if (!rail_only && h->num_nodes > 1 && (h->num_nodes & (h->num_nodes - 1)) != 0) {
        fprintf(stderr,
                "[MUSA-CommX] MCCL 2.30.4 GIN FULL mode requires power-of-2 num_nodes (got %d); "
                "use rail_only=1 (MCCL_GIN_CONNECTION_RAIL) or a power-of-2 node count.\n",
                h->num_nodes);
        return -2003;
    }

    mcclDevComm_t* dst_dc = rail_only ? &h->rail_gin_dev_comm : &h->world_gin_dev_comm;
    if ((rail_only && h->has_rail_gin) || (!rail_only && h->has_world_gin)) return 0;

    mcclResult_t r = mcclDevCommCreate(c, &req, dst_dc);
    (void)musaGetLastError();
    if (r != mcclSuccess) {
        fprintf(stderr, "[MUSA-CommX] mcclDevCommCreate(GIN rail_only=%d, ctx=%d) failed: %d (%s)\n",
                rail_only, req.ginContextCount, (int)r, mcclGetErrorString(r));
        return -(int)r - 1000;
    }
    if (rail_only) {
        h->has_rail_gin = 1;
        h->rail_gin_ctxs = dst_dc->ginContextCount;
        h->rail_gin_sigs = dst_dc->ginSignalCount;
    } else {
        h->has_world_gin = 1;
        h->world_gin_ctxs = dst_dc->ginContextCount;
        h->world_gin_sigs = dst_dc->ginSignalCount;
    }
    return 0;
}

int commx_destroy(void* handle) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h) return 0;
    commx_watchdog_stop(h);
    mcclResult_t r = mcclSuccess;
    if (h->has_rail_gin && h->world_comm)  { mcclDevCommDestroy(h->world_comm, &h->rail_gin_dev_comm); h->has_rail_gin = 0; }
    if (h->has_world_gin && h->world_comm) { mcclDevCommDestroy(h->world_comm, &h->world_gin_dev_comm); h->has_world_gin = 0; }
    if (h->has_intra_dev) {
        mcclComm_t ic = select_intra_comm(h);
        if (ic) mcclDevCommDestroy(ic, &h->intra_dev_comm);
        h->has_intra_dev = 0;
    }
    if (h->ace_intra_comm) { mcclCommDestroy(h->ace_intra_comm); h->ace_intra_comm = nullptr; }
    if (h->rail_comm)      { mcclCommDestroy(h->rail_comm);      h->rail_comm = nullptr; }
    if (h->intra_comm)     { mcclCommDestroy(h->intra_comm);     h->intra_comm = nullptr; }
    if (h->world_comm)     { r = mcclCommDestroy(h->world_comm); h->world_comm = nullptr; }
    delete h;
    return (r == mcclSuccess) ? 0 : (-(int)r - 1000);
}

int commx_abort(void* handle) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h) return 0;
    if (h->ace_intra_comm) { mcclCommAbort(h->ace_intra_comm); h->ace_intra_comm = nullptr; }
    if (h->rail_comm)      { mcclCommAbort(h->rail_comm);      h->rail_comm = nullptr; }
    if (h->intra_comm)     { mcclCommAbort(h->intra_comm);     h->intra_comm = nullptr; }
    mcclResult_t r = mcclSuccess;
    if (h->world_comm)     { r = mcclCommAbort(h->world_comm); h->world_comm = nullptr; }
    delete h;
    return (r == mcclSuccess) ? 0 : (-(int)r - 1000);
}

int commx_get_async_error(void* handle, int* out_err) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !h->world_comm) { *out_err = -1; return -1; }
    mcclResult_t ae = mcclSuccess;
    mcclResult_t r = mcclCommGetAsyncError(h->world_comm, &ae);
    *out_err = (int)ae;
    return (r == mcclSuccess) ? 0 : (-(int)r - 1000);
}

}  // extern "C"
