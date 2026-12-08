// MUSA-CommX v2.1: Common runtime definitions, communicator handle, and error macros.
// Target: Moore Threads MTT S5000 (MP31) + MCCL 2.30.4pre + MUSA 5.2.0.
#pragma once

#include <musa.h>
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mccl.h>
#include <mccl_device.h>

#include <atomic>
#include <fcntl.h>
#include <math.h>
#include <new>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define COMMX_MAX_LOCAL_GPUS 8
#define COMMX_MAX_BARRIER_CTAS 64
#define COMMX_MAX_V2_CTAS 128

#define COMMX_CHECK_MUSA(cmd) do { \
    musaError_t _e = (cmd); \
    if (_e != musaSuccess) { \
        fprintf(stderr, "[MUSA-CommX] MUSA error %d (%s) at %s:%d\n", \
                (int)_e, musaGetErrorString(_e), __FILE__, __LINE__); \
        return -1; \
    } \
} while (0)

#define COMMX_CHECK_MCCL(cmd) do { \
    mcclResult_t _r = (cmd); \
    if (_r != mcclSuccess) { \
        fprintf(stderr, "[MUSA-CommX] MCCL error %d (%s) at %s:%d\n", \
                (int)_r, mcclGetErrorString(_r), __FILE__, __LINE__); \
        return -(int)_r - 1000; \
    } \
} while (0)

enum CommXDomain {
    COMMX_DOMAIN_WORLD     = 0,
    COMMX_DOMAIN_INTRA     = 1,
    COMMX_DOMAIN_RAIL      = 2,
    COMMX_DOMAIN_ACE_INTRA = 3,
};

struct CommXHandle {
    mcclComm_t world_comm{nullptr};
    mcclComm_t intra_comm{nullptr};
    mcclComm_t rail_comm{nullptr};
    mcclComm_t ace_intra_comm{nullptr};

    // Device communicators (v2)
    mcclDevComm_t intra_dev_comm{};
    int has_intra_dev{0};
    int intra_barrier_count{0};
    mcclLLA2AHandle_t intra_lla2a{};
    int has_intra_lla2a{0};
    int lla2a_blocks{0};
    int lla2a_slots{0};

    mcclDevComm_t world_gin_dev_comm{};
    int has_world_gin{0};
    int world_gin_ctxs{0};
    int world_gin_sigs{0};

    mcclDevComm_t rail_gin_dev_comm{};
    int has_rail_gin{0};
    int rail_gin_ctxs{0};
    int rail_gin_sigs{0};

    int rank{0};
    int world{1};
    int local_rank{0};
    int local_world{1};
    int node_rank{0};
    int num_nodes{1};

    // GIL-free C++ pthread watchdog (Layer 4)
    std::atomic<int> wd_stop{0};
    std::atomic<int> wd_armed{0};
    std::atomic<int64_t> wd_timeout_ms{0};
    std::atomic<int64_t> wd_last_hb_ms{0};
    std::atomic<int> wd_step{0};
    std::atomic<int> wd_mb{0};
    std::atomic<int> wd_bucket{-1};
    char wd_phase[64]{};
    char wd_dump_dir[512]{};
    pthread_t wd_thread{};
    int wd_started{0};
};

static inline int64_t commx_mono_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000LL);
}

static inline mcclComm_t select_comm(CommXHandle* h, int domain) {
    if (domain == COMMX_DOMAIN_ACE_INTRA && h->ace_intra_comm) return h->ace_intra_comm;
    if (domain == COMMX_DOMAIN_INTRA && h->intra_comm) return h->intra_comm;
    if (domain == COMMX_DOMAIN_RAIL  && h->rail_comm)  return h->rail_comm;
    return h->world_comm;
}

static inline mcclComm_t select_intra_comm(CommXHandle* h) {
    return h->intra_comm ? h->intra_comm : h->world_comm;
}

static inline const mcclDevComm* select_gin_dev_comm(CommXHandle* h, int rail_only) {
    if (!h) return nullptr;
    if (rail_only) {
        if (h->has_rail_gin) return &h->rail_gin_dev_comm;
        if (h->has_world_gin) return &h->world_gin_dev_comm;  // FULL connection is a superset of RAIL
        return nullptr;
    }
    return h->has_world_gin ? &h->world_gin_dev_comm : nullptr;
}

// Track exact base/size of last mcclMemAlloc so SymArena asserts zero-offset alignment cleanly
static thread_local uint64_t g_last_mccl_alloc_ptr = 0;
static thread_local size_t   g_last_mccl_alloc_size = 0;
