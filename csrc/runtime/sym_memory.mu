// MUSA-CommX Layer 1: SymMemPool Pluggable Allocator, Buffer Registration, Symmetric Windows & P2P.
#pragma once

#include "runtime/commx_common.h"

extern "C" {

void* commx_mccl_alloc(size_t size, int device, musaStream_t /*stream*/) {
    if (size == 0) return nullptr;
    if (device >= 0 && musaSetDevice(device) != musaSuccess) return nullptr;
    void* ptr = nullptr;
    mcclResult_t r = mcclMemAlloc(&ptr, size);
    if (r != mcclSuccess) {
        fprintf(stderr, "[MUSA-CommX] mcclMemAlloc(%zu, dev=%d) failed: %d (%s)\n",
                size, device, (int)r, mcclGetErrorString(r));
        return nullptr;
    }
    g_last_mccl_alloc_ptr = (uint64_t)(uintptr_t)ptr;
    g_last_mccl_alloc_size = size;
    return ptr;
}

void commx_mccl_free(void* ptr, size_t /*size*/, int device, musaStream_t /*stream*/) {
    if (!ptr) return;
    if (device >= 0) (void)musaSetDevice(device);
    mcclResult_t r = mcclMemFree(ptr);
    if (r != mcclSuccess) {
        fprintf(stderr, "[MUSA-CommX] mcclMemFree(%p, dev=%d) failed: %d (%s)\n",
                ptr, device, (int)r, mcclGetErrorString(r));
    }
}

void commx_last_mccl_alloc(uint64_t* out_ptr, size_t* out_size) {
    if (out_ptr)  *out_ptr  = g_last_mccl_alloc_ptr;
    if (out_size) *out_size = g_last_mccl_alloc_size;
}

void* commx_raw_alloc(size_t size, int device, musaStream_t /*stream*/) {
    if (size == 0) return nullptr;
    if (device >= 0 && musaSetDevice(device) != musaSuccess) return nullptr;
    void* ptr = nullptr;
    musaError_t e = musaMalloc(&ptr, size);
    if (e != musaSuccess) {
        fprintf(stderr, "[MUSA-CommX] musaMalloc(%zu, dev=%d) failed: %s\n",
                size, device, musaGetErrorString(e));
        return nullptr;
    }
    return ptr;
}

void commx_raw_free(void* ptr, size_t /*size*/, int device, musaStream_t /*stream*/) {
    if (!ptr) return;
    if (device >= 0) (void)musaSetDevice(device);
    (void)musaFree(ptr);
}

int commx_register_buffer(void* handle, int domain, void* ptr, size_t bytes, void** out_reg) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !ptr || bytes == 0) return -1;
    mcclComm_t c = select_comm(h, domain);
    if (!c) return -1;
    COMMX_CHECK_MCCL(mcclCommRegister(c, ptr, bytes, out_reg));
    return 0;
}

int commx_deregister_buffer(void* handle, int domain, void* reg) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !reg) return 0;
    mcclComm_t c = select_comm(h, domain);
    if (!c) return 0;
    COMMX_CHECK_MCCL(mcclCommDeregister(c, reg));
    return 0;
}

int commx_sym_window_register_only(void* handle, int domain, void* ptr, size_t bytes, void** out_win) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !ptr || bytes == 0 || !out_win) return -1;
    mcclComm_t c = select_comm(h, domain);
    if (!c) return -1;
    mcclWindow_t win = nullptr;
    COMMX_CHECK_MCCL(mcclCommWindowRegister(c, ptr, bytes, &win, MCCL_WIN_COLL_SYMMETRIC));
    *out_win = (void*)win;
    (void)musaGetLastError();
    return 0;
}

int commx_sym_window_register_lsa(
    void* handle, int domain, void* ptr, size_t bytes,
    void** out_win, uint64_t* out_peer_ptrs, int local_world
) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !ptr || bytes == 0 || !out_win || !out_peer_ptrs ||
        local_world <= 0 || local_world > COMMX_MAX_LOCAL_GPUS) {
        return -1;
    }
    mcclComm_t c = select_comm(h, domain);
    if (!c) return -1;
    mcclWindow_t win = nullptr;
    COMMX_CHECK_MCCL(mcclCommWindowRegister(c, ptr, bytes, &win, MCCL_WIN_COLL_SYMMETRIC));
    for (int p = 0; p < local_world; ++p) {
        void* lsa_ptr = nullptr;
        mcclResult_t lr = mcclGetLsaDevicePointer(win, 0, p, &lsa_ptr);
        if (lr != mcclSuccess || lsa_ptr == nullptr) {
            mcclCommWindowDeregister(c, win);
            fprintf(stderr, "[MUSA-CommX] mcclGetLsaDevicePointer(peer=%d/%d) failed: %d (%s)\n",
                    p, local_world, (int)lr, mcclGetErrorString(lr));
            return -(int)lr - 2000;
        }
        out_peer_ptrs[p] = (uint64_t)(uintptr_t)lsa_ptr;
    }
    *out_win = (void*)win;
    (void)musaGetLastError();
    return 0;
}

int commx_sym_window_deregister(void* handle, int domain, void* win) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !win) return 0;
    mcclComm_t c = select_comm(h, domain);
    if (!c) return 0;
    COMMX_CHECK_MCCL(mcclCommWindowDeregister(c, (mcclWindow_t)win));
    return 0;
}

int commx_probe_symmetric_window(
    void* handle, int domain, void* ptr, size_t bytes,
    int* out_win_rc, int* out_lsa_rc, int* out_gin_type, int* out_dev_api_ok
) {
    CommXHandle* h = (CommXHandle*)handle;
    *out_win_rc = -1; *out_lsa_rc = -1; *out_gin_type = -1; *out_dev_api_ok = 0;
    if (!h || !ptr || bytes == 0) return -1;
    mcclComm_t c = select_comm(h, domain);
    if (!c) return -1;

    mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
    mcclResult_t pr = mcclCommQueryProperties(c, &props);
    if (pr == mcclSuccess) {
        *out_gin_type = (int)props.ginType;
        *out_dev_api_ok = props.deviceApiSupport ? 1 : 0;
    }

    mcclWindow_t win = nullptr;
    mcclResult_t wr = mcclCommWindowRegister(c, ptr, bytes, &win, MCCL_WIN_COLL_SYMMETRIC);
    *out_win_rc = (int)wr;
    if (wr == mcclSuccess && win != nullptr) {
        int ok = 0;
        for (int p = 0; p < h->local_world; ++p) {
            void* lsa_ptr = nullptr;
            mcclResult_t lr = mcclGetLsaDevicePointer(win, 0, p, &lsa_ptr);
            if (lr != mcclSuccess || lsa_ptr == nullptr) {
                ok = (int)lr ? (int)lr : -2;
                break;
            }
        }
        *out_lsa_rc = ok;
        mcclCommWindowDeregister(c, win);
    }
    (void)musaGetLastError();
    return 0;
}

int commx_enable_all_p2p(int local_rank, int local_world) {
    COMMX_CHECK_MUSA(musaSetDevice(local_rank));
    for (int p = 0; p < local_world; ++p) {
        if (p == local_rank) continue;
        int can = 0;
        musaError_t e = musaDeviceCanAccessPeer(&can, local_rank, p);
        if (e == musaSuccess && can) {
            musaError_t pe = musaDeviceEnablePeerAccess(p, 0);
            if (pe == musaErrorPeerAccessAlreadyEnabled) {
                (void)musaGetLastError();
            } else if (pe != musaSuccess) {
                fprintf(stderr, "[MUSA-CommX] EnablePeerAccess(%d->%d) warn: %s\n",
                        local_rank, p, musaGetErrorString(pe));
            }
        }
    }
    (void)musaGetLastError();
    return 0;
}

}  // extern "C"
