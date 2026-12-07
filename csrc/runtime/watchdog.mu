// MUSA-CommX Layer 4: GIL-free C++ pthread Watchdog.
// Polls mcclCommGetAsyncError + monotonic heartbeat every 2s independently of the Python GIL.
// On trip: writes fsync'd JSON forensic record, raises SIGUSR1 for Python faulthandler, then _exit(124).
#pragma once

#include "runtime/commx_common.h"

static void* commx_watchdog_thread_fn(void* arg) {
    CommXHandle* h = (CommXHandle*)arg;
    while (!h->wd_stop.load(std::memory_order_acquire)) {
        for (int k = 0; k < 20 && !h->wd_stop.load(std::memory_order_acquire); ++k) {
            usleep(100000);  // 2s poll interval, 100ms fast-stop granularity
        }
        if (h->wd_stop.load(std::memory_order_acquire)) break;

        int async_err = 0;
        if (h->world_comm) {
            mcclResult_t ae = mcclSuccess;
            mcclResult_t r = mcclCommGetAsyncError(h->world_comm, &ae);
            if (r == mcclSuccess && ae != mcclSuccess) async_err = (int)ae;
        }
        int armed = h->wd_armed.load(std::memory_order_acquire);
        int64_t timeout_ms = h->wd_timeout_ms.load(std::memory_order_acquire);
        int64_t idle_ms = commx_mono_ms() - h->wd_last_hb_ms.load(std::memory_order_acquire);
        if (async_err != 0 || (armed && timeout_ms > 0 && idle_ms > timeout_ms)) {
            char host[128];
            if (gethostname(host, sizeof(host) - 1) != 0) strcpy(host, "unknown");
            host[sizeof(host) - 1] = 0;
            time_t now_t = time(nullptr);
            struct tm tm_buf;
            localtime_r(&now_t, &tm_buf);
            char ts_buf[64];
            strftime(ts_buf, sizeof(ts_buf), "%Y-%m-%d %H:%M:%S %z", &tm_buf);
            char msg[1024];
            int n = snprintf(
                msg, sizeof(msg),
                "{\"event\":\"commx_cpp_watchdog_abort\",\"ts\":\"%s\",\"host\":\"%s\",\"pid\":%d,"
                "\"rank\":%d,\"world\":%d,\"local_rank\":%d,\"async_err\":%d,"
                "\"idle_seconds\":%.2f,\"timeout_seconds\":%.1f,\"step\":%d,\"mb\":%d,\"bucket\":%d,\"phase\":\"%s\"}\n",
                ts_buf, host, (int)getpid(), h->rank, h->world, h->local_rank,
                async_err, (double)idle_ms / 1000.0, (double)timeout_ms / 1000.0,
                h->wd_step.load(std::memory_order_relaxed),
                h->wd_mb.load(std::memory_order_relaxed),
                h->wd_bucket.load(std::memory_order_relaxed),
                h->wd_phase
            );
            if (n > 0) {
                size_t wlen = (size_t)(n < (int)sizeof(msg) ? n : (int)sizeof(msg) - 1);
                if (h->wd_dump_dir[0] != 0) {
                    mkdir(h->wd_dump_dir, 0775);
                    char path[640];
                    snprintf(path, sizeof(path), "%s/watchdog_dump_rank%03d.log", h->wd_dump_dir, h->rank);
                    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0664);
                    if (fd >= 0) {
                        ssize_t _w = write(fd, msg, wlen);
                        (void)_w;
                        fsync(fd);
                        close(fd);
                    }
                }
                ssize_t _e = write(STDERR_FILENO, "[COMMX-CPP-WATCHDOG] ", 21);
                _e = write(STDERR_FILENO, msg, wlen);
                (void)_e;
            }
            kill(getpid(), SIGUSR1);
            usleep(400000);
            _exit(124);
        }
    }
    return nullptr;
}

extern "C" {

int commx_watchdog_start(void* handle, double timeout_sec, const char* dump_dir, int start_armed) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h) return -1;
    h->wd_timeout_ms.store((int64_t)(timeout_sec * 1000.0), std::memory_order_release);
    h->wd_last_hb_ms.store(commx_mono_ms(), std::memory_order_release);
    h->wd_armed.store(start_armed ? 1 : 0, std::memory_order_release);
    if (dump_dir && dump_dir[0] != 0) {
        strncpy(h->wd_dump_dir, dump_dir, sizeof(h->wd_dump_dir) - 1);
        h->wd_dump_dir[sizeof(h->wd_dump_dir) - 1] = 0;
    }
    if (h->wd_started) return 0;
    h->wd_stop.store(0, std::memory_order_release);
    if (pthread_create(&h->wd_thread, nullptr, commx_watchdog_thread_fn, h) != 0) return -2;
    h->wd_started = 1;
    return 0;
}

void commx_watchdog_arm(void* handle, int armed) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h) return;
    h->wd_last_hb_ms.store(commx_mono_ms(), std::memory_order_release);
    h->wd_armed.store(armed ? 1 : 0, std::memory_order_release);
}

void commx_watchdog_touch(void* handle, int step, int mb, int bucket, const char* phase) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h) return;
    h->wd_last_hb_ms.store(commx_mono_ms(), std::memory_order_release);
    if (step >= 0) h->wd_step.store(step, std::memory_order_relaxed);
    if (mb >= 0) h->wd_mb.store(mb, std::memory_order_relaxed);
    if (bucket >= -1) h->wd_bucket.store(bucket, std::memory_order_relaxed);
    if (phase && phase[0] != 0) {
        strncpy(h->wd_phase, phase, sizeof(h->wd_phase) - 1);
        h->wd_phase[sizeof(h->wd_phase) - 1] = 0;
    }
}

void commx_watchdog_stop(void* handle) {
    CommXHandle* h = (CommXHandle*)handle;
    if (!h || !h->wd_started) return;
    h->wd_stop.store(1, std::memory_order_release);
    pthread_join(h->wd_thread, nullptr);
    h->wd_started = 0;
}

}  // extern "C"
