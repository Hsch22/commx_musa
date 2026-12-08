<div align="center">

# `commx_musa` — MUSA-CommX v2.1

**Multi-Engine Production Communication Library for Moore Threads MTT S5000 (`mp_31`) Clusters**

[![MUSA](https://img.shields.io/badge/MUSA-5.2.0%20%7C%20mp__31-5B8DB8?style=flat-square)](https://developer.mthreads.com/)
[![MCCL](https://img.shields.io/badge/MCCL-2.30.4pre%20%7C%20GDAKI-757DA8?style=flat-square)](#architecture-overview)
[![Scaling](https://img.shields.io/badge/32--GPU%20DiT-7.71%20PFLOPS%20%7C%2058.0%25%20MFU-A45A78?style=flat-square)](#multi-node--end-to-end-scaling)
[![Zero-MP CE](https://img.shields.io/badge/ACE%2FCE%20Overlap-97.9%25%E2%80%93100%25%20Hidden-6E9B82?style=flat-square)](#empirical-hardware-benchmarks)
[![License](https://img.shields.io/badge/License-Apache--2.0-363B40?style=flat-square)](LICENSE)

</div>

`commx_musa` (MUSA-CommX v2.1) is a standalone, modular communication library and production runtime built for large-scale multi-node training and inference on Moore Threads **MTT S5000 (`mp_31`)** clusters (8× GPUs per node over 14-link MT2 Full-Mesh, 8× 400 Gb/s RoCEv2 1:1 MPB across nodes). Organized in a **DeepEP-style buffer-centric architecture** (`CommXContext`, `TPBuffer`, `BucketBuffer`, `EPBuffer`) alongside a unified single-object `MusaCommX` facade, it delivers fused MT2 `Pull_V2` kernels, Zero-MP ACE Copy-Engine GEMM overlap, 64-bit `>2 GiB` ZeRO-3 multi-rail collectives, Release-Acquire LLA2A, hardware multi-node GDAKI GIN RDMA, bounded credit pacing, and a GIL-free C++ `pthread` watchdog.

---

## Highlights

| Capability | Engine / API | Verified Hardware Result (MTT S5000 · `mp_31`) |
| --- | --- | --- |
| **Fused Intra-Node TP / SP (`Pull_V2`)** | `TPBuffer` · Engine A (`112–128 CTAs`) | **`2.88×`** (4 MB TP), **`2.59×`** (4 MB SP), **`1.80×`** vs v1 (64 MB SP); bit-exact `0.0` FP32→BF16 AG |
| **Zero-MP Copy Engine Overlap** | `BucketBuffer` · Engine A-CE (`CTAPolicy=ZERO`) | **`100.0%` AR / `97.9%` RS / `100.0%` AG** hidden behind `354.6 TFLOPS` BF16 GEMM (**`1.38×–1.72×`** wall speedup) |
| **Multi-Node ZeRO-3 (`>2 GiB` Safe)** | `BucketBuffer` · Engine B (`8×400G RoCE`) | **`260.0 GB/s`** (16-GPU) & **`261.4 GB/s`** (32-GPU) Flat Multi-Rail Ring at `3.85 GB` (**`1.80×`** vs Hier2D) |
| **Device-Side Multi-Node GDAKI GIN** | `EPBuffer` · Engine C (`GIN_IB_GDAKI`) | **`19.96 μs`** rail barrier · **`43.60 GB/s/GPU`** 64 MB Ring Put (**`1.53×`** vs host Ring P2P) · **`39.82 GB/s/GPU`** World A2A |
| **Release-Acquire Intra LLA2A** | `EPBuffer` · Engine C (`mcclLLA2AHandle`) | **`32.15 μs`** bit-exact 14 KB 8-GPU exchange (fixes MCCL 2.30.4pre torn volatile `v4.u32` reads) |
| **End-to-End 32-GPU DiT Async** | `CommXContext` + `PacedStreamScheduler` | **`7.71 PFLOPS`** on **32× S5000** (**`+7.5%`** vs sync, **`58.0%`** MFU `@415.6T`, `Δack_to=0`, `ΔHWR=0`) |
| **Multi-Node Scaling (8 → 32 GPUs)** | `bench_commx.py` (`1–4` nodes) | Flat Ring RS **`121.9–123.4 GB/s`** (16→32G) · GIN World A2A **`19.15 → 19.17 GB/s`** · `Δack_to=0`, `ΔHWR=0` across 50-iter stress |
| **Fail-Fast Fault Isolation** | `CommWatchdog` (C++ `pthread` + Python) | **16/16** (`2N`) `fsync`'d forensic dumps + deterministic **`rc=124`** abort on `8 s` stall injection (`0 HWR`) |

---

## Architecture Overview

<p align="center">
  <img src="assets/architecture_overview.png" alt="MUSA-CommX v2.1 5-Layer Multi-Engine Architecture" width="100%">
</p>

`commx_musa` separates hardware admission, zero-copy symmetric memory management, four specialized communication engines, and runtime fault resilience into five cleanly layered components:

- **Layer 0 — 12-Gate Admission (`scripts/preflight_12gates.sh`, `scripts/detect_roce_hcas.sh`)**: Verifies MUSA `>= 5.2.0` (`5.2.x` / `5.3.x`), `mtgpu` `srcversion` match, safe `mt_peermem` / `mt_peer_mem` boot order (strictly via `dmesg`/`kern.log` — never touching `/sys/kernel/mm/memory_peers/mt_peermem/*`), 14-link MTLink (`0x3fff`) across **all** local GPUs, per-node dynamic compute-rail 8×400G HCA binding (excluding out-of-band storage NICs, configurable via `COMMX_MUSA_ROCE_SUBNET_REGEX`), `ack_to == 0`, `rnr == 0`, and `HWR == 0`.
- **Layer 1 — `SymMemPool` & `SymWindowArena` (`commx_musa/buffers/allocator.py`, `csrc/runtime/sym_memory.mu`)**: Isolates communication buffers from PyTorch's `expandable_segments:True` VMM allocator via `MUSAPluggableAllocator(commx_mccl_alloc/free)`, enforces C-level MUSA Driver API pointer guards (`commx_validate_device_ptr` via `muPointerGetAttribute` + `muMemGetAddressRange` rejecting host/pinned memory, cross-device mismatches, OOB ranges, and non-zero offsets before `mcclCommWindowRegister(..., MCCL_WIN_COLL_SYMMETRIC)`), preemptively sets `MU_CTX_SYNC_MEMOPS` during `commx_init()`, and pre-resolves `mcclGetLsaDevicePointer` across all local peers.
- **Layer 2 — Four Hybrid C++/MUSA Engines (`csrc/kernels/*.mu`)**: Compiled into a single translation unit (`csrc/commx_api.mu`) for `mp_31` so device kernels inline with zero relocatable-device-code (RDC) overhead, verified by an automated 50-symbol `nm -D` ELF ABI audit.
- **Layer 3 — `PacedStreamScheduler` (`commx_musa/comm/pacer.py`)**: Bounded `musaEvent` credit ring (`credit_window=2, strict_sync=False` for async training overlap; `strict_sync=True` for deterministic serial pacing) preventing `MUSA_USERQ=1` queue-ahead deadlocks.
- **Layer 4 — Dual Watchdog (`commx_musa/comm/watchdog.py`, `csrc/runtime/watchdog.mu`)**: A GIL-free C++ `pthread` polls `mcclCommGetAsyncError` and monotonic heartbeats every 2 s, dumping an `fsync`'d JSON record, raising `SIGUSR1` for Python stack traces, and terminating cleanly with `_exit(124)` even if Python is blocked inside a C extension.

---

## Comparison with General Communication Libraries

General collective stacks (`NCCL`, `MCCL`, `torch.distributed`) are intentionally **hardware-agnostic transport primitives**: they expose standalone `AllReduce` / `AllGather` / `ReduceScatter` / `AlltoAll` calls on top of whatever tensor pointer PyTorch passes in. On MTT S5000 (`mp_31`) multi-node clusters, relying solely on general collectives leaves major compute-overlap, memory-bandwidth, RDMA-latency, and production-reliability gaps. `commx_musa` is a **silicon- and workload-aware communication runtime** built *on top of and alongside* MCCL 2.30.4:

| Dimension | General Collective Stacks (`NCCL` / `MCCL` / `torch.distributed`) | Point-to-Point Xfer Stacks (`MooreThreads/mtucx` + `MooreThreads/mixl`) | `commx_musa` (MUSA-CommX v2.1) |
| --- | --- | --- | --- |
| **Target Hardware & Scope** | Portable across GPUs/fabrics; standalone collective primitives | Host-driven P2P / KV-cache transfer (`UCX` / `NIXL` plug-ins, `musa_copy`, `musa_ipc`, MUSA 5.3.0 Cross-OS Fabric VMM); GPU `.cu` kernels remain CUDA-only | **MTT S5000 (`mp_31`)** across **all 4 training/inference parallelism axes** (TP/SP + ZeRO-3/FSDP + MoE EP + CP Ring) in one shared `CommXContext` |
| **Comm–Compute Fusion** | Unfused (`AllReduce` + separate `Add` + `RMSNorm` / cast kernels → extra HBM traffic & launches) | Host-launched RMA PUT/GET only (no fused compute kernels) | **Fused MT2 `Pull_V2`** (`112–128 CTAs`, `mcclLsaBarrierSession` + `__stcs` + 64-bank SMEM RMSNorm / BF16 GradAccum / FP32→BF16 AG: **`1.55×–2.88×`** faster) |
| **Compute–Comm Overlap** | Collectives consume GPU compute MPs and contend with GEMMs (**`0%`** hiding on S5000) | Asynchronous host-side KV transfer for PD disaggregation | **Zero-MP Hardware Copy Engine (`ACE/CE`)** (`mcclAceCommInitRank`, `CTAPolicy=ZERO`, `priority=-2` stream: **`97.9%–100%`** hidden behind `354.6 TFLOPS` BF16 GEMM, **`1.38×–1.72×`** wall speedup) |
| **Inter-Node RDMA & Topology** | Generic host-launched collectives; uniform HCA config; prone to 32-bit element overflow on `>2 GiB` buckets | Cross-OS MUSA Fabric over MTLink (MUSA 5.3.0); GPU RDMA & GDRCopy marked separate validation | **Flat Multi-Rail Ring** (`260–261 GB/s`, **`1.80×`** vs Hier2D, `int64_t` `>2 GiB` safe) + **device-initiated GDAKI GIN RDMA** (`43.6 GB/s/GPU`, **`1.53×`** vs host P2P; `19.96 μs` barrier) + **Release-Acquire LLA2A** (`32.15 μs`) |
| **Memory Allocator Safety** | Shares PyTorch `expandable_segments:True` VMM allocator (breaks `mcclCommRegister` / IPC offset semantics) | UCM MUSA hooks + `muPointerGetAttributes` / `muMemGetAddressRange` + `MU_CTX_SYNC_MEMOPS` | **`SymMemPool` + `SymWindowArena`** (`mcclMemAlloc` `MemPool`, C-level `commx_validate_device_ptr` host/device/range/zero-offset guard, preemptive `MU_CTX_SYNC_MEMOPS`, pre-resolved 8-peer LSA pointers) |
| **Cluster Hardening & Fault Isolation** | No preflight admission; silent hangs under `MUSA_USERQ=1` or stragglers; unguarded MCCL 2.30.4pre SIGSEGV traps | Opt-in integration probe; notes soak & abnormal-exit recovery out of scope (and `ib_md.c` probes `/sys/kernel/mm/memory_peers/mt_peermem/version` — run Gate 3 first on rebooted nodes!) | **Layer 0 12-Gate Preflight** + **Layer 3 Credit Pacer** + **Layer 4 GIL-free C++ `pthread` Watchdog** (`16/16` forensic dumps, `rc=124`) + **fail-closed guards** for verified MCCL 2.30.4pre bugs |

> **Ecosystem Complementarity (`commx_musa` vs `mtucx` / `mixl`)**: `MooreThreads/mtucx` and `MooreThreads/mixl` target host-driven point-to-point KV-cache / heterogeneous storage transfers (analogous to NVIDIA UCX + NIXL), whereas `commx_musa` targets collective, fused-kernel, and GPU-initiated communication inside distributed training and inference loops. The two stacks are complementary rather than overlapping.

---

## Empirical Hardware Benchmarks

All microbenchmarks below were collected live on **2 nodes × 8× MTT S5000 (16 GPUs)** with `MUSA 5.2.0-server`, `MCCL 2.30.4pre`, and `8× 400 Gb/s RoCEv2` (raw JSON archived in [`benchmarks/bench_16gpu_2node.json`](benchmarks/bench_16gpu_2node.json); 32-GPU 4-node reference in [`benchmarks/bench_32gpu_4node_reference.json`](benchmarks/bench_32gpu_4node_reference.json)).

<p align="center">
  <img src="assets/perf_benchmark.png" alt="MUSA-CommX v2.1 16-GPU Multi-Engine Benchmark Plate" width="100%">
</p>

### 1. Engine A (`TPBuffer`): Intra-Node 8-GPU MT2 Full-Mesh `Pull_V2`

| Operator & Payload | Pull_V2 (112–128 CTAs) | Legacy v1 (56 CTAs) | Unfused MCCL + PyTorch | Speedup vs Unfused | Speedup vs v1 | Verified Max Diff (BF16) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AR + Residual + RMSNorm` (`4 MB TP`) | **0.1356 ms** | 0.1719 ms | 0.3901 ms | **2.88×** | 1.27× | res `0.0156` / norm `0.0469` |
| `AR + Residual + RMSNorm` (`16 MB TP`) | **0.3411 ms** | 0.3456 ms | 0.7097 ms | **2.08×** | 1.01× | res `0.0156` / norm `0.0625` |
| `AR + Residual + RMSNorm` (`64 MB TP`) | **1.1020 ms** | 1.2061 ms | 2.2587 ms | **2.05×** | 1.09× | res `0.0156` / norm `0.0625` |
| `RS + Residual + RMSNorm` (`4 MB SP`) | **0.0991 ms** | 0.1374 ms | 0.2566 ms | **2.59×** | 1.39× | res `0.0078` / norm `0.0313` |
| `RS + Residual + RMSNorm` (`16 MB SP`) | **0.1493 ms** | 0.2232 ms | 0.2952 ms | **1.98×** | 1.49× | res `0.0117` / norm `0.0313` |
| `RS + Residual + RMSNorm` (`64 MB SP`) | **0.3904 ms** | 0.7018 ms | 0.6034 ms | **1.55×** | **1.80×** | res `0.0156` / norm `0.0469` |
| `RS + BF16 GradAccum` (`32 MB`) | **0.1989 ms** | 0.3044 ms | 0.2903 ms | **1.46×** | 1.53× | overwrite **`0.0`** / accum **`0.0`** |
| `RS + BF16 GradAccum` (`64 MB`) | **0.3250 ms** | 0.5467 ms | 0.4331 ms | **1.33×** | 1.68× | overwrite `0.0002` / accum `0.0005` |
| `AG FP32 → BF16` (`32 MB`, `__stcs`) | **0.2464 ms** | — | 0.3012 ms | **1.22×** | — | **bit-exact `0.0`** |

### 2. Engine A-CE (`BucketBuffer`): Zero-MP Copy Engine Overlap Behind BF16 GEMM

Concurrent workload: `4× (4096 × 4096)` BF16 GEMM (`1.5504 ms` solo · **`354.60 TFLOPS`** · `85.32%` of 415.59 TFLOPS muBLAS peak) running simultaneously with 64 MB intra-node collectives:

| 64 MB Collective | Default MCCL + GEMM | ACE/CE Zero-MP + GEMM | Default Hidden % | ACE/CE Hidden % | Overlap Speedup | Max Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **In-Place AllReduce** | 2.6481 ms | **1.5411 ms** | 0.0% | **100.0%** | **1.72×** | `0.0156` |
| **ReduceScatter** | 2.2027 ms | **1.5621 ms** | 0.0% | **97.9%** | **1.41×** | `0.0117` |
| **AllGather** | 2.1264 ms | **1.5415 ms** | 0.0% | **100.0%** | **1.38×** | **bit-exact `0.0`** |

### 3. Engine B (`BucketBuffer`): Multi-Node ZeRO-3 / FSDP (`128 MB – 3.85 GB`, >2 GiB Safe)

| Bucket Size | 16-GPU Flat Ring (AG / RS) | 16-GPU Hier2D (AG / RS) | Flat vs Hier2D | 32-GPU 4-Node Flat Ring (AG / RS) |
| --- | ---: | ---: | ---: | ---: |
| `128 MB` | **146.04 / 142.45 GB/s** (`0.86 ms`) | 107.59 / 100.49 GB/s | **1.36×–1.42×** | 118.19 / 114.11 GB/s |
| `770 MB` | **231.74 / 229.02 GB/s** (`3.27 ms`) | 138.68 / 140.12 GB/s | **1.67×** | 214.83 / 212.10 GB/s |
| `1470 MB` | **248.22 / 245.37 GB/s** (`5.82 ms`) | 141.94 / 144.41 GB/s | **1.75×** | 240.21 / 236.05 GB/s |
| **`3675 MB (3.85 GB)`** | **259.96 / 257.44 GB/s** (`13.90 ms`) | 144.70 / 147.84 GB/s | **1.80×** | **261.36 / 258.84 GB/s** |

### 4. Engine C & Device-Side GDAKI GIN / LLA2A (`EPBuffer`)

| Primitive | Scope & Payload (16 GPUs) | Latency | Throughput / GPU | Verification |
| --- | --- | ---: | ---: | --- |
| `ep.alltoall_bf16` | World 16-GPU · 64 MB | **1.321 ms** | **47.64 GB/s** busbw | Exact + P2P guard verified |
| `ep.alltoallv_bf16` | World 16-GPU · 5.24 MB skewed | **0.369 ms** | Zero-padding grouped Send/Recv | Exact |
| `ep.ring_p2p_bf16` | World 16-GPU · 64 MB KV relay | 2.359 ms | 28.45 GB/s unidir | Exact |
| `ep.gin_ring_put` (**GDAKI**) | Cross-Node Rail · 64 MB | **1.539 ms** | **43.60 GB/s** unidir (**1.53×** vs Host P2P) | Bit-exact `int32` |
| `ep.gin_alltoall` (**GDAKI Rail**) | Cross-Node Rail · 16 MB/node | **0.447 ms** | **37.53 GB/s** busbw | Bit-exact `int32` |
| `ep.gin_alltoall` (**GDAKI World**) | World 16-GPU · 32 MB (`2 MB/rank`) | **0.790 ms** | **39.82 GB/s** busbw | Bit-exact `int32` |
| `ep.gin_barrier` (**GDAKI**) | Rail / World hardware barrier | **19.96 μs** / 250.99 μs | Zero CPU launch | Verified |
| `ep.lla2a_alltoall_u64` | Intra-Node 8-GPU · 14 KB (14 CTAs) | **32.15 μs** | Release-Acquire ordered | Bit-exact `uint64` |

### 5. Verified Endurance & Watchdog Fault Injection (`Gate-Stress` & `Gate-WD`)

- **Mixed-Engine Endurance ([`benchmarks/bench_16gpu_2node.json`](benchmarks/bench_16gpu_2node.json))**: `50` consecutive mixed iterations combining Engine A `64 MB SP`, Engine A-CE `64 MB AR/RS/AG`, Engine B `512 MB ZeRO-3 AG+RS`, Engine C `64 MB A2A/A2Av/RingP2P`, and GDAKI GIN Rail+World RDMA completed in `0.697 s` (`13.94 ms/iter`) with **`total_roce_ack_to_delta = 0`** and **`HWR Event Count = 0`**.
- **Watchdog Stall Injection ([`benchmarks/bench_watchdog_fault_inject.json`](benchmarks/bench_watchdog_fault_inject.json))**: Rank 15 injected a 60 s stall before a collective with `timeout_sec=8.0`. All **16/16 ranks** flushed `fsync`'d forensic dumps (`step=78, bucket=4, phase=fault_inject_stalled_bucket`, HBM, GPU HWR, RoCE `ack_to` delta, full Python stacks) and exited cleanly with **`exitcode=124`** (both C++ `pthread` and Python watchdogs confirmed active, zero leftover processes, zero GPU HWR).

---

## Multi-Node & End-to-End Scaling

<p align="center">
  <img src="assets/scaling_and_endurance.png" alt="16/32-GPU Scaling and End-to-End Training on MTT S5000" width="100%">
</p>

Production 100-step large-scale Video DiT training runs ([`benchmarks/e2e_training_32gpu.json`](benchmarks/e2e_training_32gpu.json)) demonstrate how removing synchronous queue stalls (`credit_window=2, strict_sync=0`) and eliminating serial synchronization bottlenecks boosts sustained 4-node (32× MTT S5000) compute utilization:

| Configuration | GPUs (Nodes) | Mean Step Time | Throughput (`samples/s` · `ktok/s`) | Cluster Compute | MFU (`@415.6T`) | Peak HBM | `Δack_to` / `ΔHWR` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync Baseline (`strict_sync=1`) | 32 (4) | 22.116 s | 1.447 · 37.98 | 7.208 PFLOPS | 54.20% | 32.68 GiB | `0` / `0` |
| **CommX v2.1 Async (`credit_window=2`)** | **32 (4)** | **20.568 s** | **1.556** (**+7.5%**) · **40.70** | **7.712 PFLOPS** | **57.99%** | 62.69 GiB | `0` / `0` |

> **32-GPU Async vs Sync Gain**: **`+7.5%`** sustained throughput (`22.116 → 20.568 s/step`) · **`241.0 TFLOPS/GPU`** (`57.99%` MFU `@415.6T`) · **`4/4` nodes `rc=0`**, `Δack_to=0`, `ΔHWR=0`.

### Homogeneous Multi-Node Scaling Sweep (8 → 16 → 32 GPUs · 1–4 Nodes)

To isolate scaling behavior from fabric heterogeneity, we executed a homogeneous sweep (**8 → 16 → 32 GPUs**, `--stress-iters 50`) across 1–4 MTT S5000 nodes (raw JSONs archived in [`benchmarks/scaling_8gpu_1node.json`](benchmarks/scaling_8gpu_1node.json)–[`benchmarks/scaling_32gpu_4node.json`](benchmarks/scaling_32gpu_4node.json)):

<p align="center">
  <img src="assets/scaling_laws_8_to_32gpu.png" alt="Multi-Node Scaling Sweep from 8 to 32 MTT S5000 GPUs" width="100%">
</p>

| Scale (Nodes) | Engine A `Pull_V2` (`4M TP`) | Engine A-CE (`AR` Hide) | Engine B `128M` (`AG` Flat / H2D) | Engine B `1.47G` (`RS` Flat) | Engine B `3.85G` (`AG / RS` Flat) | `CP Ring` / `GIN Put 64M` | `GIN Rail A2A 4M` / `Barrier` | `GIN World A2A 1M` / `Barrier` | `Gate-Stress` 50 iters (`ack_to`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **8 GPUs** (`1N`) | **3.69×** | **94.0%** | 155.1 / — GB/s | **224.9 GB/s** | 222.8 / 229.3 GB/s | 33.8 / — GB/s | — | — | **9.6 ms/it** (`0`) |
| **16 GPUs** (`2N`) | **3.83×** | **92.1%** | 101.3 / 81.7 GB/s | **123.4 GB/s** | 121.0 / 124.0 GB/s | 20.4 / 12.4 GB/s | 11.6 GB/s · **19.3 μs** | **19.15 GB/s** · 245.8 μs | **25.6 ms/it** (`0`) |
| **32 GPUs** (`4N`) | **3.77×** | **91.3%** | 98.8 / 76.6 GB/s | **121.9 GB/s** | 116.7 / 124.5 GB/s | 20.8 / **14.9 GB/s** | **19.6 GB/s** · **50.0 μs** | **19.17 GB/s** · 504.7 μs | **33.4 ms/it** (`0`) |

Key scaling takeaways from 8 → 32 GPUs:
- **Zero-Drop Large-Bucket ZeRO-3 Scaling (`770 MB – 3.85 GB`)**: Flat Multi-Rail Ring remains virtually flat from 16 to 32 GPUs (**`123.4 → 121.9 GB/s`** on `1.47 GB` RS; **`116.7 / 124.5 GB/s`** vs Hier2D on `3.85 GB`) while outperforming `Hier2D` across every tested bucket size (`128 MB – 3.85 GB`).
- **Near-Ideal GDAKI GIN RDMA Scaling**: Full-mesh `GIN World AlltoAll` (`1 MB/rank`) holds **100% scaling efficiency** from 16 to 32 GPUs (`19.15 → 19.17 GB/s/GPU`), while `GIN Rail AlltoAll` (`4 MB/node`) rises from `11.6 → 19.6 GB/s/GPU` and `GIN Rail Ring Put` (`64 MB`) climbs from `12.4 → 14.9 GB/s/GPU`. Hardware `GIN Rail Barrier` scales linearly with hop count (`19.3 → 50.0 μs`), and intra-node `LLA2A` stays invariant at **`31.8–32.4 μs`**.
- **Watchdog Fault Isolation ([`benchmarks/bench_watchdog_fault_inject.json`](benchmarks/bench_watchdog_fault_inject.json))**: Injecting a 60 s stall on rank 15 across 2 nodes (`timeout_sec=8.0`) produced **16/16 `fsync`'d forensic dumps**, deterministic **`rc=124`** exits, zero hung containers, and **`HWR Event Count = 0`** across all nodes.

---

## Quick Start

### 1. Run 12-Gate Cluster Preflight

```bash
bash scripts/preflight_12gates.sh --nodes node0,node1 --check-mount /shared
```

### 2. Compile `libmusa_commx.so` (`mp_31`) & Verify ELF ABI

```bash
# Inside an MTT S5000 MUSA 5.2.0 container:
bash build.sh          # compiles csrc/commx_api.mu -> commx_musa/libmusa_commx.so + 50-symbol nm -D audit
# Or install editable for development (DeepEP-style):
bash develop.sh
```

### 3. Modular Buffer API (DeepEP-Style Shared Context)

```python
import torch, torch_musa, torch.distributed as dist
from commx_musa import (
    CommXContext, TPBuffer, BucketBuffer, EPBuffer, check_mccl_so, DOMAIN_WORLD,
)

# Verify single consistent libmccl.so mapping before creating communicators
check_mccl_so(strict=True)

with CommXContext.from_process_group(
    build_hier=True,
    enable_mt2_ipc=True,
    mt2_arena_mb=128,
    enable_ace_ce=True,
    enable_world_gin=True,
    enable_intra_lla2a=True,
    credit_window=2,
    strict_sync=False,
) as ctx:
    tp = TPBuffer(ctx=ctx)         # Engine A: MT2 Full-Mesh Pull_V2
    bucket = BucketBuffer(ctx=ctx) # Engine B (ZeRO-3) + Engine A-CE (Zero-MP Copy Engine)
    ep = EPBuffer(ctx=ctx)         # Engine C (MoE A2A/v, CP Ring) + LLA2A + GDAKI GIN

    # Engine A: Fused AllReduce/ReduceScatter + Residual + SMEM RMSNorm
    partial, partial_ptrs = tp.alloc_sym_tensor((2048, 4096), torch.bfloat16)
    res_o, res_ptrs = tp.alloc_sym_tensor((2048, 4096), torch.bfloat16, zero=True)
    nrm_o, nrm_ptrs = tp.alloc_sym_tensor((2048, 4096), torch.bfloat16, zero=True)
    tp.allreduce_residual_rmsnorm(partial_ptrs, res_in, gamma, res_ptrs, nrm_ptrs, sp_sharded_out=True)

    # Engine A-CE: Zero-MP Copy Engine collective overlapped with compute stream
    ce_buf, _ = bucket.alloc_ce_tensor(32 * 1024 * 1024, torch.bfloat16)
    bucket.ce_allreduce_bf16(ce_buf)

    # Engine B: Multi-Node 8x400G Flat Multi-Rail Ring ZeRO-3 (>2 GiB safe)
    bucket.allgather_bf16(full_param, shard_param, domain=DOMAIN_WORLD)
    bucket.reducescatter_sum_bf16(shard_grad, full_grad, domain=DOMAIN_WORLD)

    # Engine C: Hardware GDAKI GIN RDMA Ring Put (zero CPU launch)
    gin_src, src_win = ep.alloc_world_win_tensor(16 * 1024 * 1024, torch.int32)
    gin_dst, dst_win = ep.alloc_world_win_tensor(16 * 1024 * 1024, torch.int32, zero=True)
    ep.gin_ring_put(src_win, dst_win, 64 * 1024 * 1024, dst_peer=(ctx.node_rank + 1) % ctx.num_nodes, rail_only=True)
```

### 4. Unified Single-Object Facade (`MusaCommX`)

For training loops that prefer a single unified communicator handle wrapping all engines:

```python
from commx_musa import MusaCommX

comm = MusaCommX(rank, world, local_rank, device, enable_ace_ce=True, credit_window=2, strict_sync=False)
comm.arm_watchdog(step=step, phase="bwd_zero3")
comm.reducescatter_sum_bf16(shard_grad, full_grad)
comm.drain()
```

### 5. Run Multi-Node Benchmarks & Per-Domain Tests

```bash
export COMMX_MUSA_IMAGE="<your-musa-5.2-pytorch-image>"

# Full 7-gate hardware verification & JSON benchmark (per-node dynamic MCCL_IB_HCA!)
# Pass `--gpu-passthrough mthreads` on clusters where Docker defaults to mthreads-container-runtime
bash scripts/run_multinode.sh \
  --nodes node0,node1 \
  --master-port 29661 \
  -- scripts/bench_commx.py --stress-iters 50 --sanitize-hosts --out-json benchmarks/bench_16gpu_2node.json

# Offline negative-control unit tests (zero GPU required)
python3 -m unittest discover -s tests/unit -v

# Hardware C-level pointer guard & device capability verification (1+ GPU, MUSA_LAUNCH_BLOCKING=1)
MUSA_LAUNCH_BLOCKING=1 python3 tests/buffer/test_pointer_guards.py

# Individual DeepEP-style per-domain distributed tests
bash scripts/run_multinode.sh --nodes node0,node1 -- tests/buffer/test_allocation.py
bash scripts/run_multinode.sh --nodes node0,node1 -- tests/tp/test_mt2_fused.py
bash scripts/run_multinode.sh --nodes node0,node1 -- tests/bucket/test_zero3_bucket.py
bash scripts/run_multinode.sh --nodes node0,node1 -- tests/bucket/test_ace_overlap.py
bash scripts/run_multinode.sh --nodes node0,node1 -- tests/ep/test_ep_and_cp_ring.py
bash scripts/run_multinode.sh --nodes node0,node1 -- tests/ep/test_gin_and_lla2a.py
bash scripts/run_multinode.sh --nodes node0,node1 -- tests/runtime/test_stress_endurance.py
bash scripts/run_multinode.sh --nodes node0,node1 -- tests/runtime/test_watchdog_fault_inject.py --timeout-sec 8
```

---

## Key Kernel, Compiler & MCCL 2.30.4 Optimizations

1. **Pull_V2 Low-Register Streaming + Official `mcclLsaBarrierSession`**: Replaced custom 56-CTA flag barriers (~5.8 μs) and `uint4[8]` register arrays with `mcclLsaBarrierSession<mcclCoopCta>` (~2.3 μs) + `#pragma unroll 1` peer loops (zero spill) scaled to **112–128 CTAs** (~2 CTAs/MP saturating all 60 MPs on `mp_31`), plus `__stcs` streaming remote stores and 64-bank SMEM row caching.
2. **Zero-MP Copy Engine (`mcclAceCommInitRank`)**: Dedicates an ACE intra-node communicator (`CTAPolicy=ZERO`) on a `priority=-2` stream backed by `MCCL_WIN_COLL_SYMMETRIC` windows, freeing 100% of MP compute units for concurrent BF16 GEMMs (`97.9%–100.0%` hiding vs `0%` on default MCCL).
3. **Flat Multi-Rail Ring Over 8×400G 1:1 MPB**: Empirical sweeping (`128 MB – 3.85 GB`) proves Flat Multi-Rail Ring outperforms Hierarchical 2D by **`1.36×–1.80×`** (`260–261 GB/s` vs `136–148 GB/s`) by pipelining all 8 NICs continuously instead of serializing intra-node and inter-node phases.
4. **Release-Acquire LLA2A Ordering**: Works around MCCL 2.30.4pre's torn `st.volatile.v4.u32` (four 32-bit ops without `__threadfence_system`) via explicit payload-before-epoch release fences and volatile acquire polling.
5. **Hardware GDAKI GIN Hardening**:
   - Explicitly increments monotonic signal shadows (`getSignalShadowPtr()` + `waitSignal()`) to replace stubbed `increaseSignalShadow()`.
   - Leaves `req.ginTrafficClass` untouched and enforces `MCCL_IB_SL=0` + `MCCL_DMABUF_ENABLE=0` to prevent mlx5 `init2rtr` syndrome `0xa3af1`.
   - **Container `libmlx5.so` Fail-Closed Guard**: MCCL 2.30.4pre's `doca_verbs_wrapper_init_once` calls `dlopen("libmlx5.so")` without the `.1` suffix and jumps to a `NULL` `mlx5dv_devx_alloc_uar` pointer when minimal containers only ship `libmlx5.so.1`. `configure_gdaki_env()` checks `libmlx5.so` explicitly before GIN init, and `scripts/run_multinode.sh` links container-native `libmlx5.so -> libmlx5.so.1` automatically.
   - **Non-Power-of-2 Guard**: Rejects `MCCL_GIN_CONNECTION_FULL` on non-power-of-2 node counts (`rc=-2003`) before MCCL's internal SIGSEGV, guiding callers to `rail_only=True`.
   - **Cross-Node P2P/A2A Guard**: Fails closed if `MCCL_LOCAL_REGISTER=1` and `MCCL_NET_GDR_READ=1` are combined across nodes (prevents MCCL 2.30.4 proxy SIGSEGV).

<details>
<summary><b>Environment Variables Reference (Click to Expand)</b></summary>

| Variable | Default | Purpose |
| --- | --- | --- |
| `COMMX_MUSA_LIB` | Auto-resolved | Explicit path to `libmusa_commx.so` |
| `COMMX_MUSA_IMAGE` | Required for `run_multinode.sh` | Container image for multi-node launcher (or pass `--image`) |
| `COMMX_MUSA_ROCE_SUBNET_REGEX` | `\b172\.[1-9]1\.(\d+)\.\d+/` | Regex selecting compute RoCE rail interfaces (excludes storage NICs) |
| `COMMX_MUSA_CREDIT_WINDOW` | `1` (`2` async) | Bounded `musaEvent` credit ring depth in `PacedStreamScheduler` |
| `COMMX_MUSA_STRICT_SYNC` | `1` if `MUSA_USERQ=1` else `0` | `0` enables async pipelining (`credit_window=2`); `1` forces per-op event sync |
| `COMMX_MUSA_ACE_CE` | `0` | Enable intra-node Zero-MP Copy Engine communicator by default |
| `COMMX_MUSA_GIN` | `0` | Enable multi-node GDAKI GIN device communicator by default |
| `COMMX_MUSA_WATCHDOG_SEC` | `300` | Heartbeat stall timeout before C++/Python watchdog triggers `rc=124` |
| `COMMX_MUSA_WATCHDOG_POLL_SEC` | `5.0` | Python forensic monitor polling interval (C++ `pthread` polls every `2.0 s`) |
| `MCCL_IB_HCA` | Per-node dynamic | Computed independently per host via `scripts/detect_roce_hcas.sh` |
| `MCCL_LOCAL_REGISTER` | **`0`** (mandatory) | Must stay `0` when `MCCL_NET_GDR_READ=1` on multi-node P2P/A2A (guarded fail-closed) |
| `MCCL_NET_GDR_READ` | `1` | Enables GPUDirect RDMA reads over `mt_peermem` |
| `MCCL_BUFFSIZE` | `33554432` | 32 MB ring buffer size optimal for large ZeRO-3 buckets |
| `MCCL_IB_QPS_PER_CONNECTION` / `SPLIT_DATA` | `4` / `1` | Multi-QP striping across 400 Gb/s RoCEv2 rails |
| `MCCL_IB_SL` / `MCCL_IB_TC` / `GID_INDEX` | `0` / `106` / `3` | RoCEv2 lossless DSCP/ECN traffic class without IB SL conflict |
| `MCCL_DMABUF_ENABLE` / `MCCL_GIN_TYPE` | `0` / `3` | Required for hardware `GIN_IB_GDAKI` on MCCL 2.30.4pre |

</details>

---

## Tested Platform, Limitations & Roadmap

- **Verified Stack**: Moore Threads **MTT S5000 (`mp_31`, 60 MPs, 80 GiB HBM3e)**, **MUSA `5.2.0-server`**, **MCCL `2.30.4pre`**, PyTorch `2.9.1+musa5.2.0`, 14-link MT2 intra-node Full-Mesh + `8×400 Gb/s` RoCEv2 (1:1 MPB).
- **Known Scope Boundaries**:
  - Hardware benchmarks and fail-closed MCCL guards are validated on MUSA `5.2.0`; **MUSA `5.3.0`** (including Cross-OS MUSA Fabric VMM over MTLink introduced in `MooreThreads/mtucx` & `MooreThreads/mixl`) is accepted by `preflight_12gates.sh` (`>= 5.2.0`, `mt_peermem` / `mt_peer_mem`) and `MCCL_DMABUF_ENABLE` can be explicitly opted in, but end-to-end MUSA `5.3.0` cluster validation is pending hardware access.
  - `commx_musa` focuses on collective, fused-kernel, and GPU-initiated training/inference communication over MCCL; heterogeneous host/storage/KV-cache transfer in disaggregated serving is better paired with `MooreThreads/mixl` + `MooreThreads/mtucx` (note: run Layer 0 Gate 3 before launching `mtucx` on rebooted nodes to avoid `mt_peermem` sysfs Oops).
- **Roadmap**: MUSA `5.3.0` Fabric VMM (`MU_MEM_HANDLE_TYPE_FABRIC`) evaluation, dynamic `libmtml.so` telemetry fallback alongside `/proc/driver/musa`, and optional `mixl`/`mtucx` interoperability for PD-disaggregated serving.

---

## Repository Layout

```text
commx_musa/
├── LICENSE                          # Apache-2.0
├── NOTICE                           # Attribution & non-redistribution notice
├── README.md                        # Documentation, benchmarks & architecture guide
├── pyproject.toml                   # PEP 621 package metadata
├── setup.py                         # Native build hook + Python package installer
├── build.sh                         # mp_31 mcc single-TU build + 50-symbol ELF ABI audit
├── develop.sh / install.sh          # DeepEP-style editable & release installation scripts
├── .github/                         # CI workflow & issue templates
├── assets/                          # Publication-grade PNG figures (from benchmarks/*.json)
│   ├── architecture_overview.png
│   ├── perf_benchmark.png
│   ├── scaling_and_endurance.png
│   └── scaling_laws_8_to_32gpu.png
├── benchmarks/                      # Archived empirical hardware JSON reports
│   ├── bench_16gpu_2node.json
│   ├── bench_32gpu_4node_reference.json
│   ├── bench_watchdog_fault_inject.json
│   ├── e2e_training_32gpu.json
│   └── scaling_{8,16,32}gpu_{1,2,4}node.json
├── csrc/                            # Modular C++/MUSA runtime & device kernels
│   ├── commx_api.mu                 # Single-TU aggregator (zero RDC link overhead)
│   ├── runtime/
│   │   ├── commx_common.h           # Handle, domains, error macros
│   │   ├── mccl_context.mu          # World / Intra / 8-Rail / ACE / IntraDev / GIN lifecycle
│   │   ├── sym_memory.mu            # Pluggable mcclMemAlloc, C pointer guards, SymWindow/LSA
│   │   └── watchdog.mu              # GIL-free C++ pthread async-error + heartbeat watchdog
│   └── kernels/
│       ├── mt2_fused.mu             # Engine A: Pull_V2 (112–128 CTAs) + legacy v1
│       ├── ep_gin_lla2a.mu          # Engine C-Device: Release-Acquire LLA2A & GDAKI GIN
│       ├── rdma_bucket.mu           # Engine B / A-CE / C host MCCL collectives
│       └── vec_helpers.mu           # 64-bit vectorized fp32->bf16, bf16 add, f32 scale
├── commx_musa/                      # DeepEP-style modular Python package
│   ├── __init__.py                  # Public API exports + check_mccl_so()
│   ├── compat.py                    # Unified single-object MusaCommX facade
│   ├── buffers/
│   │   ├── allocator.py             # Layer 1 SymMemPool & plan_hbm_budget()
│   │   ├── base.py                  # BufferBase (shared or owned CommXContext)
│   │   ├── tp.py                    # Engine A: TPBuffer
│   │   ├── bucket.py                # Engine B & A-CE: BucketBuffer
│   │   └── ep.py                    # Engine C & GDAKI GIN: EPBuffer
│   ├── comm/
│   │   ├── handle.py                # ctypes ABI loader & CommXContext
│   │   ├── allocator.py             # Core SymMemPool implementation
│   │   ├── pacer.py                 # Layer 3 PacedStreamScheduler
│   │   └── watchdog.py              # Layer 4 CommWatchdog
│   └── utils/
│       ├── env.py                   # Env parser, fail-closed P2P/GDAKI guards, check_mccl_so()
│       └── telemetry.py             # Safe compute-rail HCA & ack_to / HWR telemetry
├── scripts/
│   ├── detect_roce_hcas.sh          # Per-node dynamic 8x400G compute-rail HCA discovery
│   ├── preflight_12gates.sh         # Layer 0 12-Gate cluster admission check (>=5.2, all-GPU MTLink)
│   ├── run_multinode.sh             # Multi-node Docker + torchrun launcher (per-node HCA!)
│   ├── bench_commx.py               # 7-Gate hardware verification & JSON benchmark suite
│   └── generate_charts.py           # Reproducible matplotlib figure generator
└── tests/                           # Offline negative controls + per-domain distributed tests
    ├── utils.py
    ├── unit/test_guards_and_negative.py
    ├── buffer/{test_allocation.py,test_pointer_guards.py}
    ├── tp/test_mt2_fused.py
    ├── bucket/{test_zero3_bucket.py,test_ace_overlap.py}
    ├── ep/{test_ep_and_cp_ring.py,test_gin_and_lla2a.py}
    └── runtime/{test_stress_endurance.py,test_watchdog_fault_inject.py}
```

## License

Licensed under the [Apache License 2.0](LICENSE) — see [NOTICE](NOTICE) for third-party non-redistribution terms.
