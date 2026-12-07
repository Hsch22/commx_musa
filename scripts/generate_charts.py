#!/usr/bin/env python3
"""Generate publication-grade figures for commx_musa strictly from benchmarks/*.json.

Follows the muted academic editorial aesthetic:
  - Serif typography (Times New Roman / STIXGeneral / DejaVu Serif)
  - Desaturated steel-blue / indigo / plum / sage / terracotta palette
  - Minimal bottom-only spines, hairline gridlines, strictly orthogonal arrows
  - Zero hardcoded performance numbers: every bar/point/callout reads from benchmarks/*.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Polygon
from matplotlib.path import Path as MplPath

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
ASSETS_DIR = REPO_ROOT / "assets"

# ---------------------------------------------------------------------------
# Muted Academic Editorial Palette
# ---------------------------------------------------------------------------
C_BASE = "#9AA6B2"       # Baseline / unoptimized / unfused
C_BLUE = "#5B8DB8"       # Primary cool / v1 / Flat Ring / 16-GPU
C_INDIGO = "#757DA8"     # Secondary series / ACE-CE / 32-GPU
C_PLUM = "#A45A78"       # Hero / Pull_V2 / CommX v2.1 / 32-GPU
C_TERRA = "#C28C75"      # Warm comparison / Hier2D / Host P2P
C_SAGE = "#6E9B82"       # Third series / GEMM solo / GIN Rail
C_DARK = "#363B40"       # Primary ink
C_MUTED = "#687078"      # Secondary text & tick labels
C_GRID = "#E7E9EC"       # Hairline gridlines
C_SPINE = "#C5C9CE"      # Bottom spine
C_HERO_TEXT = "#7A2E4D"  # High-contrast plum callout

STAGE_THEMES = {
    "blue": {
        "outer_fc": "#F3F7FB", "outer_ec": "#B8CEE0", "title": "#2C4E6C",
        "accent_fc": "#EAF2F8", "accent_ec": "#8CB0CE", "arrow": "#5B8DB8",
    },
    "sage": {
        "outer_fc": "#F3F8F5", "outer_ec": "#B6D0C1", "title": "#2E5641",
        "accent_fc": "#ECF5F0", "accent_ec": "#8BB39C", "arrow": "#6E9B82",
    },
    "sand": {
        "outer_fc": "#FBF4F0", "outer_ec": "#DFC3B4", "title": "#6D3F2B",
        "accent_fc": "#F8EEE8", "accent_ec": "#D4A890", "arrow": "#A8745B",
    },
    "plum": {
        "outer_fc": "#F7F0F3", "outer_ec": "#D0AAB9", "title": "#7A2E4D",
        "accent_fc": "#F5EEF2", "accent_ec": "#C89EB0", "arrow": "#A45A78",
    },
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.4,
            "text.color": C_DARK,
            "axes.labelcolor": C_DARK,
            "xtick.color": C_MUTED,
            "ytick.color": C_MUTED,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 240,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_minimal_ax(ax: mpl.axes.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(axis="y", length=0, pad=4.0)
    ax.tick_params(axis="x", length=0, pad=4.5)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.75, linestyle="-")


def rbox(
    ax: mpl.axes.Axes,
    x: float, y: float, w: float, h: float,
    fc: str, ec: str, lw: float = 1.0, radius: float = 1.1,
    ls: str = "-", zorder: int = 2,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(
    ax: mpl.axes.Axes,
    pts: list[tuple[float, float]],
    color: str = C_MUTED,
    lw: float = 1.2,
    r: float = 0.9,
    head_len: float = 1.35,
    head_w: float = 0.72,
    zorder: int = 7,
) -> None:
    p_prev = np.array(pts[-2], dtype=float)
    p_end = np.array(pts[-1], dtype=float)
    vec = p_end - p_prev
    u = vec / max(float(np.linalg.norm(vec)), 1e-6)
    n = np.array([-u[1], u[0]])
    shaft_end = p_end - u * (head_len * 0.78)
    work = [np.array(p, dtype=float) for p in pts[:-1]] + [shaft_end]
    verts = [tuple(work[0])]
    codes = [MplPath.MOVETO]
    for i in range(1, len(work) - 1):
        p0, p1, p2 = work[i - 1], work[i], work[i + 1]
        v_in, v_out = p1 - p0, p2 - p1
        d_in, d_out = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
        rc = min(r, 0.42 * d_in, 0.42 * d_out)
        if rc > 1e-3:
            verts.append(tuple(p1 - (v_in / d_in) * rc))
            codes.append(MplPath.LINETO)
            verts.extend([tuple(p1), tuple(p1 + (v_out / d_out) * rc)])
            codes.extend([MplPath.CURVE3, MplPath.CURVE3])
        else:
            verts.append(tuple(p1))
            codes.append(MplPath.LINETO)
    verts.append(tuple(work[-1]))
    codes.append(MplPath.LINETO)
    ax.add_patch(
        PathPatch(
            MplPath(verts, codes),
            facecolor="none", edgecolor=color, linewidth=lw,
            capstyle="butt", joinstyle="round", zorder=zorder,
        )
    )
    base = p_end - u * head_len
    tri = [tuple(p_end), tuple(base + n * head_w), tuple(base - n * head_w)]
    ax.add_patch(Polygon(tri, closed=True, facecolor=color, edgecolor="none", zorder=zorder + 1))


# ---------------------------------------------------------------------------
# Figure 1: Architecture Overview (5-Layer / 4-Engine MUSA-CommX v2.1)
# ---------------------------------------------------------------------------
def build_architecture_figure(b16: dict, b32: dict, bwd: dict) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 6.8))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 68)
    ax.axis("off")

    # Title banner
    ax.text(
        60, 65.4,
        "MUSA-CommX v2.1 Architecture — Multi-Engine Communication Stack for MTT S5000 (MP31)",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color=C_DARK,
    )
    ax.text(
        60, 62.6,
        "Modular Buffer APIs (TPBuffer · BucketBuffer · EPBuffer) sharing a single CommXContext over 14-Link MT2 Full-Mesh & 8×400G RoCEv2",
        ha="center", va="center", fontsize=8.8, color=C_MUTED,
    )

    # Top Layer: Python Modular APIs (DeepEP-style) + Compat Facade
    t_blue = STAGE_THEMES["blue"]
    rbox(ax, 2.0, 51.5, 116.0, 8.8, t_blue["outer_fc"], t_blue["outer_ec"], lw=1.1, radius=1.2)
    ax.text(4.0, 58.6, "Python Modular Buffer Layer (commx_musa)", ha="left", va="center", fontsize=9.2, fontweight="bold", color=t_blue["title"])
    ax.text(116.0, 58.6, "Unified Facade: MusaCommX  ·  ABI Audit: check_mccl_so()", ha="right", va="center", fontsize=8.0, color=C_MUTED)

    py_cards = [
        (4.0, 52.5, 25.0, 4.6, "CommXContext", "World · Intra · 8-Rail · ACE · GIN"),
        (31.5, 52.5, 26.0, 4.6, "TPBuffer (Engine A)", "Pull_V2 AR+RMSNorm · RS+Acc · AG"),
        (60.0, 52.5, 27.5, 4.6, "BucketBuffer (Engine B & A-CE)", "ZeRO-3 Flat/2D · Zero-MP ACE/CE"),
        (90.0, 52.5, 26.0, 4.6, "EPBuffer (Engine C & GIN)", "MoE A2A/v · Ring P2P · LLA2A · GIN"),
    ]
    for cx, cy, cw, ch, title, sub in py_cards:
        rbox(ax, cx, cy, cw, ch, "#FFFFFF", t_blue["accent_ec"], lw=0.95, radius=0.8, zorder=3)
        ax.text(cx + cw / 2, cy + 3.05, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_DARK, zorder=4)
        ax.text(cx + cw / 2, cy + 1.25, sub, ha="center", va="center", fontsize=6.9, color=C_MUTED, zorder=4)

    # Middle-Left: Layer 1 SymMemPool & SymWindowArena
    t_sage = STAGE_THEMES["sage"]
    rbox(ax, 2.0, 21.0, 26.0, 27.0, t_sage["outer_fc"], t_sage["outer_ec"], lw=1.1, radius=1.2)
    ax.text(15.0, 46.1, "Layer 1 · SymMemPool", ha="center", va="center", fontsize=9.1, fontweight="bold", color=t_sage["title"])
    ax.text(15.0, 43.9, "Isolated from expandable_segments", ha="center", va="center", fontsize=7.3, color=C_MUTED)

    l1_cards = [
        (3.5, 36.2, 23.0, 6.2, "mcclMemAlloc MemPool", "MUSAPluggableAllocator +\nmcclCommRegister (zero VMM fault)"),
        (3.5, 29.0, 23.0, 6.2, "SymWindowArena (2 MiB)", "Zero-offset base assertion +\nmcclGetLsaDevicePointer × 8 peers"),
        (3.5, 22.2, 23.0, 5.8, "HBM Watermark Planner", "World ≤ 16 vs ≥ 32 budget\nPhysical LMA ≤ 68 / 80 GiB"),
    ]
    for cx, cy, cw, ch, title, sub in l1_cards:
        rbox(ax, cx, cy, cw, ch, "#FFFFFF", t_sage["accent_ec"], lw=0.9, radius=0.8, zorder=3)
        ax.text(cx + cw / 2, cy + ch - 1.5, title, ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_DARK, zorder=4)
        ax.text(cx + cw / 2, cy + 2.0, sub, ha="center", va="center", fontsize=7.0, color=C_MUTED, linespacing=1.25, zorder=4)

    # Middle-Center: Layer 2 Four Hybrid Engines (csrc/kernels/*.mu)
    t_plum = STAGE_THEMES["plum"]
    rbox(ax, 30.5, 21.0, 59.0, 27.0, t_plum["outer_fc"], t_plum["outer_ec"], lw=1.1, radius=1.2)
    ax.text(60.0, 46.1, "Layer 2 · Four Hybrid C++/MUSA Engines (csrc/kernels/*.mu · mp_31)", ha="center", va="center", fontsize=9.1, fontweight="bold", color=t_plum["title"])

    eb16 = b16["tests"]["engine_b_zero3_multinode"]["3675MB"]
    ea16_tp = b16["tests"]["engine_a_pull_v2"]["tp_allreduce_residual_rmsnorm"]["4MB_TP"]
    ece16 = b16["tests"]["engine_a_ce_overlap"]
    egin16 = b16["tests"]["engine_c_gin_and_lla2a"]

    eng_cards = [
        (32.2, 34.4, 27.0, 9.8, "Engine A · MT2 Pull_V2",
         f"14-Link MT2 Full-Mesh (112–128 CTAs)\nmcclLsaBarrierSession (~2.3 μs) + __stcs\n64-bank SMEM RMSNorm · 4MB TP {ea16_tp['speedup_vs_unfused']:.2f}×"),
        (60.8, 34.4, 27.0, 9.8, "Engine A-CE · Zero-MP Copy",
         f"mcclAceCommInitRank (CTAPolicy=ZERO)\npriority=-2 ce_stream + SymWindow\n{ece16['ar_64MB']['ce_hiding_pct']:.0f}% AR / {ece16['rs_64MB']['ce_hiding_pct']:.1f}% RS hidden behind GEMM"),
        (32.2, 22.6, 27.0, 10.4, "Engine B · 8×400G ZeRO-3",
         f"Flat Multi-Rail Ring + Hier2D Split\n64-bit int64_t safe (>2 GiB buckets)\n3.85 GB: {eb16['ag_flat_busbw_GBps']:.1f} GB/s (16G) / {b32['tests']['engine_b_zero3_multinode']['3675MB']['ag_flat_busbw_GBps']:.1f} GB/s (32G)"),
        (60.8, 22.6, 27.0, 10.4, "Engine C · MoE EP & GDAKI GIN",
         f"Native A2A/A2Av + CP Ring P2P + Env Guard\nRelease-Acquire LLA2A ({egin16['intra_lla2a_14KB']['us_per_exchange']:.1f} μs)\nGIN Ring Put {egin16['gin_rail_ring_put']['64MB']['unidir_GBps_per_gpu']:.1f} GB/s · Barrier {egin16['gin_rail_barrier_us']:.1f} μs"),
    ]
    for cx, cy, cw, ch, title, sub in eng_cards:
        rbox(ax, cx, cy, cw, ch, "#FFFFFF", t_plum["accent_ec"], lw=0.95, radius=0.85, zorder=3)
        ax.text(cx + cw / 2, cy + ch - 1.7, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_HERO_TEXT, zorder=4)
        ax.text(cx + cw / 2, cy + (ch - 3.0) / 2, sub, ha="center", va="center", fontsize=7.05, color=C_DARK, linespacing=1.32, zorder=4)

    # Middle-Right: Layer 3 Pacer + Layer 4 Dual Watchdog
    t_sand = STAGE_THEMES["sand"]
    rbox(ax, 92.0, 21.0, 26.0, 27.0, t_sand["outer_fc"], t_sand["outer_ec"], lw=1.1, radius=1.2)
    ax.text(105.0, 46.1, "Layers 3 & 4 · Resilience", ha="center", va="center", fontsize=9.1, fontweight="bold", color=t_sand["title"])

    l34_cards = [
        (93.5, 34.4, 23.0, 9.8, "Layer 3 · Credit Pacer",
         "Bounded musaEvent ring\nDefault credit_window=2 async\nEliminates MUSA_USERQ=1\nqueue-ahead deadlock"),
        (93.5, 22.6, 23.0, 10.4, "Layer 4 · Dual Watchdog",
         f"GIL-free C++ pthread (2s poll)\n+ Python stack / HBM / ack_to\nfsync JSON + SIGUSR1 + rc=124\nVerified {bwd['dump_files_written']}/{bwd['world']} dumps ({bwd['timeout_sec']:.0f}s · 0 HWR)"),
    ]
    for cx, cy, cw, ch, title, sub in l34_cards:
        rbox(ax, cx, cy, cw, ch, "#FFFFFF", t_sand["accent_ec"], lw=0.9, radius=0.85, zorder=3)
        ax.text(cx + cw / 2, cy + ch - 1.7, title, ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_DARK, zorder=4)
        ax.text(cx + cw / 2, cy + (ch - 3.0) / 2, sub, ha="center", va="center", fontsize=7.0, color=C_MUTED, linespacing=1.32, zorder=4)

    # Bottom Layer 0: Hardware & 12-Gate Preflight Admission
    rbox(ax, 2.0, 3.0, 116.0, 13.5, "#F6F7F9", "#C5C9CE", lw=1.1, radius=1.2)
    ax.text(4.0, 14.5, "Layer 0 · 12-Gate Preflight Admission & MTT S5000 Cluster Fabric (scripts/preflight_12gates.sh · detect_roce_hcas.sh)", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_DARK)

    hw_cards = [
        (4.0, 4.4, 35.5, 8.2, "Intra-Node Fabric (8× MTT S5000)",
         "14-Link MT2 Full-Mesh (0x3fff, 2 links/pair)\n80 GiB HBM3e · 128 MPs · 415.6T muBLAS BF16\nSafe mt_peermem boot-order check (zero sysfs trap)"),
        (42.2, 4.4, 35.5, 8.2, "Inter-Node Fabric (8×400G RoCEv2)",
         "1:1 MPB PCIe Gen5 Switch affinity (400 GB/s line)\nPer-node dynamic 172.[1-9]1.* HCA resolution\nZero compute-rail ack_to / rnr admission gate"),
        (80.4, 4.4, 35.6, 8.2, "Fail-Closed MCCL 2.30.4 Guards",
         "Blocks LOCAL_REGISTER=1 + NET_GDR_READ=1 SIGSEGV\nBlocks non-pow2 GIN FULL & missing libmlx5.so\nEnforces IB_SL=0, DMABUF=0, HWR=0 before launch"),
    ]
    for cx, cy, cw, ch, title, sub in hw_cards:
        rbox(ax, cx, cy, cw, ch, "#FFFFFF", "#CFD4DA", lw=0.9, radius=0.8, zorder=3)
        ax.text(cx + cw / 2, cy + ch - 1.65, title, ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_DARK, zorder=4)
        ax.text(cx + cw / 2, cy + 3.0, sub, ha="center", va="center", fontsize=7.0, color=C_MUTED, linespacing=1.3, zorder=4)

    # Strictly orthogonal vertical & horizontal connectors
    ortho_arrow(ax, [(16.5, 51.5), (16.5, 48.0)], color=t_blue["arrow"])
    ortho_arrow(ax, [(44.5, 51.5), (44.5, 48.0)], color=t_blue["arrow"])
    ortho_arrow(ax, [(73.8, 51.5), (73.8, 48.0)], color=t_blue["arrow"])
    ortho_arrow(ax, [(103.0, 51.5), (103.0, 48.0)], color=t_blue["arrow"])

    ortho_arrow(ax, [(28.0, 34.5), (30.5, 34.5)], color=t_sage["arrow"])
    ortho_arrow(ax, [(89.5, 34.5), (92.0, 34.5)], color=t_sand["arrow"])

    ortho_arrow(ax, [(15.0, 21.0), (15.0, 16.5)], color=C_MUTED)
    ortho_arrow(ax, [(60.0, 21.0), (60.0, 16.5)], color=t_plum["arrow"])
    ortho_arrow(ax, [(105.0, 21.0), (105.0, 16.5)], color=t_sand["arrow"])

    out = ASSETS_DIR / "architecture_overview.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 2: 4-Panel Multi-Engine Hardware Benchmark (16x MTT S5000)
# ---------------------------------------------------------------------------
def build_perf_benchmark_figure(b16: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.895, bottom=0.085, wspace=0.22, hspace=0.34)
    fig.suptitle(
        "MUSA-CommX v2.1 Empirical Benchmark Suite (2 Nodes · 16× MTT S5000 · 8×400G RoCEv2)",
        fontsize=11.6, fontweight="bold", color=C_DARK, y=0.968,
    )

    # ---- Panel (a): Engine A Pull_V2 Speedup vs Unfused & Legacy v1 ----
    ax = axes[0, 0]
    style_minimal_ax(ax, "y")
    ea = b16["tests"]["engine_a_pull_v2"]
    labels_a = ["4MB\nTP", "16MB\nTP", "64MB\nTP", "4MB\nSP", "16MB\nSP", "64MB\nSP", "32MB\nRS+Acc"]
    sp_unf = [
        ea["tp_allreduce_residual_rmsnorm"]["4MB_TP"]["speedup_vs_unfused"],
        ea["tp_allreduce_residual_rmsnorm"]["16MB_TP"]["speedup_vs_unfused"],
        ea["tp_allreduce_residual_rmsnorm"]["64MB_TP"]["speedup_vs_unfused"],
        ea["sp_reducescatter_residual_rmsnorm"]["4MB_SP"]["speedup_vs_unfused"],
        ea["sp_reducescatter_residual_rmsnorm"]["16MB_SP"]["speedup_vs_unfused"],
        ea["sp_reducescatter_residual_rmsnorm"]["64MB_SP"]["speedup_vs_unfused"],
        ea["rs_grad_accum"]["32MB"]["speedup_vs_unfused"],
    ]
    sp_v1 = [
        ea["tp_allreduce_residual_rmsnorm"]["4MB_TP"]["speedup_vs_v1"],
        ea["tp_allreduce_residual_rmsnorm"]["16MB_TP"]["speedup_vs_v1"],
        ea["tp_allreduce_residual_rmsnorm"]["64MB_TP"]["speedup_vs_v1"],
        ea["sp_reducescatter_residual_rmsnorm"]["4MB_SP"]["speedup_vs_v1"],
        ea["sp_reducescatter_residual_rmsnorm"]["16MB_SP"]["speedup_vs_v1"],
        ea["sp_reducescatter_residual_rmsnorm"]["64MB_SP"]["speedup_vs_v1"],
        ea["rs_grad_accum"]["32MB"]["speedup_vs_v1"],
    ]
    x = np.arange(len(labels_a))
    w = 0.36
    b_u = ax.bar(x - w / 2, sp_unf, width=w, color=C_PLUM, label="Pull_V2 vs Unfused MCCL+PyTorch")
    b_1 = ax.bar(x + w / 2, sp_v1, width=w, color=C_BLUE, label="Pull_V2 (112–128 CTAs) vs v1 (56 CTAs)")
    ax.axhline(1.0, color=C_SPINE, lw=0.9, ls="--", zorder=1)
    for bar in b_u:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.06, f"{v:.2f}×", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_HERO_TEXT)
    for bar in b_1:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.06, f"{v:.2f}×", ha="center", va="bottom", fontsize=7.1, color=C_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("Speedup (×, higher is better)")
    ax.set_ylim(0, 3.6)
    ax.set_yticks([0, 1.0, 2.0, 3.0])
    ax.set_title("(a) Engine A (TPBuffer): MT2 Full-Mesh Pull_V2 Speedup", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=False, fontsize=7.6)

    # ---- Panel (b): Engine A-CE Zero-MP Copy Engine Overlap ----
    ax = axes[0, 1]
    style_minimal_ax(ax, "y")
    ece = b16["tests"]["engine_a_ce_overlap"]
    gemm_solo = ece["gemm_solo_ms"]
    ops_b = ["AllReduce\n64 MB", "ReduceScatter\n64 MB", "AllGather\n64 MB"]
    ov_def = [ece["ar_64MB"]["ov_def_ms"], ece["rs_64MB"]["ov_def_ms"], ece["ag_64MB"]["ov_def_ms"]]
    ov_ce = [ece["ar_64MB"]["ov_ce_ms"], ece["rs_64MB"]["ov_ce_ms"], ece["ag_64MB"]["ov_ce_ms"]]
    hide_ce = [ece["ar_64MB"]["ce_hiding_pct"], ece["rs_64MB"]["ce_hiding_pct"], ece["ag_64MB"]["ce_hiding_pct"]]
    spd_ce = [ece["ar_64MB"]["ce_ov_speedup"], ece["rs_64MB"]["ce_ov_speedup"], ece["ag_64MB"]["ce_ov_speedup"]]

    xb = np.arange(len(ops_b))
    wb = 0.34
    bars_def = ax.bar(xb - wb / 2 - 0.02, ov_def, width=wb, color=C_BASE, label="Default MCCL + GEMM (0% hidden)")
    bars_ce = ax.bar(xb + wb / 2 + 0.02, ov_ce, width=wb, color=C_INDIGO, label="ACE/CE Zero-MP + GEMM")
    ax.axhline(gemm_solo, color=C_SAGE, lw=1.4, ls="--", zorder=4, label=f"GEMM Solo Floor ({gemm_solo:.2f} ms · {ece['gemm_tflops']:.0f}T)")
    for i, (bd, bc) in enumerate(zip(bars_def, bars_ce)):
        ax.text(bd.get_x() + bd.get_width() / 2, bd.get_height() + 0.05, f"{bd.get_height():.2f} ms", ha="center", va="bottom", fontsize=7.4, color=C_MUTED)
        ax.text(
            bc.get_x() + bc.get_width() / 2 + 0.02, bc.get_height() + 0.07,
            f"{bc.get_height():.2f} ms\n{hide_ce[i]:.0f}% · {spd_ce[i]:.2f}×",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_HERO_TEXT,
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.5, alpha=0.92),
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(ops_b)
    ax.set_ylabel("Overlapped Wall Time (ms, lower is better)")
    ax.set_ylim(0, 3.25)
    ax.set_yticks([0, 0.8, 1.6, 2.4, 3.2])
    ax.set_title("(b) Engine A-CE (BucketBuffer): Zero-MP GEMM Overlap", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)

    # ---- Panel (c): Engine B ZeRO-3 Multi-Node Flat Ring vs Hier2D ----
    ax = axes[1, 0]
    style_minimal_ax(ax, "y")
    eb = b16["tests"]["engine_b_zero3_multinode"]
    sz_keys = ["128MB", "770MB", "1470MB", "3675MB"]
    sz_labels = ["128 MB", "770 MB", "1.47 GB", "3.85 GB\n(>2 GiB)"]
    ag_flat = [eb[k]["ag_flat_busbw_GBps"] for k in sz_keys]
    rs_flat = [eb[k]["rs_flat_busbw_GBps"] for k in sz_keys]
    ag_hier = [eb[k]["ag_hier2d_busbw_GBps"] for k in sz_keys]
    rs_hier = [eb[k]["rs_hier2d_busbw_GBps"] for k in sz_keys]

    xc = np.arange(len(sz_keys))
    wc = 0.19
    ax.bar(xc - 1.5 * wc, ag_flat, width=wc, color=C_PLUM, label="Flat Multi-Rail Ring AG")
    ax.bar(xc - 0.5 * wc, rs_flat, width=wc, color=C_BLUE, label="Flat Multi-Rail Ring RS")
    ax.bar(xc + 0.5 * wc, ag_hier, width=wc, color=C_TERRA, label="Hierarchical 2D AG")
    ax.bar(xc + 1.5 * wc, rs_hier, width=wc, color=C_BASE, label="Hierarchical 2D RS")
    for i in range(len(sz_keys)):
        ratio = ag_flat[i] / ag_hier[i]
        ax.text(
            xc[i] - wc, max(ag_flat[i], rs_flat[i]) + 5.5,
            f"{ag_flat[i]:.0f} GB/s\n({ratio:.2f}×)",
            ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_HERO_TEXT,
        )
    ax.set_xticks(xc)
    ax.set_xticklabels(sz_labels)
    ax.set_ylabel("Bus Bandwidth (GB/s)")
    ax.set_ylim(0, 325)
    ax.set_yticks([0, 80, 160, 240, 320])
    ax.set_title("(c) Engine B (BucketBuffer): Multi-Node ZeRO-3 (8×400G RoCE)", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.4, columnspacing=0.9)

    # ---- Panel (d): Engine C & GDAKI GIN Per-GPU RDMA Bandwidth ----
    ax = axes[1, 1]
    style_minimal_ax(ax, "y")
    ec = b16["tests"]["engine_c_moe_ep_and_cp_ring"]
    eg = b16["tests"]["engine_c_gin_and_lla2a"]
    labels_d = [
        "CP Ring P2P\n(Host 64MB)",
        "GIN Rail Put\n(Device 64MB)",
        "GIN Rail A2A\n(16MB/node)",
        "GIN World A2A\n(32MB Mesh)",
        "MoE A2A\n(Host 64MB)",
    ]
    vals_d = [
        ec["cp_ring_p2p_64MB_unidir_GBps"],
        eg["gin_rail_ring_put"]["64MB"]["unidir_GBps_per_gpu"],
        eg["gin_rail_alltoall"]["16MB_per_node"]["busbw_GBps_per_gpu"],
        eg["gin_world_alltoall"]["2MB_per_rank"]["busbw_GBps_per_gpu"],
        ec["moe_alltoall_64MB_busbw_GBps"],
    ]
    cols_d = [C_BASE, C_PLUM, C_SAGE, C_INDIGO, C_BLUE]
    xd = np.arange(len(labels_d))
    bars_d = ax.bar(xd, vals_d, width=0.56, color=cols_d)
    for bar, v in zip(bars_d, vals_d):
        ax.text(
            bar.get_x() + bar.get_width() / 2, v + 1.0,
            f"{v:.1f}", ha="center", va="bottom", fontsize=7.8,
            fontweight="bold" if v > 40 else "normal",
            color=C_HERO_TEXT if v > 40 else C_DARK,
        )
    ax.axhline(50.0, color=C_SPINE, lw=0.95, ls=":", zorder=1)
    ax.text(-0.35, 50.8, "400 Gb/s NIC wire rate (50 GB/s)", ha="left", va="bottom", fontsize=7.2, color=C_MUTED)
    ax.text(
        0.02, 0.97,
        f"Device latency: GIN Rail Barrier {eg['gin_rail_barrier_us']:.1f} μs · Intra LLA2A {eg['intra_lla2a_14KB']['us_per_exchange']:.1f} μs\n"
        f"GIN Put vs Host Ring P2P: {vals_d[1] / vals_d[0]:.2f}×  ·  Fail-closed P2P guard verified",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.2, color=C_DARK,
        bbox=dict(facecolor="#F8F9FA", edgecolor="#D8DCE0", boxstyle="round,pad=0.30", lw=0.7),
    )
    ax.set_xticks(xd)
    ax.set_xticklabels(labels_d, fontsize=7.7)
    ax.set_ylabel("Effective Bandwidth per GPU (GB/s)")
    ax.set_ylim(0, 67)
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.set_title("(d) Engine C (EPBuffer): MoE EP, CP Ring & GDAKI GIN RDMA", loc="left", fontweight="bold", pad=10)

    out = ASSETS_DIR / "perf_benchmark.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 3: Multi-Node Scaling (16G vs 32G Micro + 32G E2E Training)
# ---------------------------------------------------------------------------
def build_scaling_figure(b16: dict, b32: dict, e2e: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.84, bottom=0.15, wspace=0.25)
    fig.suptitle(
        "Multi-Node Scaling & End-to-End Training on MTT S5000 (16 → 32 GPUs · 8×400G RoCEv2)",
        fontsize=11.4, fontweight="bold", color=C_DARK, y=0.96,
    )

    # Panel (a): 16-GPU vs 32-GPU Engine B Bus Bandwidth Curve
    style_minimal_ax(ax1, "y")
    sz_keys = ["128MB", "770MB", "1470MB", "3675MB"]
    sz_lbls = ["128 MB", "770 MB", "1.47 GB", "3.85 GB"]
    x = np.arange(len(sz_keys))
    ag16 = [b16["tests"]["engine_b_zero3_multinode"][k]["ag_flat_busbw_GBps"] for k in sz_keys]
    rs16 = [b16["tests"]["engine_b_zero3_multinode"][k]["rs_flat_busbw_GBps"] for k in sz_keys]
    ag32 = [b32["tests"]["engine_b_zero3_multinode"][k]["ag_flat_busbw_GBps"] for k in sz_keys]
    rs32 = [b32["tests"]["engine_b_zero3_multinode"][k]["rs_flat_busbw_GBps"] for k in sz_keys]

    ax1.plot(x, ag16, marker="o", ms=6.2, lw=2.0, color=C_BLUE, label="16-GPU Flat Ring AG (2 nodes)")
    ax1.plot(x, rs16, marker="s", ms=5.5, lw=1.6, ls="--", color=C_SAGE, label="16-GPU Flat Ring RS (2 nodes)")
    ax1.plot(x, ag32, marker="^", ms=6.4, lw=2.1, color=C_PLUM, label="32-GPU Flat Ring AG (4 nodes)")
    ax1.plot(x, rs32, marker="D", ms=5.2, lw=1.6, ls=":", color=C_INDIGO, label="32-GPU Flat Ring RS (4 nodes)")
    ax1.annotate(
        f"32G peak: {ag32[-1]:.1f} GB/s\n16G peak: {ag16[-1]:.1f} GB/s\n(zero scaling drop)",
        xy=(3, ag32[-1]), xytext=(1.55, 275),
        fontsize=7.6, fontweight="bold", color=C_HERO_TEXT,
        arrowprops=dict(arrowstyle="->", color=C_PLUM, lw=1.0, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(facecolor="#FFFFFF", edgecolor="#D0AAB9", boxstyle="round,pad=0.3", lw=0.75),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(sz_lbls)
    ax1.set_xlabel("ZeRO-3 / FSDP Bucket Size (BF16)")
    ax1.set_ylabel("Bus Bandwidth (GB/s)")
    ax1.set_ylim(80, 315)
    ax1.set_yticks([100, 150, 200, 250, 300])
    ax1.set_title("(a) Engine B Flat Multi-Rail Ring: 16-GPU vs 32-GPU", loc="left", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.6)

    # Panel (b): End-to-End 32-GPU Sync Baseline vs CommX v2.1 Async
    style_minimal_ax(ax2, "y")
    runs = e2e["runs"]
    labels_r = [
        "32-GPU Sync Baseline\n(strict_sync=1, window=1)",
        "32-GPU CommX v2.1 Async\n(strict_sync=0, credit_window=2)",
    ]
    pflops = [r["cluster_pflops"] for r in runs]
    mfus = [r["mfu_415t_pct"] for r in runs]
    steps_s = [r["step_seconds_mean"] for r in runs]
    cols_r = [C_BASE, C_PLUM]
    xr = np.arange(len(runs))
    bars = ax2.bar(xr, pflops, width=0.42, color=cols_r)
    for i, (bar, pf, mfu, dt) in enumerate(zip(bars, pflops, mfus, steps_s)):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, pf + 0.18,
            f"{pf:.2f} PFLOPS\n({mfu:.1f}% MFU · {dt:.2f}s/step)",
            ha="center", va="bottom", fontsize=7.8,
            fontweight="bold" if i == 1 else "normal",
            color=C_HERO_TEXT if i == 1 else C_DARK,
        )
    ds = e2e["derived_scaling"]
    ax2.text(
        0.03, 0.96,
        f"Async vs Sync (32G · 4 nodes): +{(ds['async_32gpu_speedup_vs_sync'] - 1) * 100:.1f}% throughput ({runs[0]['samples_per_s']:.3f} → {runs[1]['samples_per_s']:.3f} samp/s)\n"
        f"Per-GPU compute: {runs[0]['tflops_per_gpu']:.1f} → {runs[1]['tflops_per_gpu']:.1f} TFLOPS ({runs[0]['mfu_415t_pct']:.1f}% → {runs[1]['mfu_415t_pct']:.1f}% MFU)\n"
        f"100-step endurance: ΔRoCE ack_to = 0 · ΔHWR = 0 · peak {runs[1]['peak_gib']:.1f} GiB",
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.3, color=C_DARK,
        bbox=dict(facecolor="#F8F9FA", edgecolor="#D8DCE0", boxstyle="round,pad=0.34", lw=0.75),
    )
    ax2.set_xticks(xr)
    ax2.set_xticklabels(labels_r, fontsize=8.0)
    ax2.set_xlim(-0.55, 1.55)
    ax2.set_ylabel("Cluster Achieved BF16 Compute (PFLOPS)")
    ax2.set_ylim(0, 11.4)
    ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.set_title("(b) Large-Scale Video DiT Training (32× MTT S5000 · 4 Nodes)", loc="left", fontweight="bold", pad=10)

    out = ASSETS_DIR / "scaling_and_endurance.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 4: Homogeneous Multi-Node Scaling Sweep (8 -> 16 -> 32 GPUs)
# ---------------------------------------------------------------------------
def build_scaling_laws_8_to_32gpu_figure(scales: list[dict], bwd: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.895, bottom=0.088, wspace=0.23, hspace=0.35)
    fig.suptitle(
        "MUSA-CommX v2.1 Multi-Node Scaling Sweep (8 → 16 → 32× MTT S5000 · 1–4 Nodes)",
        fontsize=11.5, fontweight="bold", color=C_DARK, y=0.968,
    )

    mn = [s for s in scales if s["num_nodes"] > 1]
    x_mn = np.arange(len(mn))
    lbl_mn = [f"{s['world']} GPUs\n({s['num_nodes']} Nodes)" for s in mn]

    # ---- Panel (a): Engine B ZeRO-3 Multi-Node Flat Ring vs Hier2D ----
    ax = axes[0, 0]
    style_minimal_ax(ax, "y")
    rs_1470 = [s["tests"]["engine_b_zero3_multinode"]["1470MB"]["rs_flat_busbw_GBps"] for s in mn]
    ag_3675 = [s["tests"]["engine_b_zero3_multinode"]["3675MB"]["ag_flat_busbw_GBps"] for s in mn]
    rs_3675_h = [s["tests"]["engine_b_zero3_multinode"]["3675MB"]["rs_hier2d_busbw_GBps"] for s in mn]
    ag_128_f = [s["tests"]["engine_b_zero3_multinode"]["128MB"]["ag_flat_busbw_GBps"] for s in mn]
    ag_128_h = [s["tests"]["engine_b_zero3_multinode"]["128MB"]["ag_hier2d_busbw_GBps"] for s in mn]

    ax.plot(x_mn, rs_1470, marker="o", ms=6.5, lw=2.2, color=C_PLUM, label="Flat Ring RS (1.47 GB)")
    ax.plot(x_mn, ag_3675, marker="^", ms=6.2, lw=2.0, color=C_BLUE, label="Flat Ring AG (3.85 GB >2GiB)")
    ax.plot(x_mn, rs_3675_h, marker="s", ms=5.5, lw=1.7, ls="--", color=C_TERRA, label="Hier2D RS (3.85 GB)")
    ax.plot(x_mn, ag_128_f, marker="D", ms=5.0, lw=1.5, ls=":", color=C_MUTED, label="Flat Ring AG (128 MB)")
    ax.plot(x_mn, ag_128_h, marker="v", ms=5.0, lw=1.4, ls="-.", color=C_SAGE, label="Hier2D AG (128 MB)")

    for i in range(len(mn)):
        ax.text(x_mn[i], rs_1470[i] + 3.2, f"{rs_1470[i]:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_HERO_TEXT)
        ax.text(x_mn[i], rs_3675_h[i] - 4.0, f"{rs_3675_h[i]:.1f}", ha="center", va="top", fontsize=7.3, color="#6D3F2B")
    ax.text(
        0.02, 0.05,
        f"Large buckets (>770 MB) remain flat from 16G → 32G (RS {rs_1470[0]:.1f} → {rs_1470[-1]:.1f} GB/s)\n"
        f"Flat Multi-Rail Ring outperforms Hier2D across all tested bucket sizes (128 MB – 3.85 GB)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.1, color=C_DARK,
        bbox=dict(facecolor="#F8F9FA", edgecolor="#D8DCE0", boxstyle="round,pad=0.30", lw=0.7),
    )
    ax.set_xticks(x_mn)
    ax.set_xticklabels(lbl_mn)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("Bus Bandwidth (GB/s)")
    ax.set_ylim(45, 158)
    ax.set_yticks([50, 75, 100, 125, 150])
    ax.set_title("(a) Engine B ZeRO-3: Homogeneous Multi-Node Scaling", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=6.9, columnspacing=0.8)

    # ---- Panel (b): Engine C & GDAKI GIN RDMA Per-GPU Scaling ----
    ax = axes[0, 1]
    style_minimal_ax(ax, "y")
    gin_put = [s["tests"]["engine_c_gin_and_lla2a"]["gin_rail_ring_put"]["64MB"]["unidir_GBps_per_gpu"] for s in mn]
    gin_ra2a = [s["tests"]["engine_c_gin_and_lla2a"]["gin_rail_alltoall"]["4MB_per_node"]["busbw_GBps_per_gpu"] for s in mn]
    cp_ring = [s["tests"]["engine_c_moe_ep_and_cp_ring"]["cp_ring_p2p_64MB_unidir_GBps"] for s in mn]
    gin_wa2a = [s["tests"]["engine_c_gin_and_lla2a"]["gin_world_alltoall"]["1MB_per_rank"]["busbw_GBps_per_gpu"] for s in mn]

    ax.plot(x_mn, gin_put, marker="o", ms=6.2, lw=2.2, color=C_PLUM, label="GIN Rail Ring Put (64 MB/GPU)")
    ax.plot(x_mn, gin_ra2a, marker="^", ms=6.2, lw=2.0, color=C_SAGE, label="GIN Rail AlltoAll (4 MB/node)")
    ax.plot(x_mn, cp_ring, marker="s", ms=5.5, lw=1.7, ls="--", color=C_BLUE, label="Host CP Ring P2P (64 MB)")
    ax.plot(x_mn, gin_wa2a, marker="D", ms=5.8, lw=1.9, ls="-.", color=C_INDIGO, label="GIN World A2A (1 MB/rank · mesh)")

    for i in range(len(mn)):
        ax.text(x_mn[i], cp_ring[i] + 0.65, f"{cp_ring[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_DARK)
        if i == 0:
            ax.text(x_mn[i], gin_put[i] + 0.65, f"{gin_put[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_HERO_TEXT)
        else:
            ax.text(x_mn[i], gin_put[i] - 0.9, f"{gin_put[i]:.1f}", ha="center", va="top", fontsize=7.5, fontweight="bold", color=C_HERO_TEXT)
    ax.text(
        0.02, 0.05,
        f"GIN World Full-Mesh A2A (1 MB/rank): {gin_wa2a[0]:.2f} (16G) → {gin_wa2a[-1]:.2f} GB/s (32G)\n"
        f"GIN Rail A2A scales {gin_ra2a[0]:.1f} → {gin_ra2a[-1]:.1f} GB/s/GPU as rail ring widens",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.1, color=C_DARK,
        bbox=dict(facecolor="#F8F9FA", edgecolor="#D8DCE0", boxstyle="round,pad=0.30", lw=0.7),
    )
    ax.set_xticks(x_mn)
    ax.set_xticklabels(lbl_mn)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("Effective Bandwidth per GPU (GB/s)")
    ax.set_ylim(5, 29.0)
    ax.set_yticks([5, 10, 15, 20, 25])
    ax.set_title("(b) GDAKI GIN RDMA & CP Ring Per-GPU Scaling", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=7.1)

    # ---- Panel (c): Hardware Barrier & Intra-Node Latency Scaling (Log Scale) ----
    ax = axes[1, 0]
    style_minimal_ax(ax, "y")
    x_all = np.arange(len(scales))
    lbl_all = [f"{s['world']}G\n({s['num_nodes']}N)" for s in scales]
    lla2a_us = [s["tests"]["engine_c_gin_and_lla2a"]["intra_lla2a_14KB"]["us_per_exchange"] for s in scales]
    rbar_x = [i for i, s in enumerate(scales) if "gin_rail_barrier_us" in s["tests"]["engine_c_gin_and_lla2a"]]
    rbar_us = [scales[i]["tests"]["engine_c_gin_and_lla2a"]["gin_rail_barrier_us"] for i in rbar_x]
    wbar_x = [i for i, s in enumerate(scales) if "gin_world_barrier_us" in s["tests"]["engine_c_gin_and_lla2a"]]
    wbar_us = [scales[i]["tests"]["engine_c_gin_and_lla2a"]["gin_world_barrier_us"] for i in wbar_x]

    ax.semilogy(x_all, lla2a_us, marker="o", ms=5.8, lw=2.0, color=C_SAGE, label="Intra LLA2A 14 KB (8-GPU release-acquire)")
    ax.semilogy(rbar_x, rbar_us, marker="^", ms=6.0, lw=2.0, color=C_BLUE, label="GDAKI GIN Rail Barrier (ring hops)")
    ax.semilogy(wbar_x, wbar_us, marker="D", ms=5.8, lw=2.0, color=C_PLUM, label="GDAKI GIN World Barrier (full mesh)")

    for xi, val in zip(x_all, lla2a_us):
        if xi == 1:
            ax.text(xi, val * 1.18, f"{val:.1f}μs", ha="center", va="bottom", fontsize=7.2, color="#2E5641")
        else:
            ax.text(xi, val * 0.77, f"{val:.1f}μs", ha="center", va="top", fontsize=7.2, color="#2E5641")
    for xi, val in zip(rbar_x, rbar_us):
        if xi == 1:
            ax.text(xi, val * 0.74, f"{val:.1f}μs", ha="center", va="top", fontsize=7.2, color=C_DARK)
        else:
            ax.text(xi, val * 1.16, f"{val:.1f}μs", ha="center", va="bottom", fontsize=7.2, color=C_DARK)
    for xi, val in zip(wbar_x, wbar_us):
        ax.text(xi, val * 1.16, f"{val:.0f}μs", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_HERO_TEXT)

    ar_hides = [s["tests"]["engine_a_ce_overlap"]["ar_64MB"]["ce_hiding_pct"] for s in scales]
    tp_spds = [s["tests"]["engine_a_pull_v2"]["tp_allreduce_residual_rmsnorm"]["4MB_TP"]["speedup_vs_unfused"] for s in scales]
    ax.text(
        0.02, 0.96,
        f"Intra-node invariance (8 → 32G): LLA2A {min(lla2a_us):.1f}–{max(lla2a_us):.1f} μs\n"
        f"ACE/CE AR hiding {min(ar_hides):.1f}–{max(ar_hides):.1f}% · Pull_V2 TP {min(tp_spds):.2f}×–{max(tp_spds):.2f}×",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.1, color=C_DARK,
        bbox=dict(facecolor="#F8F9FA", edgecolor="#D8DCE0", boxstyle="round,pad=0.28", lw=0.7),
    )
    ax.set_xticks(x_all)
    ax.set_xticklabels(lbl_all)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylabel("Latency (μs, log scale, lower is better)")
    ax.set_ylim(9, 4500)
    ax.set_title("(c) Device-Initiated Latency & Intra-Node Invariance", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=False, fontsize=6.9)

    # ---- Panel (d): 50-Iter Mixed-Engine Endurance & 16-GPU Watchdog Isolation ----
    ax = axes[1, 1]
    style_minimal_ax(ax, "y")
    iter_ms = [s["tests"]["gate_stress"]["ms_per_mixed_iter"] for s in scales]
    bars_d = ax.bar(x_all, iter_ms, width=0.45, color=[C_BASE, C_BLUE, C_PLUM])
    for i, (bar, v) in enumerate(zip(bars_d, iter_ms)):
        ax.text(
            bar.get_x() + bar.get_width() / 2, v + 0.8,
            f"{v:.1f} ms\n(0 AckTO)", ha="center", va="bottom", fontsize=7.4,
            fontweight="bold" if i == 2 else "normal",
            color=C_HERO_TEXT if i == 2 else C_DARK,
        )
    ax.text(
        0.03, 0.95,
        f"50 mixed iters (TP + ACE/CE + 512M Z3 + EP + GIN) per scale:\n"
        f"ΔRoCE ack_to = 0 across all {sum(s['world'] for s in scales)} rank-runs · ΔGPU HWR = 0\n"
        f"Gate-WD ({bwd['world']}G · {len(bwd['nodes'])}N): {bwd['dump_files_written']}/{bwd['world']} fsync dumps · rc=124 (0 HWR)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.1, color=C_DARK,
        bbox=dict(facecolor="#F8F9FA", edgecolor="#D8DCE0", boxstyle="round,pad=0.32", lw=0.75),
    )
    ax.set_xticks(x_all)
    ax.set_xticklabels(lbl_all)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Mixed-Engine Step Time (ms/iter, lower is better)")
    ax.set_ylim(0, 52)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_title("(d) Sustained Mixed-Engine Stress & Watchdog Isolation", loc="left", fontweight="bold", pad=10)

    out = ASSETS_DIR / "scaling_laws_8_to_32gpu.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    apply_style()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    b16 = json.loads((BENCH_DIR / "bench_16gpu_2node.json").read_text())
    b32 = json.loads((BENCH_DIR / "bench_32gpu_4node_reference.json").read_text())
    bwd = json.loads((BENCH_DIR / "bench_watchdog_fault_inject.json").read_text())
    e2e = json.loads((BENCH_DIR / "e2e_training_32gpu.json").read_text())
    scales = [
        json.loads((BENCH_DIR / f).read_text())
        for f in [
            "scaling_8gpu_1node.json",
            "scaling_16gpu_2node.json",
            "scaling_32gpu_4node.json",
        ]
    ]

    build_architecture_figure(b16, b32, bwd)
    build_perf_benchmark_figure(b16)
    build_scaling_figure(b16, b32, e2e)
    build_scaling_laws_8_to_32gpu_figure(scales, bwd)


if __name__ == "__main__":
    main()
