"""Generate camera-ready vector PDF & 300-DPI PNG figures for DP-LMVSS.

Reads benchmark data directly from asia_ccs_impl/results/cpp_benchmark_results.json.
All binary kilobytes use strict KiB (1024 B).
"""

from __future__ import annotations

import json
import os
import shutil

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1A1A1A",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "results", "cpp_benchmark_results.json")
OUT_TEX_DIR = os.path.join(BASE_DIR, "figures")
OUT_FIG_DIR = os.path.join(BASE_DIR, "dp_lmvss_figures")

os.makedirs(OUT_TEX_DIR, exist_ok=True)
os.makedirs(OUT_FIG_DIR, exist_ok=True)

C_NAVY = "#1B4965"
C_BLUE = "#2B7BBA"
C_TEAL = "#2A9D8F"
C_AMBER = "#E9A03B"
C_CORAL = "#D95F43"
C_PURPLE = "#6C5B7B"
C_SLATE = "#5C6B73"
C_LIGHT_BLUE = "#EAF4FA"
C_LIGHT_TEAL = "#E8F6F3"
C_LIGHT_AMBER = "#FEF5E7"
C_LIGHT_RED = "#FDEDEC"
C_LIGHT_GRAY = "#F4F6F7"


def save_both(fig: plt.Figure, name: str) -> None:
    pdf_path = os.path.join(OUT_TEX_DIR, f"{name}.pdf")
    png_path = os.path.join(OUT_TEX_DIR, f"{name}.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    shutil.copy2(pdf_path, os.path.join(OUT_FIG_DIR, f"{name}.pdf"))
    shutil.copy2(png_path, os.path.join(OUT_FIG_DIR, f"{name}.png"))
    plt.close(fig)
    print(f"Saved {name}.pdf / .png")


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#FFFFFF", ec="#1B4965",
             lw=1.25, title_fs=8.0, sub_fs=6.5, title_color="#111111", sub_color="#2C2C2C",
             radius=0.012, linestyle="-", title_y_frac=0.78, sub_y_frac=0.35,
             linespacing=1.28, zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=linestyle, zorder=zorder
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * title_y_frac, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=zorder + 1)
        ax.text(x + w / 2, y + h * sub_y_frac, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=sub_color, zorder=zorder + 1, linespacing=linespacing)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=zorder + 1)


def draw_arrow(ax, x1, y1, x2, y2, color="#2C3E50", lw=1.3, style="-|>", rad=0.0, ls="-", zorder=5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=10.5,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(arr)


# =============================================================================
# Figure 1: System Architecture and Threat-Defense Flow of DP-LMVSS
# =============================================================================
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 5.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top Threat Defense Banner (2 crisp centered lines, generous side margins)
    draw_box(
        ax, 0.01, 0.875, 0.98, 0.112,
        "DP-LMVSS Security Posture  (QROM Priv./Unf.: 128-bit Sym. Ind., >=136.5-bit Script Core-SVP  |  ROM Dealer Consist.: >156-bit Class.)",
        "Quantum Attacks on Privacy/Unf. (MLWE + MSIS)   |   Yang-Style Cross-Stage MT Attacks (Fresh Per-Receiver uMLWE-PKE Randomness)\n"
        "Malicious Dealer (Classical ROM Dual-Code ZKP + VSS Complaint)   |   Malicious Party Silent-CRT Tampering (BDLOP Identifiable Abort)",
        fc=C_LIGHT_RED, ec=C_CORAL, lw=1.3, title_fs=7.9, sub_fs=6.7,
        title_color="#922B21", title_y_frac=0.77, sub_y_frac=0.33, linespacing=1.32
    )

    # Left Zone: A. Two-Tier Data Packing
    pack_zone = FancyBboxPatch(
        (0.01, 0.215), 0.225, 0.635,
        boxstyle="round,pad=0.003,rounding_size=0.014",
        facecolor=C_LIGHT_TEAL, edgecolor=C_TEAL, linewidth=1.2, linestyle="--", zorder=1
    )
    ax.add_patch(pack_zone)
    ax.text(0.1225, 0.827, "A. Two-Tier Data Packing", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="#117864", zorder=2)

    draw_box(ax, 0.024, 0.695, 0.197, 0.105, "1. Fixed-Point Quantization",
             r"$\mathbf{s}_i \in [-\Delta,\Delta]^u \to x[\iota]=\lfloor Q_\ell s[\iota]\rceil$",
             fc="#FFFFFF", ec=C_TEAL, title_fs=7.6, sub_fs=6.5, title_y_frac=0.72, sub_y_frac=0.32)
    draw_box(ax, 0.024, 0.545, 0.197, 0.112, "2. Tier-1 Same-Stage IntCRT",
             r"Pack $k=3$ coords $\to a_g \in [0, M_{\mathrm{crt}})$" "\n" r"$M_{\mathrm{crt}} \leq p$ (52-bit prime $p$)",
             fc="#FFFFFF", ec=C_TEAL, title_fs=7.6, sub_fs=6.4, title_y_frac=0.76, sub_y_frac=0.33)
    draw_box(ax, 0.024, 0.392, 0.197, 0.115, r"3. Tier-2 $\mathcal{R}_p$ Ring-SIMD",
             r"Embed $N=256$ elems $\to B_{\mathrm{blk}}$ polys" "\n" r"$768$ coords per ring element",
             fc="#FFFFFF", ec=C_TEAL, title_fs=7.6, sub_fs=6.4, title_y_frac=0.76, sub_y_frac=0.33)
    draw_box(ax, 0.024, 0.235, 0.197, 0.115, r"4. Exact $\mathrm{rep}_p$ Unpacking",
             r"Non-negative $\mathrm{rep}_p(a_g) \in [0, p)$" "\n" r"No wrap-around when $a_g \geq p/2$",
             fc="#FFFFFF", ec=C_NAVY, title_fs=7.6, sub_fs=6.4, title_y_frac=0.76, sub_y_frac=0.33)

    draw_arrow(ax, 0.1225, 0.693, 0.1225, 0.660, color=C_TEAL)
    draw_arrow(ax, 0.1225, 0.543, 0.1225, 0.510, color=C_TEAL)
    draw_arrow(ax, 0.1225, 0.390, 0.1225, 0.353, color=C_SLATE, ls="--")

    # Right Zone: B. Online Verifiable Lifecycle (clean non-crossing flow!)
    proto_zone = FancyBboxPatch(
        (0.255, 0.215), 0.735, 0.635,
        boxstyle="round,pad=0.003,rounding_size=0.014",
        facecolor=C_LIGHT_BLUE, edgecolor=C_BLUE, linewidth=1.2, linestyle="--", zorder=1
    )
    ax.add_patch(proto_zone)
    ax.text(0.6225, 0.827, "B. Online Verifiable Module-Lattice MSSS Lifecycle (Zero Private Setup Channels)",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_NAVY, zorder=2)

    # Row 1: [1. Online StageDeal (adjacent to Packing!)] -> [2. Public Bulletin Board] <- [0. One-Time Self-KeyGen]
    # Wait: putting Self-KeyGen on top-left or bottom? Putting StageDeal on left of Row 1 means Packing -> StageDeal is a SHORT DIRECT HORIZONTAL ARROW!
    draw_box(ax, 0.272, 0.655, 0.225, 0.145, "1. Setup & Self-KeyGen (Offline)",
             r"Each $P_j$ generates $(\mathrm{pk}_j, \mathrm{sk}_j)$" "\n"
             r"$\mathbf{t}_j = \mathbf{A}_k \mathbf{s}_j + \mathbf{e}_j\ (\mathrm{mod}\ 3329)$" "\n"
             r"Invariant $|\mathrm{sk}_j| = 288$ B (const.)",
             fc="#FFFFFF", ec=C_NAVY, title_fs=7.6, sub_fs=6.3, title_y_frac=0.82, sub_y_frac=0.38, linespacing=1.32)

    draw_box(ax, 0.530, 0.655, 0.230, 0.145, "2. Online StageDeal (Dealer)",
             r"Ring-SIMD $(t,n)$ Shamir $\sigma_{i,j} \in \mathcal{R}_p^{B_{\mathrm{blk}}}$" "\n"
             r"Amortized BDLOP $\mathbf{C}_{i,j} = (\mathbf{A}_1\mathbf{r}_{i,j}, \mathbf{A}_2\mathbf{r}_{i,j}+\sigma_{i,j})$" "\n"
             r"Dual-Code ZKP $\pi_i$ + Per-Rcv uMLWE-PKE",
             fc="#FFFFFF", ec=C_BLUE, title_fs=7.6, sub_fs=6.1, title_y_frac=0.82, sub_y_frac=0.38, linespacing=1.32)

    draw_box(ax, 0.790, 0.655, 0.185, 0.145, "3. Public Bulletin Board",
             r"Authenticated stage-$i$ $\mathrm{pub}_i$:" "\n"
             r"$\{\mathbf{C}_{i,j}\}_{j=1}^n,\; \pi_i=(c,\{\mathbf{z}_j\})$" "\n"
             r"$\{\mathbf{u}_{i,j}, v_{i,j}, \mathrm{ct}_{i,j}^{\mathrm{dem}}\}$",
             fc=C_LIGHT_AMBER, ec=C_AMBER, title_fs=7.6, sub_fs=6.3, title_y_frac=0.82, sub_y_frac=0.38, linespacing=1.32)

    # Row 2: [6. VerifyPS & Reconstruct] <- [5. Local PseudoShareGen] <- [4. Public VerifyDeal]
    draw_box(ax, 0.790, 0.432, 0.185, 0.145, "4. Public VerifyDeal",
             r"Check $\|\mathbf{z}_j\|_2^2 \leq B_{z,\mathrm{sq}}$ and" "\n"
             r"$H_{\mathrm{chal}}(\dots, h_\rho, \{\mathbf{w}_{1,j}\}, \{w_{\mathrm{lin}}^{(q)}\}) = c$" "\n"
             r"ROM multi-round extraction",
             fc="#FFFFFF", ec=C_TEAL, title_fs=7.6, sub_fs=6.1, title_y_frac=0.82, sub_y_frac=0.38, linespacing=1.32)

    draw_box(ax, 0.530, 0.432, 0.230, 0.145, "5. Local PseudoShareGen (Party)",
             r"Decrypt $K_{i,j}$ via invariant $\mathrm{sk}_j$ (uMLWE)" "\n"
             r"Decrypt $(\sigma_{i,j}, \mathbf{r}_{i,j})$ via SHAKE-256 DEM" "\n"
             r"Self-verify vs $\mathbf{C}_{i,j}$ (VSS complaint if invalid)",
             fc="#FFFFFF", ec=C_BLUE, title_fs=7.6, sub_fs=6.1, title_y_frac=0.82, sub_y_frac=0.38, linespacing=1.32)

    draw_box(ax, 0.272, 0.432, 0.225, 0.145, "6. VerifyPS & Reconstruct",
             r"Public BDLOP check ($\leq 0.85$ ms/party)" "\n"
             r"Forgery $\Rightarrow$ Identifiable Abort $\bot(j)$" "\n"
             r"$O(t^2+Lt)$ Lagrange $\to \{S_i^{(\beta)}\}$",
             fc="#FFFFFF", ec=C_NAVY, title_fs=7.6, sub_fs=6.2, title_y_frac=0.82, sub_y_frac=0.38, linespacing=1.32)

    # Row 3: Concise Value Callout Strip (100% fits inside box!)
    draw_box(
        ax, 0.272, 0.235, 0.703, 0.145,
        "Core Architectural Properties & Lattice-Mandated Two-Tier Synergy",
        "(1) Zero Private Setup Channels: Self-generated uMLWE-PKE keys yield a constant 288 B master secret independent of m, n, u.\n"
        "(2) Active Verifiability: Pure-integer Karney dual-code ZKP + BDLOP opening check defeats malicious dealers & 1-bit CRT forgery.\n"
        "(3) Modulus-Floor IntCRT Gain (u=8192): 52-bit BDLOP modulus yields -56.0% pub, -63.9% PS, and 2.15x-2.56x faster phases vs No-CRT.",
        fc="#FFFFFF", ec=C_PURPLE, lw=1.1, title_fs=7.6, sub_fs=6.2,
        title_color=C_PURPLE, title_y_frac=0.82, sub_y_frac=0.37, linespacing=1.36
    )

    # Clean, ZERO-CROSSING Orthogonal/Corridor Arrows!
    # Corridor at y = 0.616 routes {S_i^(beta)} cleanly from Tier-2 Packing right into bottom of Box 2 (StageDeal)!
    ax.plot([0.223, 0.244, 0.244, 0.645, 0.645], [0.465, 0.465, 0.616, 0.616, 0.651],
            color=C_TEAL, lw=1.4, zorder=4)
    draw_arrow(ax, 0.645, 0.635, 0.645, 0.654, color=C_TEAL, lw=1.4)
    ax.text(0.445, 0.616, r"Packed Ring Blocks $\{S_i^{(\beta)}\}_{\beta=1}^{B_{\mathrm{blk}}}$",
            fontsize=6.6, fontweight="bold", color="#117864", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc=C_LIGHT_BLUE, ec=C_TEAL, lw=0.6), zorder=6)

    # Box 1 -> Box 2
    draw_arrow(ax, 0.499, 0.727, 0.528, 0.727, color=C_NAVY)
    ax.text(0.5135, 0.752, r"$\{\mathrm{pk}_j\}$", fontsize=6.5, ha="center", color=C_NAVY, zorder=6)
    # Box 2 -> Box 3
    draw_arrow(ax, 0.762, 0.727, 0.788, 0.727, color=C_BLUE)
    ax.text(0.775, 0.752, r"$\mathrm{pub}_i$", fontsize=6.5, ha="center", color=C_BLUE, zorder=6)
    # Box 3 -> Box 4
    draw_arrow(ax, 0.8825, 0.653, 0.8825, 0.580, color=C_TEAL)
    # Box 4 -> Box 5
    draw_arrow(ax, 0.788, 0.504, 0.762, 0.504, color=C_TEAL)
    ax.text(0.775, 0.528, "OK", fontsize=6.5, ha="center", color="#117864", fontweight="bold", zorder=6)
    # Box 5 -> Box 6
    draw_arrow(ax, 0.528, 0.504, 0.499, 0.504, color=C_NAVY)
    ax.text(0.5135, 0.528, r"$t$ PS", fontsize=6.5, ha="center", color=C_NAVY, zorder=6)
    # Box 6 -> Packing Box 4 (Exact rep_p Unpacking) via clean corridor at y = 0.405 -> x=0.244 -> y=0.292
    ax.plot([0.270, 0.244, 0.244, 0.226], [0.432 + 0.03, 0.462, 0.292, 0.292],
            color=C_NAVY, lw=1.4, zorder=4)
    draw_arrow(ax, 0.238, 0.292, 0.222, 0.292, color=C_NAVY, lw=1.4)

    # Bottom Strip: C. Four Core Building Blocks
    mod_zone = FancyBboxPatch(
        (0.01, 0.015), 0.98, 0.175,
        boxstyle="round,pad=0.003,rounding_size=0.014",
        facecolor=C_LIGHT_GRAY, edgecolor=C_SLATE, linewidth=1.1, zorder=1
    )
    ax.add_patch(mod_zone)
    ax.text(0.50, 0.168, "C. Four Provably Secure Module-Lattice Building Blocks (Aligned with Table 2 Core-SVP Security)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#222222", zorder=2)

    bw = 0.228
    gap = 0.014
    x0 = 0.023
    modules = [
        ("Partial-NTT Ring " + r"$\mathcal{R}_p$",
         r"$N=256$, 52-bit $p \equiv 33\ (\mathrm{mod}\ 64)$" "\n" r"$k_f=16$; LS bound $2.378>2$; $23.5\,\mu\mathrm{s}$/mul",
         C_TEAL),
        ("Amortized Vector BDLOP",
         r"$\kappa=5,\; d_{\mathrm{hide}}=11,\; \eta_c=2$" "\n" r"MLWE $\geq 136.5$b, MSIS ($8\tau B_z$) $\geq 153.9$b",
         C_NAVY),
        (r"Dual-Code $\Sigma$-Protocol",
         r"RS check $\mathbf{H}\sigma = \mathbf{0}$, $s_{\mathrm{chk}}=3$ (ROM)" "\n" r"Exact Karney $D_{\mathbb{Z},\sigma_y}$ ($\alpha=11$), $|\mathcal{C}|=2^{182.2}$",
         C_PURPLE),
        ("Per-Receiver uMLWE-PKE + DEM",
         r"Custom uncomp.\ MLWE ($q_k=3329, d_k=3$)" "\n" r"Independent $(\mathbf{u}_{i,j}, v_{i,j})$ + SHAKE-256 DEM",
         C_BLUE),
    ]
    for idx, (t, sub, col) in enumerate(modules):
        draw_box(ax, x0 + idx * (bw + gap), 0.030, bw, 0.118, t, sub,
                 fc="#FFFFFF", ec=col, lw=1.2, title_fs=7.6, sub_fs=6.4,
                 title_color=col, title_y_frac=0.77, sub_y_frac=0.33, linespacing=1.32)

    save_both(fig, "fig_architecture")


# =============================================================================
# Figure 2: Two-Tier Data Packing & Exact Non-Negative rep_p Recovery Diagram
# =============================================================================
def make_fig2_twopack() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 3.65))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top row: Encoding Pipeline
    draw_box(ax, 0.01, 0.56, 0.18, 0.39, "1. Raw Stage Secret",
             r"$\mathbf{s}_i \in [-\Delta,\Delta]^u$" "\n" r"Quantize $Q_\ell = 2^{16}$" "\n" r"$|x[\iota]| \leq 65{,}536$",
             fc=C_LIGHT_GRAY, ec=C_SLATE, title_fs=8.1, sub_fs=6.9, title_y_frac=0.80, sub_y_frac=0.36, linespacing=1.35)

    draw_box(ax, 0.23, 0.56, 0.24, 0.39, "2. Tier-1: Same-Stage IntCRT",
             r"$k=3$ pairwise coprime moduli:" "\n" r"$(131101,\; 131111,\; 131113)$" "\n" r"$a_g \in [0, M_{\mathrm{crt}}) \subset [0, p)$",
             fc=C_LIGHT_TEAL, ec=C_TEAL, title_fs=8.1, sub_fs=6.9, title_color="#117864",
             title_y_frac=0.80, sub_y_frac=0.36, linespacing=1.35)

    draw_box(ax, 0.51, 0.56, 0.24, 0.39, r"3. Tier-2: $\mathcal{R}_p$ Ring-SIMD",
             r"$L = \lceil u/3 \rceil \to B_{\mathrm{blk}} = \lceil L/256 \rceil$" "\n"
             r"$S_i^{(\beta)}(X) = a_0 + a_1 X + \cdots + a_{255} X^{255}$" "\n"
             r"Up to 768 coords / ring element",
             fc=C_LIGHT_BLUE, ec=C_BLUE, title_fs=8.1, sub_fs=6.7, title_color=C_NAVY,
             title_y_frac=0.80, sub_y_frac=0.36, linespacing=1.35)

    draw_box(ax, 0.79, 0.56, 0.20, 0.39, "4. Ring-Level Sharing",
             r"Shamir $F_i^{(\beta)}(j) \in \mathcal{R}_p$" "\n" r"BDLOP $\mathbf{C}_{i,j}$ (52-bit $p$)" "\n" r"$3\times$ fewer blocks $B_{\mathrm{blk}}$",
             fc=C_LIGHT_AMBER, ec=C_AMBER, title_fs=8.1, sub_fs=6.9, title_color="#9A6300",
             title_y_frac=0.80, sub_y_frac=0.36, linespacing=1.35)

    draw_arrow(ax, 0.193, 0.755, 0.227, 0.755, color=C_SLATE)
    draw_arrow(ax, 0.473, 0.755, 0.507, 0.755, color=C_TEAL)
    draw_arrow(ax, 0.753, 0.755, 0.787, 0.755, color=C_BLUE)

    # Bottom row: Verified Reconstruction & Non-Negative rep_p Decoding
    draw_box(ax, 0.79, 0.06, 0.20, 0.39, "5. VerifyPS + Lagrange",
             r"Verify BDLOP vs $\mathbf{C}_{i,j}$" "\n" "(blocks silent 1-bit flip!)" "\n" r"$S_i^{(\beta)} = \sum_r \omega_r \sigma_{i,j_r}^{(\beta)}$",
             fc=C_LIGHT_RED, ec=C_CORAL, title_fs=8.1, sub_fs=6.8, title_color="#922B21",
             title_y_frac=0.80, sub_y_frac=0.36, linespacing=1.35)

    draw_box(ax, 0.46, 0.06, 0.29, 0.39, r"6. Exact Non-Negative $\mathrm{rep}_p$ Lift",
             r"Extract $a_g = \mathrm{rep}_p(S_i^{(\beta)}[\iota]) \in [0, p)$" "\n"
             r"(NEVER $\mathrm{center}_p(a_g) = a_g - p$ when $a_g \geq p/2$," "\n"
             r"since $m_c$ does not divide $p$, corrupting $a_g\,\mathrm{mod}\,m_c$!)",
             fc="#FFFFFF", ec=C_NAVY, lw=1.4, title_fs=8.1, sub_fs=6.6, title_color=C_NAVY,
             title_y_frac=0.80, sub_y_frac=0.36, linespacing=1.35)

    draw_box(ax, 0.21, 0.06, 0.21, 0.39, "7. CRT Residue & Center",
             r"$r_{g,c} = a_g\,\mathrm{mod}\,m_c$" "\n" r"$\hat{x} = \mathrm{center}_{m_c}(r_{g,c})$" "\n" r"Trim to public dim. $u$",
             fc=C_LIGHT_TEAL, ec=C_TEAL, title_fs=8.1, sub_fs=6.9, title_color="#117864",
             title_y_frac=0.80, sub_y_frac=0.36, linespacing=1.35)

    draw_box(ax, 0.01, 0.06, 0.16, 0.39, "8. Recovered Secret",
             r"$\hat{\mathbf{s}}_i = \hat{x} / Q_\ell$" "\n" r"$\|\hat{\mathbf{s}}_i - \mathbf{s}_i\|_\infty \leq 2^{-17}$" "\n" r"(exact $0$ on $\mathcal{S}_{\ell,\Delta}$)",
             fc=C_LIGHT_GRAY, ec=C_SLATE, title_fs=8.1, sub_fs=6.8,
             title_y_frac=0.80, sub_y_frac=0.36, linespacing=1.35)

    draw_arrow(ax, 0.89, 0.556, 0.89, 0.454, color=C_CORAL)
    draw_arrow(ax, 0.787, 0.255, 0.753, 0.255, color=C_CORAL)
    draw_arrow(ax, 0.457, 0.255, 0.423, 0.255, color=C_NAVY)
    draw_arrow(ax, 0.207, 0.255, 0.173, 0.255, color=C_TEAL)

    save_both(fig, "fig_twopack_pipeline")


# =============================================================================
# Figure 3: E1 & E2 — IntCRT Runtime Speedup, 5-Scheme Wire Comparison, Breakdown
# =============================================================================
def make_fig3_e1_e2(data: dict) -> None:
    sweep = data["comparison_u_sweep"]
    u_vals = [row["u"] for row in sweep]
    x = np.arange(len(u_vals))

    deal_crt = [row["dp_lmvss_crt"]["deal"]["median_ms"] for row in sweep]
    deal_no = [row["dp_lmvss_nocrt"]["deal"]["median_ms"] for row in sweep]
    vd_crt = [row["dp_lmvss_crt"]["verify_deal"]["median_ms"] for row in sweep]
    vd_no = [row["dp_lmvss_nocrt"]["verify_deal"]["median_ms"] for row in sweep]
    ps_crt = [row["dp_lmvss_crt"]["ps_1p"]["median_ms"] for row in sweep]
    ps_no = [row["dp_lmvss_nocrt"]["ps_1p"]["median_ms"] for row in sweep]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.75))
    plt.subplots_adjust(wspace=0.31)

    # Panel (a)
    ax = axes[0]
    ax.plot(x, deal_no, "--o", color=C_CORAL, lw=1.6, ms=5, label="StageDeal (No-CRT)")
    ax.plot(x, deal_crt, "-o", color=C_NAVY, lw=2.0, ms=5.5, label="StageDeal (CRT, k=3)")
    ax.plot(x, vd_no, "--s", color=C_AMBER, lw=1.5, ms=4.5, label="VerifyDeal (No-CRT)")
    ax.plot(x, vd_crt, "-s", color=C_TEAL, lw=1.9, ms=5, label="VerifyDeal (CRT, k=3)")
    ax.plot(x, ps_no, "--^", color="#A569BD", lw=1.4, ms=4.5, label="PS 1P (No-CRT)")
    ax.plot(x, ps_crt, "-^", color=C_BLUE, lw=1.8, ms=5, label="PS 1P (CRT, k=3)")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(u) for u in u_vals], fontsize=8.5)
    ax.set_xlabel("Secret Dimension $u$ ($n=8, t=5$)", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Median Latency (ms, log scale)", fontsize=8.8, fontweight="bold")
    ax.set_title("(a) IntCRT Speedup vs. No-CRT (E1)", fontsize=9.2, fontweight="bold", pad=6)
    ax.set_ylim(0.4, 520)

    ax.annotate(f"{deal_no[-1]/deal_crt[-1]:.2f}x", xy=(3, deal_crt[-1]), xytext=(2.18, 220),
                fontsize=7.7, fontweight="bold", color=C_NAVY,
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95))
    ax.annotate(f"{vd_no[-1]/vd_crt[-1]:.2f}x", xy=(3, vd_crt[-1]), xytext=(2.08, 42),
                fontsize=7.7, fontweight="bold", color=C_TEAL,
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95))
    ax.annotate(f"{ps_no[-1]/ps_crt[-1]:.2f}x", xy=(3, ps_crt[-1]), xytext=(2.20, 1.05),
                fontsize=7.7, fontweight="bold", color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95))
    ax.legend(fontsize=6.5, loc="upper left", ncol=1, framealpha=0.93)

    # Panel (b): Strict KiB (/1024), crisp non-touching labels
    ax = axes[1]
    row8 = sweep[-1]
    schemes = [
        "DP-LMVSS\nCRT",
        "DP-LMVSS\nNo-CRT",
        "Hash-LMSS\n(52b)",
        "XOF-Shift\n(18b)",
        "Shamir\n(18b Priv)",
    ]
    pub_kib = [
        row8["dp_lmvss_crt"]["wire"]["stage_pub_B"] / 1024.0,
        row8["dp_lmvss_nocrt"]["wire"]["stage_pub_B"] / 1024.0,
        row8["hash_lmss_52b"]["wire"]["stage_pub_B"] / 1024.0,
        row8["xof_shift_minq"]["wire"]["stage_pub_B"] / 1024.0,
        row8["shamir_redist_minq"]["wire"]["priv_per_stage_B"] / 1024.0,
    ]
    ps_kib = [
        row8["dp_lmvss_crt"]["wire"]["ps_1p_B"] / 1024.0,
        row8["dp_lmvss_nocrt"]["wire"]["ps_1p_B"] / 1024.0,
        row8["hash_lmss_52b"]["wire"]["ps_1p_B"] / 1024.0,
        row8["xof_shift_minq"]["wire"]["ps_1p_B"] / 1024.0,
        row8["shamir_redist_minq"]["wire"]["ps_1p_B"] / 1024.0,
    ]
    idx = np.arange(len(schemes))
    w = 0.36
    b1 = ax.bar(idx - w / 2, pub_kib, width=w, color=C_NAVY, label="Stage Pub / Priv (KiB)")
    b2 = ax.bar(idx + w / 2, ps_kib, width=w, color=C_TEAL, label="Pseudo-Share 1P (KiB)")
    ax.set_yscale("log")
    ax.set_ylim(5, 3600)
    ax.set_xticks(idx)
    ax.set_xticklabels(schemes, fontsize=7.0)
    ax.set_ylabel("Wire Payload (KiB, log scale)", fontsize=8.8, fontweight="bold")
    ax.set_title("(b) 5-Scheme Wire Sizes at $u=8192$ (E2)", fontsize=9.2, fontweight="bold", pad=6)
    for bar, val in zip(b1, pub_kib):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.13, f"{val:.0f}",
                ha="center", va="bottom", fontsize=6.6, color=C_NAVY, fontweight="bold")
    for bar, val in zip(b2, ps_kib):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.13, f"{val:.1f}",
                ha="center", va="bottom", fontsize=6.5, color="#117864", fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper right", framealpha=0.93)

    # Panel (c): Stacked Breakdown (KiB)
    ax = axes[2]
    cats = ["DP-LMVSS\nCRT (k=3)\n($B_{\\mathrm{blk}}=11$)", "DP-LMVSS\nNo-CRT (k=1)\n($B_{\\mathrm{blk}}=32$)"]
    w_crt = row8["dp_lmvss_crt"]["wire"]
    w_no = row8["dp_lmvss_nocrt"]["wire"]
    com_v = np.array([w_crt["com_B"], w_no["com_B"]]) / 1024.0
    prf_v = np.array([w_crt["proof_B"], w_no["proof_B"]]) / 1024.0
    dem_v = np.array([w_crt["dem_B"], w_no["dem_B"]]) / 1024.0
    kem_v = np.array([w_crt["kem_B"], w_no["kem_B"]]) / 1024.0

    bx = np.arange(2)
    bw = 0.46
    ax.bar(bx, com_v, width=bw, color=C_NAVY, label="BDLOP Commitments")
    ax.bar(bx, prf_v, width=bw, bottom=com_v, color=C_PURPLE, label="Dual-Code ZKP")
    ax.bar(bx, dem_v, width=bw, bottom=com_v + prf_v, color=C_TEAL, label="XOF-DEM Ciphertexts")
    ax.bar(bx, kem_v, width=bw, bottom=com_v + prf_v + dem_v, color=C_AMBER, label=f"Per-Rcv uMLWE-PKE ({kem_v[0]:.1f} KiB)")

    totals = com_v + prf_v + dem_v + kem_v
    for i_b, tot in enumerate(totals):
        ax.text(i_b, tot + 25, f"{tot:.1f} KiB", ha="center", va="bottom",
                fontsize=8.1, fontweight="bold", color="#111111")
    red_pct = (1.0 - totals[0] / totals[1]) * 100.0
    ax.annotate(f"-{red_pct:.1f}%", xy=(0, totals[0] + 95), xytext=(0.48, 960),
                ha="center", fontsize=8.6, fontweight="bold", color=C_CORAL,
                arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.2))
    ax.set_ylim(0, 1520)
    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylabel("Stage Public Descriptor (KiB)", fontsize=8.8, fontweight="bold")
    ax.set_title("(c) Stage Broadcast Breakdown ($u=8192$)", fontsize=9.2, fontweight="bold", pad=6)
    ax.legend(fontsize=6.8, loc="upper left", framealpha=0.93)

    save_both(fig, "fig_e1_e2_comparison")


# =============================================================================
# Figure 4: E3 & E4 — Party Scalability (n) & Multi-Stage Cumulative Cost (m)
# =============================================================================
def make_fig4_e3_e4(data: dict) -> None:
    nsweep = data["scalability_n_sweep"]
    msweep = data["multistage_m_sweep"]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))
    plt.subplots_adjust(wspace=0.33)

    # Panel (a): Party Scalability
    ax = axes[0]
    n_vals = [r["n"] for r in nsweep]
    deal_n = [r["deal"]["median_ms"] for r in nsweep]
    vd_n = [r["verify_deal"]["median_ms"] for r in nsweep]
    rv_n = [r["recon_with_verify"]["median_ms"] for r in nsweep]
    ps_n = [r["ps_1p"]["median_ms"] for r in nsweep]

    ax.plot(n_vals, deal_n, "-o", color=C_NAVY, lw=2.1, ms=6, label="StageDeal (Dealer, $O(n)$)")
    ax.plot(n_vals, vd_n, "-s", color=C_TEAL, lw=1.9, ms=5.5, label="VerifyDeal (Public, $O(n)$)")
    ax.plot(n_vals, rv_n, "-D", color=C_AMBER, lw=1.9, ms=5.2, label="Recon + Verify ($t$ parties)")
    ax.plot(n_vals, ps_n, "-^", color=C_CORAL, lw=2.0, ms=6, label="PseudoShareGen 1P ($O(1)$!)")

    ax.set_xticks(n_vals)
    ax.set_xticklabels([f"n={r['n']}\n(t={r['t']})" for r in nsweep], fontsize=8.0)
    ax.set_xlabel("Participants $n$ and Threshold $t=\\lfloor 2n/3\\rfloor$ ($u=768$)", fontsize=8.6, fontweight="bold")
    ax.set_ylabel("Median Latency (ms)", fontsize=8.8, fontweight="bold")
    ax.set_title("(a) Party Scalability & Constant Per-Party Cost (E3)", fontsize=9.2, fontweight="bold", pad=6)
    ax.set_ylim(-15, 620)

    ax.annotate(f"O(1): {ps_n[-1]:.2f} ms\nSK = 288 B const.", xy=(48, ps_n[-1]), xytext=(34, 180),
                fontsize=7.6, fontweight="bold", color=C_CORAL,
                bbox=dict(boxstyle="round,pad=0.25", fc=C_LIGHT_RED, ec=C_CORAL, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.1))
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.93)

    # Panel (b): Multi-Stage Cumulative Private Channel vs E2E Time (KiB, zero label overlap!)
    ax = axes[1]
    m_vals = [r["m"] for r in msweep]
    mx = np.arange(len(m_vals))
    e2e_s = [r["e2e_total_ms"] / 1000.0 for r in msweep]
    sham_priv_kib = [r["shamir_minq_priv_total_B"] / 1024.0 for r in msweep]
    our_priv_kib = [r["dplmvss_priv_channel_B"] / 1024.0 for r in msweep]

    w = 0.34
    bars_sh = ax.bar(mx - w / 2, sham_priv_kib, width=w, color=C_CORAL, alpha=0.88,
                     label="Shamir-Redist Private Ch. (KiB)")
    bars_our = ax.bar(mx + w / 2, [max(0.1, v) for v in our_priv_kib], width=w, color=C_TEAL,
                      label="DP-LMVSS Private Ch. (0 KiB!)")
    ax.set_xticks(mx)
    ax.set_xticklabels([f"m = {m} stages" for m in m_vals], fontsize=8.4)
    ax.set_xlabel("Cumulative Stages $m$ ($n=8, t=5, u=768$)", fontsize=8.6, fontweight="bold")
    ax.set_ylabel("Cumulative Private-Channel Traffic (KiB)", fontsize=8.5, fontweight="bold", color="#922B21")
    ax.set_ylim(0, 840)
    ax.set_title("(b) Multi-Stage Private Channel vs. E2E Time (E4)", fontsize=9.2, fontweight="bold", pad=6)

    for b, val in zip(bars_sh, sham_priv_kib):
        ax.text(b.get_x() + b.get_width() / 2 - 0.03, val + 18, f"{val:.1f} KiB",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#922B21")
    for i_b, b in enumerate(bars_our):
        x_off = 0.14 if i_b == 0 else 0.03
        ax.text(b.get_x() + b.get_width() / 2 + x_off, 18, "0 B",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#117864")

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(mx + 0.16, e2e_s, "-o", color=C_NAVY, lw=2.2, ms=6.5, label="DP-LMVSS Total E2E Time (s)")
    ax2.set_ylabel("DP-LMVSS Cumulative E2E Time (s)", fontsize=8.5, fontweight="bold", color=C_NAVY)
    ax2.set_ylim(0, 4.4)
    offsets_y = [0.16, 0.16, 0.16]
    for i_m, tv in enumerate(e2e_s):
        ax2.text(i_m + 0.19, tv + offsets_y[i_m], f"{tv:.2f} s", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color=C_NAVY)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.0, loc="upper left", framealpha=0.94)

    save_both(fig, "fig_e3_e4_scalability")


def main() -> None:
    with open(JSON_PATH, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    make_fig1_architecture()
    make_fig2_twopack()
    make_fig3_e1_e2(data)
    make_fig4_e3_e4(data)
    print("All 4 polished vector PDF + 300-DPI PNG figures generated successfully.")


if __name__ == "__main__":
    main()
