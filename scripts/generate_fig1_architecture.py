r"""Generate publication-grade Figure 1: SpectralGrassmannLM Layer Architecture.

Outputs:
  - paper_systems/fig1_architecture.pdf  (vector PDF for LaTeX \includegraphics)
  - Optional --preview-png <path>        (high-DPI PNG for visual inspection)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#F8FAFC",
    edgecolor: str = "#334155",
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
    lw: float = 1.4,
    title_size: float = 9.5,
    sub_size: float = 8.0,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            cx,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=sub_color,
            zorder=4,
        )
    else:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )


def draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arr)


def build_figure(out_pdf: Path, preview_png: Path | None = None) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.set_xlim(0.0, 10.5)
    ax.set_ylim(0.0, 5.4)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Top row: Input h_t -> Shared Bottleneck W_red + L2-norm -> z_t
    # ------------------------------------------------------------------
    draw_box(
        ax,
        0.45,
        4.38,
        2.20,
        0.78,
        r"Input Token State  $h_t$",
        r"$\mathbb{R}^{d}$  ($d = 256$)",
        facecolor="#1E3A5F",
        edgecolor="#0F172A",
        title_color="#FFFFFF",
        sub_color="#DBEAFE",
        title_size=9.4,
        sub_size=8.2,
    )
    draw_box(
        ax,
        3.20,
        4.38,
        3.80,
        0.78,
        r"Shared Bottleneck  $W_{\mathrm{red}}$ + $L_2$-Norm",
        r"$z_t = \mathrm{normalize}(W_{\mathrm{red}} h_t, p=2) \in \mathbb{R}^{8}$  ($\|z_t\|_2 = 1$)",
        facecolor="#EBF2FA",
        edgecolor="#2563EB",
        title_color="#1E3A8A",
        sub_color="#1E40AF",
        title_size=9.2,
        sub_size=7.6,
    )
    draw_arrow(ax, (2.67, 4.77), (3.18, 4.77), color="#1E3A5F", lw=1.6)

    # State summary callout (top right)
    draw_box(
        ax,
        7.35,
        4.38,
        2.80,
        0.78,
        r"Persistent State (6 Layers, FP32)",
        r"$12.0 + 6.0 = \mathbf{18.0\,\mathrm{KiB}}$  ($\mathcal{O}(1)$ in $L$)",
        facecolor="#FEFCE8",
        edgecolor="#CA8A04",
        title_color="#854D0E",
        sub_color="#713F12",
        lw=1.3,
        title_size=8.0,
        sub_size=7.8,
    )

    # ------------------------------------------------------------------
    # Branch containers (2A Local & 2B Global)
    # ------------------------------------------------------------------
    local_bg = FancyBboxPatch(
        (0.45, 1.38),
        4.60,
        2.58,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor="#F0F7FF",
        edgecolor="#93C5FD",
        linewidth=1.2,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(local_bg)
    ax.text(
        2.75,
        3.78,
        r"Branch 2A: Local Context ($k=3$, $|\mathcal{W}|=6$, 6.0 KiB ring)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#1D4ED8",
        zorder=4,
    )

    global_bg = FancyBboxPatch(
        (5.45, 1.38),
        4.70,
        2.58,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor="#F0FDF9",
        edgecolor="#6EE7B7",
        linewidth=1.2,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(global_bg)
    ax.text(
        7.80,
        3.78,
        r"Branch 2B: Global Memory ($J=8$ EMA slots, 12.0 KiB)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#0F766E",
        zorder=4,
    )

    # Arrows from z_t into Branch 2A and Branch 2B (stop cleanly at container top edge)
    ax.plot([5.10, 5.10], [4.36, 4.16], color="#2563EB", lw=1.5, zorder=2)
    ax.plot([2.75, 7.80], [4.16, 4.16], color="#2563EB", lw=1.5, zorder=2)
    draw_arrow(ax, (2.75, 4.16), (2.75, 3.97), color="#1D4ED8", lw=1.5)
    draw_arrow(ax, (7.80, 4.16), (7.80, 3.97), color="#0F766E", lw=1.5)

    # ------------------------------------------------------------------
    # Branch 2A inner boxes
    # ------------------------------------------------------------------
    draw_box(
        ax,
        0.65,
        2.92,
        4.20,
        0.66,
        r"1. Lagged Frame + Cayley Rotors  $Q_\ell \in \mathrm{SO}(8)$",
        r"$\tilde{z}_{t,\Delta,\ell} = Q_\ell z_{t-\ell\Delta}$  ($Q_0=I$, $Q_\ell = Q_{\ell-1} R_\ell$);  order sensitivity",
        facecolor="#FFFFFF",
        edgecolor="#3B82F6",
        title_color="#1E3A8A",
        sub_color="#1E40AF",
        title_size=8.6,
        sub_size=7.4,
    )
    draw_box(
        ax,
        0.65,
        2.08,
        4.20,
        0.66,
        r"2. Dual $3\times 3$ Push-Through Tikhonov Solve",
        r"$P_\gamma(Z Z^\top) = Z (Z^\top Z + \gamma_{\mathrm{loc}} I_3)^{-1} Z^\top$,  avg over $|\mathcal{W}|=6$",
        facecolor="#FFFFFF",
        edgecolor="#3B82F6",
        title_color="#1E3A8A",
        sub_color="#1E40AF",
        title_size=8.6,
        sub_size=7.4,
    )
    draw_box(
        ax,
        1.15,
        1.48,
        3.20,
        0.44,
        r"3. $\operatorname{vech}_{\mathrm{iso}}(\bar{P}_{\mathrm{loc},t}) \;\to\; f_{\mathrm{loc},t} \in \mathbb{R}^{36}$",
        facecolor="#DBEAFE",
        edgecolor="#2563EB",
        title_color="#1E3A8A",
        title_size=8.3,
    )
    draw_arrow(ax, (2.75, 2.91), (2.75, 2.75), color="#1D4ED8", lw=1.3)
    draw_arrow(ax, (2.75, 2.07), (2.75, 1.93), color="#1D4ED8", lw=1.3)

    # ------------------------------------------------------------------
    # Branch 2B inner boxes
    # ------------------------------------------------------------------
    draw_box(
        ax,
        5.65,
        2.92,
        4.25,
        0.66,
        r"1. Associative Gated EMA Scan (Parallel $\mathcal{O}(\log L)$)",
        r"$S_{t,j} = \alpha_{t,j} S_{t-1,j} + \pi_{t,j} z_t z_t^\top$  ($\alpha \in (0, 0.999)$, $\pi = \mathrm{softmax}$)",
        facecolor="#FFFFFF",
        edgecolor="#10B981",
        title_color="#065F46",
        sub_color="#047857",
        title_size=8.6,
        sub_size=7.4,
    )
    draw_box(
        ax,
        5.65,
        2.08,
        4.25,
        0.66,
        r"2. Readout Trace-Norm + Per-Slot $8\times 8$ Tikhonov",
        r"$\tilde{S}_{t,j} = S_{t,j}/\max(\mathrm{tr}/r, 1)$,  $P_{\mathrm{slot},j} = \tilde{S}_{t,j}(\tilde{S}_{t,j}+\gamma_j I_8)^{-1}$",
        facecolor="#FFFFFF",
        edgecolor="#10B981",
        title_color="#065F46",
        sub_color="#047857",
        title_size=8.6,
        sub_size=7.4,
    )
    draw_box(
        ax,
        6.00,
        1.48,
        3.55,
        0.44,
        r"3. $\omega_t$-Readout + $\operatorname{vech}_{\mathrm{iso}} \;\to\; f_{\mathrm{glob},t} \in \mathbb{R}^{36}$",
        facecolor="#D1FAE5",
        edgecolor="#059669",
        title_color="#065F46",
        title_size=8.3,
    )
    draw_arrow(ax, (7.77, 2.91), (7.77, 2.75), color="#0F766E", lw=1.3)
    draw_arrow(ax, (7.77, 2.07), (7.77, 1.93), color="#0F766E", lw=1.3)

    # ------------------------------------------------------------------
    # Bottom row: Concat + Gated Fusion + Post-LN -> FFN + Post-LN -> h_out
    # ------------------------------------------------------------------
    draw_box(
        ax,
        1.40,
        0.22,
        4.35,
        0.82,
        r"Gated Residual Fusion + Post-LN",
        r"$g_t = W_{\mathrm{proj}}[f_{\mathrm{loc},t};\, f_{\mathrm{glob},t}] \in \mathbb{R}^{256}$,   $h_{\mathrm{mix}} = \mathrm{LN}(\Gamma_t \odot h_t + (1-\Gamma_t)\odot g_t)$",
        facecolor="#F5F3FF",
        edgecolor="#7C3AED",
        title_color="#4C1D95",
        sub_color="#5B21B6",
        title_size=9.2,
        sub_size=7.6,
    )
    draw_box(
        ax,
        6.50,
        0.22,
        3.60,
        0.82,
        r"Post-LN Feed-Forward Block $\;\to\; h_t^{(\ell+1)}$",
        r"$\mathrm{LN}(h_{\mathrm{mix}} + \mathrm{FFN}(h_{\mathrm{mix}}))$   ($d_{\mathrm{ff}} = 1{,}024$, GELU)",
        facecolor="#1E293B",
        edgecolor="#0F172A",
        title_color="#FFFFFF",
        sub_color="#E2E8F0",
        title_size=9.0,
        sub_size=7.8,
    )

    # Arrows from f_loc and f_glob into Gated Fusion
    ax.plot([2.75, 2.75], [1.46, 1.22], color="#1D4ED8", lw=1.4, zorder=2)
    ax.plot([7.77, 7.77], [1.46, 1.22], color="#0F766E", lw=1.4, zorder=2)
    ax.plot([2.75, 7.77], [1.22, 1.22], color="#6D28D9", lw=1.4, zorder=2)
    draw_arrow(ax, (3.57, 1.22), (3.57, 1.06), color="#6D28D9", lw=1.5)

    # Arrow from Gated Fusion -> FFN
    draw_arrow(ax, (5.77, 0.63), (6.48, 0.63), color="#4C1D95", lw=1.6)

    # Dashed residual skip connection from h_t along left margin into Gated Fusion
    ax.plot([0.43, 0.18, 0.18, 1.38], [4.74, 4.74, 0.63, 0.63], color="#64748B", lw=1.3, ls="--", zorder=2)
    draw_arrow(ax, (1.15, 0.63), (1.39, 0.63), color="#64748B", lw=1.3, ls="--")
    ax.text(
        0.09,
        2.68,
        r"Residual $h_t$ (gates $\alpha,\pi,\omega,\Gamma$)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=7.6,
        color="#475569",
        style="italic",
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.06)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, format="png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved vector PDF: {out_pdf}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-pdf",
        type=Path,
        default=Path("paper_systems/fig1_architecture.pdf"),
    )
    parser.add_argument("--preview-png", type=Path, default=None)
    args = parser.parse_args()
    build_figure(args.out_pdf, args.preview_png)


if __name__ == "__main__":
    main()
