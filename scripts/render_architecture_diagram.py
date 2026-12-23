#!/usr/bin/env python3
"""Render a clean, Tablinum-styled architecture diagram for AION model cards."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def render(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Tablinum palette matching the bespoke AION banners
    BG = "#F7F3E9"
    CARD_BG = "#FFFFFF"
    SHADOW = "#E4DDD0"
    CHARCOAL = "#2B2A27"
    MUTED = "#5E5B52"
    OLIVE = "#4E623D"
    OLIVE_LIGHT = "#EDF1E8"
    PLUM = "#7A424E"
    PLUM_LIGHT = "#F4ECEE"
    BRONZE = "#8C6239"
    BRONZE_LIGHT = "#F6EFE7"
    BORDER = "#D6CEBF"

    fig = plt.figure(figsize=(12, 7.0), dpi=200, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    # Outer subtle border lines
    ax.plot([0.45, 11.55], [5.88, 5.88], color=BORDER, linewidth=1.2)
    ax.plot([0.45, 11.55], [0.98, 0.98], color=BORDER, linewidth=1.2)

    # Header
    ax.text(
        0.50, 6.46, "AION ARCHITECTURE",
        fontsize=20, fontweight="bold", fontfamily="serif", color=CHARCOAL, va="center",
    )
    ax.text(
        0.50, 6.10,
        "Pure Apache-2.0 / MIT   ·   Strictly Causal Zero-Leakage Multi-Paradigm Forecasting",
        fontsize=10.5, fontstyle="italic", fontfamily="serif", color=MUTED, va="center",
    )
    ax.text(
        11.50, 6.42, "TABLINUM",
        fontsize=10.5, fontweight="bold", fontfamily="serif", color=OLIVE, va="center", ha="right",
    )
    ax.text(
        11.50, 6.11, "6-Stage Causal Pipeline",
        fontsize=9.5, fontfamily="serif", color=MUTED, va="center", ha="right",
    )

    def draw_card(x: float, y: float, w: float, h: float, step: str, title: str,
                  lines: list[str], accent: str, pill_bg: str, badge_text: str) -> None:
        # Subtle drop shadow
        ax.add_patch(FancyBboxPatch(
            (x + 0.04, y - 0.05), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.14",
            facecolor=SHADOW, edgecolor="none", zorder=1,
        ))
        # Main card body
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.14",
            facecolor=CARD_BG, edgecolor=BORDER, linewidth=1.1, zorder=2,
        ))
        # Crisp left-aligned accent bar under top edge
        ax.add_patch(plt.Rectangle(
            (x + 0.14, y + h - 0.075), w - 0.28, 0.075,
            facecolor=accent, edgecolor="none", zorder=3,
        ))

        # Step badge pill
        ax.add_patch(FancyBboxPatch(
            (x + 0.18, y + h - 0.50), 0.72, 0.26,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            facecolor=pill_bg, edgecolor=accent, linewidth=0.8, zorder=4,
        ))
        ax.text(
            x + 0.54, y + h - 0.37, step,
            fontsize=8.0, fontweight="bold", color=accent, va="center", ha="center", zorder=5,
        )
        # Right badge label
        ax.text(
            x + w - 0.18, y + h - 0.37, badge_text,
            fontsize=7.3, fontweight="bold", color=MUTED, va="center", ha="right", zorder=5,
        )

        # Title
        ax.text(
            x + 0.18, y + h - 0.79, title,
            fontsize=10.6, fontweight="bold", fontfamily="serif", color=CHARCOAL, va="center", zorder=5,
        )
        # Subtle divider under title
        ax.plot([x + 0.18, x + w - 0.18], [y + h - 0.96, y + h - 0.96], color="#ECE7DC", linewidth=0.9, zorder=4)

        # Body bullets — guaranteed inside card bottom (y + 0.18 padding)
        curr_y = y + h - 1.09
        for line in lines:
            ax.text(
                x + 0.18, curr_y, line,
                fontsize=8.25, color=MUTED, va="top", ha="left", linespacing=1.32, zorder=5,
            )
            curr_y -= 0.48 if "\n" in line else 0.30

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str, rad: float = 0.0) -> None:
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6.5,head_width=4.2",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=1.8, zorder=6,
        )
        ax.add_patch(arr)

    cw, ch = 3.30, 1.98
    xs = [0.50, 4.35, 8.20]
    row1_y = 3.68
    row2_y = 1.18

    # Row 1
    draw_card(
        xs[0], row1_y, cw, ch, "STEP 1", "Causal Input & Regime Router",
        [
            "• Strict prefix history <= cutoff t_w",
            "• is_subdaily_freq separates subdaily\n  from coarse covariate series",
        ],
        OLIVE, OLIVE_LIGHT, "ZERO LEAKAGE",
    )
    draw_card(
        xs[1], row1_y, cw, ch, "STEP 2", "Apache-2.0 Expert Pool",
        [
            "• Chronos anchor + TimesFM-2.5 +\n  TiRex-2 + Toto-2 + FlowState + T0",
            "• Built-in statistical & Aion106 experts",
        ],
        BRONZE, BRONZE_LIGHT, "MULTI-PARADIGM",
    )
    draw_card(
        xs[2], row1_y, cw, ch, "STEP 3", "Online Causal Validation",
        [
            "• first_origin_v1 + completed windows\n  (orig_len[w] >= orig_len[k] + H)",
            "• Flat-window guard: std > 1e-6",
        ],
        PLUM, PLUM_LIGHT, "GUARDED",
    )

    # Row 2 (left-to-right flow for easy reading)
    draw_card(
        xs[0], row2_y, cw, ch, "STEP 4", "Effective-DOF EB Gate",
        [
            "• Cluster-aware Empirical-Bayes\n  shrinkage (fit_s7_eb_v2)",
            "• Blocks noise on correlated panels",
        ],
        PLUM, PLUM_LIGHT, "SHRINKAGE",
    )
    draw_card(
        xs[1], row2_y, cw, ch, "STEP 5", "Horizon-Binned Log-MASE PGD",
        [
            "• Simplex weights per horizon bin",
            "• Optimizes point skill (MASE) directly\n  with stability anchor shrinkage",
        ],
        BRONZE, BRONZE_LIGHT, "OPTIMIZER",
    )
    draw_card(
        xs[2], row2_y, cw, ch, "STEP 6", "CDF-Mixture Quantile Pooling",
        [
            "• Piecewise-linear CDF inversion",
            "• Monotonic 9-decile output (0.1..0.9)\n  for point (0.5) & prob (SQL/WQL/CRPS)",
        ],
        OLIVE, OLIVE_LIGHT, "CALIBRATED",
    )

    # Row 1 horizontal arrows
    draw_arrow(xs[0] + cw + 0.04, row1_y + ch / 2, xs[1] - 0.04, row1_y + ch / 2, OLIVE)
    draw_arrow(xs[1] + cw + 0.04, row1_y + ch / 2, xs[2] - 0.04, row1_y + ch / 2, BRONZE)

    # Clean routed connector from Step 3 (bottom) -> Step 4 (top)
    mid_y = (row1_y + row2_y + ch) / 2.0
    ax.plot(
        [xs[2] + cw / 2, xs[2] + cw / 2, xs[0] + cw / 2],
        [row1_y - 0.04, mid_y, mid_y],
        color=PLUM, linewidth=1.7, solid_capstyle="round", zorder=5,
    )
    draw_arrow(xs[0] + cw / 2, mid_y + 0.01, xs[0] + cw / 2, row2_y + ch + 0.04, PLUM)
    # Small connector label on clean background pill
    ax.text(
        6.0, mid_y, "  causal weights & completed-window scores  ",
        fontsize=7.6, fontstyle="italic", color=PLUM, va="center", ha="center",
        bbox=dict(boxstyle="round,pad=0.16", facecolor=BG, edgecolor=BORDER, linewidth=0.8),
        zorder=7,
    )

    # Row 2 horizontal arrows
    draw_arrow(xs[0] + cw + 0.04, row2_y + ch / 2, xs[1] - 0.04, row2_y + ch / 2, PLUM)
    draw_arrow(xs[1] + cw + 0.04, row2_y + ch / 2, xs[2] - 0.04, row2_y + ch / 2, BRONZE)

    # Bottom verified summary bar
    ax.add_patch(FancyBboxPatch(
        (0.50, 0.25), 11.00, 0.50,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=OLIVE_LIGHT, edgecolor=OLIVE, linewidth=1.0, zorder=2,
    ))
    ax.text(
        6.00, 0.50,
        "Verified:  Bit-for-bit Future-Mutation Causality    |    "
        "5/5 Sizes PASS GIFT-Eval 97/97 (+5.12% to +6.92% vs Chronos-3)    |    "
        "100% Apache-2.0 / MIT",
        fontsize=9.1, fontweight="bold", fontfamily="serif", color=OLIVE, va="center", ha="center", zorder=4,
    )

    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"RENDERED_OK: {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/mnt/hdd/aion-2026-12-09-re-2/release_draft/banners/aion-architecture.png"),
    )
    args = parser.parse_args()
    render(args.output)


if __name__ == "__main__":
    main()
