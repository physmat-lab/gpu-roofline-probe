"""Dark-mode roofline chart renderer."""

from __future__ import annotations

import math
from pathlib import Path

from gpu_roofline_probe.bench import RooflineReport


def render_roofline_chart(report: RooflineReport, out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = "#0b0f17"
    panel = "#111827"
    grid_col = "#1f2937"
    text_col = "#e5e7eb"
    muted = "#9ca3af"
    cyan = "#22d3ee"
    amber = "#f59e0b"
    emerald = "#34d399"
    rose = "#fb7185"

    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=160)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(panel)

    xs = [10 ** (-1.0 + i * 0.05) for i in range(95)]
    bw_tflops_per_ai = report.sustained_bw_gbps / 1000.0
    roof_fp16 = [min(report.peak_fp16_tflops, bw_tflops_per_ai * x) for x in xs]
    roof_fp32 = [min(report.peak_fp32_tflops, bw_tflops_per_ai * x) for x in xs]

    ax.loglog(xs, roof_fp16, color=cyan, lw=2.6, label=f"FP16 Roof ({report.peak_fp16_tflops:.1f} TFLOPS)")
    ax.loglog(xs, roof_fp32, color=amber, lw=2.0, ls="--", label=f"FP32 Roof ({report.peak_fp32_tflops:.1f} TFLOPS)")

    ridge_fp16 = report.peak_fp16_tflops * 1000.0 / max(1.0, report.sustained_bw_gbps)
    ax.axvline(ridge_fp16, color=cyan, lw=1.0, ls=":", alpha=0.65)
    ax.text(
        ridge_fp16 * 1.12,
        report.peak_fp16_tflops * 0.14,
        f"FP16 Ridge\n{ridge_fp16:.0f} FLOP/B",
        color=cyan,
        fontsize=9,
        fontweight="bold",
    )

    color_map = {"fp16": cyan, "bf16": emerald, "fp32": rose}
    seen_labels: set[str] = set()
    for idx, kp in enumerate(report.kernels):
        c = color_map.get(kp.dtype, text_col)
        lbl = f"Measured {kp.dtype.upper()}" if kp.dtype not in seen_labels else None
        seen_labels.add(kp.dtype)
        ax.scatter(
            [kp.arithmetic_intensity],
            [max(kp.achieved_tflops, 0.02)],
            color=c,
            s=72,
            zorder=5,
            edgecolors="#0b0f17",
            linewidths=1.1,
            label=lbl,
        )
        offset_y = 1.24 if idx % 2 == 0 else 0.72
        ax.annotate(
            f"{kp.name}\n({kp.achieved_tflops:.2f} TF)" if kp.achieved_tflops >= 1.0 else f"{kp.name}\n({kp.achieved_gbps:.0f} GB/s)",
            xy=(kp.arithmetic_intensity, max(kp.achieved_tflops, 0.02)),
            xytext=(kp.arithmetic_intensity * 1.08, max(kp.achieved_tflops, 0.02) * offset_y),
            color=text_col,
            fontsize=7.8,
        )

    ax.set_xlim(0.08, 2500)
    top_y = max(report.peak_fp16_tflops, report.peak_fp32_tflops, 10.0) * 1.8
    ax.set_ylim(0.02, top_y)
    ax.grid(True, which="both", color=grid_col, lw=0.7, alpha=0.8)
    ax.tick_params(colors=muted, labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    ax.set_xlabel("Arithmetic Intensity (FLOP / Byte)", color=text_col, fontsize=11, labelpad=8)
    ax.set_ylabel("Empirical Throughput (TFLOPS)", color=text_col, fontsize=11, labelpad=8)
    ax.set_title(
        f"Empirical GPU Roofline · {report.device_name} ({report.sustained_bw_gbps:.1f} GB/s Sustained VRAM BW)",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    leg = ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor=text_col, fontsize=9)
    leg.get_frame().set_alpha(0.92)
    fig.text(
        0.985,
        0.015,
        "SiliconProbe Lab · gpu-roofline-probe (MIT)",
        ha="right",
        color="#64748b",
        fontsize=8.5,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_path, facecolor=bg, dpi=160)
    plt.close(fig)
    return out_path
