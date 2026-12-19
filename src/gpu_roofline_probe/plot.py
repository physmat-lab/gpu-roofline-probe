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
        ridge_fp16 * 0.88,
        report.peak_fp16_tflops * 0.08,
        f"FP16 Ridge\n{ridge_fp16:.0f} FLOP/B",
        color=cyan,
        fontsize=9.2,
        fontweight="bold",
        ha="right",
    )

    color_map = {"fp16": cyan, "bf16": emerald, "fp32": rose}
    seen_labels: set[str] = set()
    for kp in report.kernels:
        c = color_map.get(kp.dtype, text_col)
        lbl = f"Measured {kp.dtype.upper()}" if kp.dtype not in seen_labels else None
        seen_labels.add(kp.dtype)
        ax.scatter(
            [kp.arithmetic_intensity],
            [max(kp.achieved_tflops, 0.02)],
            color=c,
            s=76,
            zorder=5,
            edgecolors="#0b0f17",
            linewidths=1.1,
            label=lbl,
        )

    bw_peak = max(
        (k for k in report.kernels if k.arithmetic_intensity < 1.0),
        key=lambda k: k.achieved_gbps,
        default=None,
    )
    if bw_peak is not None:
        ax.annotate(
            f"{bw_peak.name}\n{bw_peak.achieved_gbps:.1f} GB/s",
            xy=(bw_peak.arithmetic_intensity, max(bw_peak.achieved_tflops, 0.02)),
            xytext=(bw_peak.arithmetic_intensity * 2.1, max(bw_peak.achieved_tflops, 0.02) * 0.72),
            color=text_col,
            fontsize=8.8,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": muted, "lw": 1.1},
        )

    peaks_by_dtype: dict[str, object] = {}
    for kp in report.kernels:
        if kp.arithmetic_intensity >= 1.0:
            prev = peaks_by_dtype.get(kp.dtype)
            if prev is None or kp.achieved_tflops > prev.achieved_tflops:
                peaks_by_dtype[kp.dtype] = kp

    callouts = {
        "fp16": (0.24, 1.55, cyan),
        "bf16": (0.22, 0.44, emerald),
        "fp32": (0.32, 0.45, rose),
    }
    for dt_key, (x_mul, y_mul, col) in callouts.items():
        kp = peaks_by_dtype.get(dt_key)
        if kp is None:
            continue
        ax.annotate(
            f"{dt_key.upper()} Peak ({kp.name})\n{kp.achieved_tflops:.1f} TFLOPS",
            xy=(kp.arithmetic_intensity, kp.achieved_tflops),
            xytext=(kp.arithmetic_intensity * x_mul, kp.achieved_tflops * y_mul),
            color=col,
            fontsize=8.8,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.1},
        )

    ax.set_xlim(0.08, 3200)
    top_y = max(report.peak_fp16_tflops, report.peak_fp32_tflops, 10.0) * 2.4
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
