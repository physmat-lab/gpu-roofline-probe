"""CLI entry point for gpu-roofline-probe."""

from __future__ import annotations

import argparse
from pathlib import Path

from gpu_roofline_probe.bench import run_benchmark, save_report
from gpu_roofline_probe.plot import render_roofline_chart


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gpu-roofline-probe",
        description="Measure real sustained GPU VRAM bandwidth and FP32/BF16/FP16 compute rooflines.",
    )
    parser.add_argument("--out", default="out", help="Output directory (default: out).")
    parser.add_argument("--mock", action="store_true", help="Run synthetic CI mode without CUDA.")
    parser.add_argument("--no-chart", action="store_true", help="Skip PNG chart generation.")
    args = parser.parse_args(argv)

    report = run_benchmark(mock=args.mock)
    out_dir = Path(args.out)
    json_path, md_path = save_report(report, out_dir)
    print(f"[gpu-roofline-probe] Device: {report.device_name}")
    print(f"[gpu-roofline-probe] Sustained BW: {report.sustained_bw_gbps} GB/s")
    print(f"[gpu-roofline-probe] Peaks: FP16={report.peak_fp16_tflops} / BF16={report.peak_bf16_tflops} / FP32={report.peak_fp32_tflops} TFLOPS")
    print(f"[gpu-roofline-probe] Wrote {json_path} and {md_path}")
    if not args.no_chart:
        chart_path = render_roofline_chart(report, out_dir / "roofline_chart.png")
        print(f"[gpu-roofline-probe] Chart: {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
