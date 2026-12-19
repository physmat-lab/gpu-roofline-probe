"""Empirical CUDA roofline measurement (streaming VRAM bandwidth + GEMM TFLOPS)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class KernelPoint:
    name: str
    dtype: str
    arithmetic_intensity: float
    achieved_tflops: float
    achieved_gbps: float
    elapsed_ms: float


@dataclass(frozen=True)
class RooflineReport:
    device_name: str
    vram_gb: float
    cuda_version: str
    sustained_bw_gbps: float
    peak_fp32_tflops: float
    peak_bf16_tflops: float
    peak_fp16_tflops: float
    ridge_fp32_flop_per_byte: float
    ridge_bf16_flop_per_byte: float
    kernels: list[KernelPoint]


def _mock_report() -> RooflineReport:
    bw = 512.0
    fp32 = 34.0
    bf16 = 138.0
    fp16 = 142.0
    kernels = [
        KernelPoint("STREAM Copy (256MB)", "fp32", 0.125, 0.064, 512.0, 1.00),
        KernelPoint("STREAM Triad (256MB)", "fp32", 0.167, 0.083, 498.0, 1.54),
        KernelPoint("GEMM 512^3", "fp16", 85.3, 41.2, 483.0, 0.0065),
        KernelPoint("GEMM 2048^3", "fp16", 341.3, 128.5, 376.5, 0.134),
        KernelPoint("GEMM 4096^3", "fp16", 682.7, 142.0, 208.0, 0.968),
        KernelPoint("GEMM 4096^3", "bf16", 682.7, 138.0, 202.1, 0.996),
        KernelPoint("GEMM 4096^3", "fp32", 341.3, 34.0, 99.6, 4.04),
    ]
    return RooflineReport(
        device_name="Mock GPU (CI Profile)",
        vram_gb=16.0,
        cuda_version="mock",
        sustained_bw_gbps=bw,
        peak_fp32_tflops=fp32,
        peak_bf16_tflops=bf16,
        peak_fp16_tflops=fp16,
        ridge_fp32_flop_per_byte=round(fp32 * 1000.0 / bw, 2),
        ridge_bf16_flop_per_byte=round(bf16 * 1000.0 / bw, 2),
        kernels=kernels,
    )


def _time_cuda(fn, warmup: int = 8, iters: int = 30) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / iters


def run_benchmark(mock: bool = False) -> RooflineReport:
    if mock:
        return _mock_report()

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device not available. Re-run with --mock for CI mode.")

    dev_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_idx)
    device_name = props.name
    vram_gb = round(props.total_memory / (1024**3), 2)
    cuda_ver = str(torch.version.cuda or "unknown")

    # 1. Streaming memory bandwidth (256 MB tensors -> 512 MB copy, 768 MB triad)
    n_elems = 64 * 1024 * 1024
    a = torch.ones(n_elems, dtype=torch.float32, device="cuda")
    b = torch.ones(n_elems, dtype=torch.float32, device="cuda")
    c = torch.empty_like(a)

    copy_ms = _time_cuda(lambda: c.copy_(a), warmup=6, iters=25)
    copy_bytes = 2 * n_elems * 4
    copy_gbps = (copy_bytes / 1e9) / (copy_ms / 1e3)

    triad_ms = _time_cuda(lambda: torch.add(a, b, alpha=2.0, out=c), warmup=6, iters=25)
    triad_bytes = 3 * n_elems * 4
    triad_gbps = (triad_bytes / 1e9) / (triad_ms / 1e3)
    sustained_bw = max(copy_gbps, triad_gbps)

    kernels: list[KernelPoint] = [
        KernelPoint(
            name="STREAM Copy (256MB)",
            dtype="fp32",
            arithmetic_intensity=0.125,
            achieved_tflops=round((n_elems / 1e12) / (copy_ms / 1e3), 4),
            achieved_gbps=round(copy_gbps, 2),
            elapsed_ms=round(copy_ms, 4),
        ),
        KernelPoint(
            name="STREAM Triad (256MB)",
            dtype="fp32",
            arithmetic_intensity=round(2.0 / 12.0, 4),
            achieved_tflops=round((2 * n_elems / 1e12) / (triad_ms / 1e3), 4),
            achieved_gbps=round(triad_gbps, 2),
            elapsed_ms=round(triad_ms, 4),
        ),
    ]

    del a, b, c
    torch.cuda.empty_cache()

    dtype_specs = [
        ("fp32", torch.float32, 4, [1024, 2048, 4096]),
        ("fp16", torch.float16, 2, [1024, 2048, 4096]),
        ("bf16", torch.bfloat16, 2, [1024, 2048, 4096]),
    ]
    peaks = {"fp32": 0.0, "fp16": 0.0, "bf16": 0.0}

    for label, dt, elem_bytes, sizes in dtype_specs:
        for size in sizes:
            m1 = torch.randn((size, size), dtype=dt, device="cuda")
            m2 = torch.randn((size, size), dtype=dt, device="cuda")
            ms = _time_cuda(lambda: torch.matmul(m1, m2), warmup=6, iters=20)
            flops = 2.0 * (size**3)
            moved_bytes = 3.0 * (size**2) * elem_bytes
            ai = flops / moved_bytes
            tflops = (flops / 1e12) / (ms / 1e3)
            eff_gbps = (moved_bytes / 1e9) / (ms / 1e3)
            peaks[label] = max(peaks[label], tflops)
            kernels.append(
                KernelPoint(
                    name=f"GEMM {size}^3",
                    dtype=label,
                    arithmetic_intensity=round(ai, 2),
                    achieved_tflops=round(tflops, 2),
                    achieved_gbps=round(eff_gbps, 2),
                    elapsed_ms=round(ms, 4),
                )
            )
            del m1, m2
        torch.cuda.empty_cache()

    return RooflineReport(
        device_name=device_name,
        vram_gb=vram_gb,
        cuda_version=cuda_ver,
        sustained_bw_gbps=round(sustained_bw, 2),
        peak_fp32_tflops=round(peaks["fp32"], 2),
        peak_bf16_tflops=round(peaks["bf16"], 2),
        peak_fp16_tflops=round(peaks["fp16"], 2),
        ridge_fp32_flop_per_byte=round(peaks["fp32"] * 1000.0 / sustained_bw, 2),
        ridge_bf16_flop_per_byte=round(peaks["bf16"] * 1000.0 / sustained_bw, 2),
        kernels=kernels,
    )


def format_markdown(report: RooflineReport) -> str:
    lines = [
        f"# GPU Roofline Empirical Report — {report.device_name}",
        "",
        f"- **VRAM**: `{report.vram_gb} GB` | **CUDA**: `{report.cuda_version}`",
        f"- **Sustained Memory Bandwidth**: `{report.sustained_bw_gbps} GB/s`",
        f"- **Measured Compute Ceilings**: FP16 `{report.peak_fp16_tflops} TFLOPS` · BF16 `{report.peak_bf16_tflops} TFLOPS` · FP32 `{report.peak_fp32_tflops} TFLOPS`",
        f"- **Ridge Points**: FP32 `{report.ridge_fp32_flop_per_byte} FLOP/B` · BF16 `{report.ridge_bf16_flop_per_byte} FLOP/B`",
        "",
        "| Kernel | Dtype | Intensity (FLOP/B) | Achieved (TFLOPS) | Eff. BW (GB/s) | Latency (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k in report.kernels:
        lines.append(
            f"| {k.name} | `{k.dtype}` | {k.arithmetic_intensity} | "
            f"{k.achieved_tflops} | {k.achieved_gbps} | {k.elapsed_ms} |"
        )
    lines.append("")
    return "\n".join(lines)


def save_report(report: RooflineReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "roofline_report.json"
    md_path = out_dir / "roofline_report.md"
    json_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return json_path, md_path
