# gpu-roofline-probe

Measure your GPU's **real sustained VRAM bandwidth** and **FP32 / BF16 / FP16 compute ceilings** in seconds, and export a publication-ready dark-mode Roofline chart + Markdown table.

## Why?

Marketing specs rarely match real-world PyTorch/CUDA ceilings—especially on laptop GPUs, power-limited cards, and quantized inference workloads. Knowing your real **Ridge Point (FLOP/Byte)** immediately tells you whether a kernel is memory-bound or compute-bound.

## Quick Start

```bash
pip install -e .
gpu-roofline-probe --out results/
```

For CI or CPU-only preview:

```bash
gpu-roofline-probe --mock --out results/
```

## Outputs

- `results/roofline_report.md` — Markdown benchmark table ready for GitHub / blog posts
- `results/roofline_report.json` — Structured telemetry data
- `results/roofline_chart.png` — Dark-mode log-log Roofline diagram

## Live Showcase & Licensing

- **Empirical Lab Portal & 4K Benchmarks**: https://physmat-lab.github.io/
- **Commercial Licensing & Custom GPU / Optics / AI Optimization**: `fanmo2004@outlook.com`

## License

MIT — MoFan · PhysMat Lab (`fanmo2004@outlook.com`)
