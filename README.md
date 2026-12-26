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

- **Empirical Lab Portal & 4K Benchmarks**: https://physmatlab.com/
- **Commercial Licensing & Custom GPU / Optics / AI Optimization**: `licensing@physmatlab.com`

## License

MIT — PhysMat Lab (`hello@physmatlab.com`)
---

## Hosted Zero-Login MCP, Base Mainnet x402 & Pro / Enterprise Suite

- **Connect Instant Remote MCP (Zero Login Free Tier)**: `https://api.physmatlab.com/mcp` — [Live Browser Sandbox & .mcp.json Setup](https://physmatlab.com/mcp.html?utm_source=github&utm_medium=readme&utm_campaign=gpu-roofline-probe)
- **Official Base Mainnet x402 Signal & Tool Manifest**: [`https://api.physmatlab.com/.well-known/x402.json`](https://api.physmatlab.com/.well-known/x402.json) (PayAI gasless EIP-3009 USDC, `.05–.25/call` + 5 free live samples at [`/qed/v1/sample/tomo`](https://api.physmatlab.com/qed/v1/sample/tomo))
- **Pro & Commercial Licensing**: [RatchetGuard Pro ($39/mo) · 4K PBR+SSS Studio Pack ($19–) · 5-Day GPU Roofline Audit ($3,500)](https://physmatlab.com/pricing.html?utm_source=github&utm_medium=readme&utm_campaign=gpu-roofline-probe) · [Enterprise NDA & Custom Pipelines](https://physmatlab.com/enterprise.html?utm_source=github&utm_medium=readme&utm_campaign=gpu-roofline-probe)