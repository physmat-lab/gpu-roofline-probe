"""Unit tests for gpu-roofline-probe."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gpu_roofline_probe.bench import run_benchmark, save_report  # noqa: E402
from gpu_roofline_probe.plot import render_roofline_chart  # noqa: E402


class GpuRooflineProbeTests(unittest.TestCase):
    def test_mock_report_and_chart(self) -> None:
        report = run_benchmark(mock=True)
        self.assertGreater(report.sustained_bw_gbps, 100.0)
        self.assertGreater(report.peak_fp16_tflops, report.peak_fp32_tflops)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            jp, mp = save_report(report, out_dir)
            self.assertTrue(jp.exists())
            self.assertTrue(mp.exists())
            cp = render_roofline_chart(report, out_dir / "roofline.png")
            self.assertTrue(cp.exists())
            self.assertGreater(cp.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
