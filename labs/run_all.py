"""Run every lab end-to-end and write the measured metrics to results/metrics.json."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import lab1_convolution_lti as lab1
import lab2_sampling_aliasing as lab2
import lab3_fft as lab3
import lab4_heart_rate as lab4
import lab5_image_denoise as lab5
import lab6_feedback_control as lab6

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> None:
    metrics = {}
    for name, mod in [
        ("lab1_convolution_lti", lab1),
        ("lab2_sampling_aliasing", lab2),
        ("lab3_fft", lab3),
        ("lab4_heart_rate", lab4),
        ("lab5_image_denoise", lab5),
        ("lab6_feedback_control", lab6),
    ]:
        print(f"\n===== {name} =====")
        metrics[name] = mod.main()

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "metrics.json")
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
