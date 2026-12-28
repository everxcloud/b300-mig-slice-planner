#!/usr/bin/env python3
"""Pick the smallest NVIDIA B300 288GB option that fits a model, and compare its hourly cost.

Prices: EverXCloud public feed, read 2026-12-28 00:02 UTC (see b300-offers-2026-12-28.csv).
Edit OPTIONS when prices change. Memory rule of thumb: weights = params (billions) x bytes per param,
plus a headroom share for KV cache, activations and the CUDA context.

    python3 plan.py 70 fp8            # 70B model in FP8
    python3 plan.py 8 bf16 --headroom 0.5
"""
import argparse

BYTES = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0, "fp4": 0.5, "int4": 0.5}

# name, usable memory GB, on-demand USD/h, interruptible USD/h (None = not offered)
OPTIONS = [
    ("MIG 1g.34gb slice (Marketplace)", 34, 1.75, 1.17),
    ("MIG 2g.67gb slice (Marketplace)", 67, 2.70, 1.81),
    ("MIG 3g.135gb slice (Marketplace)", 135, 4.62, 3.10),
    ("Full B300 288GB (Marketplace)", 288, 7.70, None),
    ("Full B300 288GB (Premium, 8-GPU node, per GPU)", 288, 9.90, 8.35),
]


def need_gb(params_b: float, dtype: str, headroom: float) -> float:
    return params_b * BYTES[dtype] * (1 + headroom)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("params_b", type=float, help="model size in billions of parameters")
    p.add_argument("dtype", choices=sorted(BYTES))
    p.add_argument("--headroom", type=float, default=0.3, help="share added for KV cache etc. (default 0.3)")
    p.add_argument("--hours", type=float, default=730, help="hours per month you keep it (default 730)")
    a = p.parse_args()
    need = need_gb(a.params_b, a.dtype, a.headroom)
    print(f"Needs about {need:.0f} GB ({a.params_b:g}B {a.dtype}, +{a.headroom:.0%} headroom)")
    for name, gb, od, intr in OPTIONS:
        if gb < need:
            continue
        line = f"  {name:48s} {gb:>3d} GB  ${od:5.2f}/h  ${od / gb:.4f}/GB-h  ${od * a.hours:,.0f} for {a.hours:g} h"
        if intr:
            line += f"  (interruptible ${intr:.2f}/h)"
        print(line)
    if need > 288:
        print("  Does not fit one B300: split the model across GPUs (tensor parallel) or quantize further.")


if __name__ == "__main__":
    main()
