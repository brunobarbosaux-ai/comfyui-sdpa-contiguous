#!/usr/bin/env python3
"""Microbenchmark: strided vs contiguous q/k/v for SDPA.

No models, no ComfyUI, no downloads.  Allocates synthetic attention tensors in
the layout `attention_pytorch` produces (a `(b, heads, s, d)` view whose
sequence stride is `heads * d`) and times it against the same data made
contiguous.  A gain well above 1.0 means the fallback path is slow on your
stack and this package will help.

    python bench_sdpa.py
    python bench_sdpa.py --tokens 5070 33600 --backend all
"""

from __future__ import annotations

import argparse
import time

import torch

DEFAULT_TOKENS = (5070, 25200, 32760, 33600)


def human_bytes(n: int) -> str:
    return f"{n / 1024 ** 2:.1f} MB"


def measure(sdpa, tensors, iters: int) -> float:
    for _ in range(2):
        sdpa(*tensors)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        sdpa(*tensors)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iters


def tflops(tokens: int, heads: int, head_dim: int, ms: float) -> float:
    # Two batched matmuls per head: 2 * s^2 * d each, so 4 * s^2 * d * h.
    flops = 4.0 * tokens * tokens * head_dim * heads
    return flops / (ms / 1000.0) / 1e12


def backend_contexts(names):
    if names == ["default"]:
        return [("default", None)]
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except Exception:
        print("sdpa_kernel not available in this torch build; only 'default'")
        return [("default", None)]

    table = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
    }
    chosen = list(table) if names == ["all"] else names
    out = []
    for name in chosen:
        if name not in table:
            print(f"unknown backend {name!r}, skipping")
            continue
        out.append((name, table[name]))
    return out or [("default", None)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, nargs="+", default=list(DEFAULT_TOKENS),
                        help="sequence lengths to test (default: Wan 2.2 shapes)")
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--backend", nargs="+", default=["default"],
                        choices=["default", "flash", "efficient", "math", "cudnn", "all"])
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("No CUDA/HIP device available. This benchmark needs a GPU.")
        return 2

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "?")

    print(f"device     : {torch.cuda.get_device_name(0)}")
    print(f"arch       : {arch}")
    print(f"torch      : {torch.__version__}  hip {getattr(torch.version, 'hip', 'n/a')}")
    print(f"L2 cache   : {human_bytes(props.L2_cache_size)}")
    print(f"dtype      : {args.dtype}   heads {args.heads}   head_dim {args.head_dim}")
    print()
    header = (f"{'backend':<10} {'tokens':>7} {'strided ms':>11} {'contig ms':>10} "
              f"{'gain':>7} {'TF/s str':>9} {'TF/s ctd':>9}")
    print(header)
    print("-" * len(header))

    sdpa = torch.nn.functional.scaled_dot_product_attention
    best = 0.0

    for tokens in args.tokens:
        try:
            base = [torch.randn(1, tokens, args.heads, args.head_dim,
                                device=device, dtype=dtype) for _ in range(3)]
        except RuntimeError as exc:
            print(f"{'?':<10} {tokens:>7}  allocation failed: {exc}")
            continue
        strided = [t.transpose(1, 2) for t in base]
        dense = [t.contiguous() for t in strided]

        for name, be in backend_contexts(args.backend):
            try:
                if be is None:
                    slow = measure(sdpa, strided, args.iters)
                    fast = measure(sdpa, dense, args.iters)
                else:
                    with torch.nn.attention.sdpa_kernel([be]):
                        slow = measure(sdpa, strided, args.iters)
                        fast = measure(sdpa, dense, args.iters)
            except Exception as exc:
                print(f"{name:<10} {tokens:>7}  skipped ({type(exc).__name__})")
                continue

            gain = slow / fast if fast else 0.0
            best = max(best, gain)
            print(f"{name:<10} {tokens:>7} {slow:>11.1f} {fast:>10.1f} {gain:>6.2f}x "
                  f"{tflops(tokens, args.heads, args.head_dim, slow):>9.1f} "
                  f"{tflops(tokens, args.heads, args.head_dim, fast):>9.1f}")

        del base, strided, dense
        torch.cuda.empty_cache()

    print()
    if best >= 1.5:
        print(f"verdict: affected - contiguous is up to {best:.2f}x faster here.")
        print("         Install comfyui-sdpa-contiguous (mode auto will enable itself).")
    elif best >= 1.15:
        print(f"verdict: marginal - best gain {best:.2f}x. Auto mode may stay off.")
    else:
        print(f"verdict: not affected - best gain {best:.2f}x. "
              "Your stack handles the strided layout fine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
