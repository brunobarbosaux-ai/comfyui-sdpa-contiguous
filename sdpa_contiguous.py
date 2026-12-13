"""Materialise contiguous k/v before SDPA.

`attention_pytorch` reshapes q/k/v to `(b, s, heads, d)` and then does
`transpose(1, 2)`.  The result is a `(b, heads, s, d)` view that is dense on the
head dim only: for Wan 2.2 14B (40 heads, d=128) the stride between sequence
positions is 5120 instead of 128.

On some ROCm stacks the fused SDPA kernels run that layout several times slower
than the same data made contiguous, without logging anything.  This module
replaces `comfy.ops.scaled_dot_product_attention` with a wrapper that copies
k/v into contiguous memory first, but only when it is worth it.

q is deliberately left alone: measured at 25k and 33.6k tokens it is worth
1.01-1.06x on its own, while k or v alone are worth ~2.3x and both together
~4.8-5.5x.  Copying q would cost bandwidth for nothing, and matches what
diffusers and unsloth do for the same bug.

Everything here is torch-only; `install()` is the only function that imports
ComfyUI.
"""

from __future__ import annotations

import os
import time

import torch

MARKER = "_sdpa_contiguous_patched"
ENV_VAR = "COMFY_SDPA_CONTIGUOUS"

# Below this, the copy costs more than it saves (upstream uses the same idea).
MIN_NUMEL = 1024 * 128
# In auto mode, enable only if contiguous wins by at least this factor.
AUTO_MARGIN = 1.15

_STATS = {"copied": 0, "passed": 0}
_INSTALLED = {"done": False, "mode": None, "gain": None}


def _log(msg: str) -> None:
    print(f"[sdpa-contiguous] {msg}", flush=True)


def _masked(args, kwargs):
    if args:
        return args[0] is not None
    return kwargs.get("attn_mask") is not None


def _needs_contiguous(t) -> bool:
    """True when the last two dims are not a standard row-major (s, d) block."""
    return t.dim() >= 2 and (t.stride(-2) != t.shape[-1] or t.stride(-1) != 1)


def _should_copy(k, v, args, kwargs) -> bool:
    if k.dim() != 4:
        return False
    if k.numel() < MIN_NUMEL:
        return False
    # Masked attention keeps the caller's layout: reshaping around a mask is a
    # different fix and is not needed for the case this exists for.
    if _masked(args, kwargs):
        return False
    return _needs_contiguous(k) or _needs_contiguous(v)


def make_wrapper(orig):
    """Return a patched attention callable around `orig`."""

    def scaled_dot_product_attention(q, k, v, *args, **kwargs):
        if _should_copy(k, v, args, kwargs):
            k, v = k.contiguous(), v.contiguous()
            _STATS["copied"] += 1
        else:
            _STATS["passed"] += 1
        return orig(q, k, v, *args, **kwargs)

    setattr(scaled_dot_product_attention, MARKER, True)
    return scaled_dot_product_attention


def stats() -> dict:
    return dict(_STATS)


def reset_stats() -> None:
    _STATS["copied"] = 0
    _STATS["passed"] = 0


def _time_ms(fn, iters: int) -> float:
    torch.cuda.synchronize()
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iters


def probe(tokens: int = 5070, heads: int = 40, head_dim: int = 128,
          iters: int = 3, dtype=torch.float16) -> float:
    """Time strided vs contiguous-k/v SDPA on this device.

    Returns strided_ms / contiguous_ms, so > 1 means copying k/v is faster.
    """
    device = torch.device("cuda")
    base = [
        torch.randn(1, tokens, heads, head_dim, device=device, dtype=dtype)
        for _ in range(3)
    ]
    q, k, v = (t.transpose(1, 2) for t in base)
    kc, vc = k.contiguous(), v.contiguous()
    sdpa = torch.nn.functional.scaled_dot_product_attention

    slow = _time_ms(lambda: sdpa(q, k, v), iters)
    fast = _time_ms(lambda: sdpa(q, kc, vc), iters)
    del base, q, k, v, kc, vc
    torch.cuda.empty_cache()
    return slow / fast if fast > 0 else 1.0


def install(mode: str | None = None, verbose: bool = True) -> dict:
    """Patch `comfy.ops.scaled_dot_product_attention`.

    mode: "auto" (probe the device), "on", or "off".  Defaults to the
    COMFY_SDPA_CONTIGUOUS environment variable, then "auto".
    """
    chosen = (mode or os.environ.get(ENV_VAR) or "auto").strip().lower()
    if chosen not in ("auto", "on", "off"):
        _log(f"unknown mode {chosen!r}, falling back to auto")
        chosen = "auto"

    try:
        import comfy.ops
    except Exception as exc:  # pragma: no cover - only outside ComfyUI
        return {"installed": False, "mode": chosen, "gain": None,
                "reason": f"comfy.ops unavailable: {exc!r}"}

    current = comfy.ops.scaled_dot_product_attention
    if getattr(current, MARKER, False):
        _INSTALLED.update(done=True, mode=chosen)
        if verbose:
            _log("already installed, nothing to do")
        return {"installed": True, "mode": chosen, "gain": _INSTALLED["gain"],
                "reason": "already installed"}

    if chosen == "off":
        if verbose:
            _log(f"disabled via {ENV_VAR}=off")
        return {"installed": False, "mode": chosen, "gain": None,
                "reason": "disabled by configuration"}

    gain = None
    if chosen == "auto":
        if not torch.cuda.is_available():
            if verbose:
                _log("no CUDA/HIP device, leaving ComfyUI untouched")
            return {"installed": False, "mode": chosen, "gain": None,
                    "reason": "no CUDA/HIP device"}
        try:
            gain = probe()
        except Exception as exc:
            _log(f"probe failed ({exc!r}); disabling. "
                 f"Set {ENV_VAR}=on to force it.")
            return {"installed": False, "mode": chosen, "gain": None,
                    "reason": f"probe failed: {exc!r}"}
        if gain < AUTO_MARGIN:
            if verbose:
                _log(f"contiguous is only {gain:.2f}x faster here "
                     f"(threshold {AUTO_MARGIN}x), leaving ComfyUI untouched")
            return {"installed": False, "mode": chosen, "gain": gain,
                    "reason": "no meaningful gain"}
        if verbose:
            _log(f"probe: contiguous is {gain:.2f}x faster "
                 f"({torch.cuda.get_device_name()})")

    comfy.ops.scaled_dot_product_attention = make_wrapper(current)
    _INSTALLED.update(done=True, mode=chosen, gain=gain)
    if verbose:
        _log(f"enabled (mode={chosen})")
    return {"installed": True, "mode": chosen, "gain": gain, "reason": "ok"}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default=None, choices=("auto", "on", "off"))
    args = parser.parse_args()
    print(install(args.mode))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
