# comfyui-sdpa-contiguous

Makes Wan 2.2 (and anything else using ComfyUI's `attention_pytorch`) up to
**4× faster** on AMD RDNA3 by fixing the q/k/v memory layout that the fused
SDPA kernels run slowly — silently, with no error and no log line.

Measured on an RX 7900 XTX (gfx1100), ROCm 10.1, torch 2.14: Wan 2.2 14B
sampling drops from **136 s/step to 34 s/step** at 640×640×81.

## The problem

`attention_pytorch` reshapes q/k/v to `(b, s, heads, d)` and then transposes:

```python
q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))
```

That view is dense on the head dim only. For Wan 2.2 14B (40 heads, d=128), the
stride between sequence positions is **5120 instead of 128**:

```
q shape=(1, 40, 5070, 128)  stride=(25958400, 128, 5120, 1)  contiguous=False
```

PyTorch accepts this layout, so nothing warns you. On this stack the fused
kernels then run it about 5–6× slower than the same data made contiguous:

| tokens | strided | contiguous | gain | TF/s strided | TF/s contiguous |
|---|---|---|---|---|---|
| 5,070 | 18.2 ms | 14.2 ms | 1.28× | 29.0 | 37.0 |
| 25,200 | 1,605.5 ms | 324.3 ms | **4.95×** | 8.1 | 40.1 |
| 32,760 | 3,245.6 ms | 515.3 ms | **6.30×** | 6.8 | 42.7 |
| 33,600 | 3,475.6 ms | 562.2 ms | **6.18×** | 6.7 | 41.1 |

It is not a missing kernel — every backend is affected equally:

| backend | strided | contiguous | gain |
|---|---|---|---|
| flash | 1,659.7 ms | 317.4 ms | 5.23× |
| mem-efficient | 1,643.2 ms | 317.6 ms | 5.17× |
| math | not usable (materialises s²) | | |

## Does it affect your card?

```bash
git clone https://github.com/brunobarbosaux-ai/comfyui-sdpa-contiguous.git
cd comfyui-sdpa-contiguous
python bench_sdpa.py            # no models, no ComfyUI, ~1 minute
```

`bench_sdpa.py` builds the same synthetic shapes and prints the table above for
your device, with a verdict. If the gain is under ~1.15×, this package will
leave your install untouched in `auto` mode.

## Install

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/brunobarbosaux-ai/comfyui-sdpa-contiguous.git
# restart ComfyUI
```

On startup you should see one of:

```
[sdpa-contiguous] probe: contiguous is 1.28x faster (AMD Radeon RX 7900 XTX)
[sdpa-contiguous] enabled (mode=auto)
```

or, if your stack doesn't need it:

```
[sdpa-contiguous] contiguous is only 1.02x faster here (threshold 1.15x), leaving ComfyUI untouched
```

Do **not** switch ComfyUI to a faster attention backend expecting the same
win — the penalty applies to flash, mem-efficient and math alike.

## Configuration

| variable | values | default |
|---|---|---|
| `COMFY_SDPA_CONTIGUOUS` | `auto`, `on`, `off` | `auto` |

`auto` runs a one-off probe at startup (~0.4 s) and patches only if contiguous
wins by at least 1.15×. `on` forces it, `off` disables it without uninstalling.

## Results

Sampling cost, Wan 2.2 14B fp8, 4-step LightX2V LoRAs, CFG 1, 81 frames. The
per-step numbers are host-RAM independent, so they isolate this fix:

| resolution | tokens | before | after | gain |
|---|---|---|---|---|
| 640×640 | 33,600 | 136.2 s/step | **34.0 s/step** | 4.0× |
| 832×480 | 32,760 | ~95 s/step | **32.8 s/step** | 2.9× |
| 640×480 | 25,200 | — | **21.4 s/step** | — |

End to end including model loads, on the same machine:

| job | before | after |
|---|---|---|
| T2V 640×640×81, 4 steps | 647 s | 213 s |
| T2V 640×480×81, 20 steps, CFG 3.5 | 1,828 s | 882 s |

The 20-step number matters because it is the quality path, and it shows the win
survives CFG batching: 42.1 s/step is exactly two conditional/unconditional
forwards at 21.0 s each.

## How it works

`sdpa_contiguous.py` wraps `comfy.ops.scaled_dot_product_attention` and
materialises contiguous q/k/v before the call. The copy is ~1 GB per step at
640×640 (~30 ms) against ~105 s/step saved.

It deliberately does nothing for:

- **masked attention** — cross-attention keeps the caller's layout, which is
  why only self-attention gets faster (0.35 s vs 10.8 ms per layer);
- **small tensors** (< 128k elements), where the copy would cost more than it
  saves;
- **3-D inputs** and inputs that are already contiguous.

The patch is idempotent (a marker attribute prevents double-wrapping) and
failure at install time is logged, never raised — a custom node must not stop
ComfyUI from booting.

## Compatibility

Tested against ComfyUI 0.46.0 with torch 2.14.0+rocm10.1 on gfx1100. It depends
only on `comfy.ops.scaled_dot_product_attention` existing, and passes arguments
through untouched, so it should survive most ComfyUI updates. If the attribute
is ever renamed, the install is skipped with a clear log line rather than
crashing.

**Load order:** ComfyUI imports custom nodes alphabetically. This patch applies
globally at import, so if you also run another node that wraps SDPA, install
this one so it loads first (e.g. rename the folder to
`aaa-comfyui-sdpa-contiguous` or keep an `aaa-` prefix in the directory name).

## Upstream

ComfyUI already works around part of this: `comfy/ops.py` has
`SDPA_CONTIGUOUS_KV_L2_SIZE`, but it makes **k/v only** contiguous and is hard
gated to `gfx1151`. `gfx1100` never reaches it. This package is the stopgap
while a generalized fix is proposed upstream; if it lands, uninstall this node.

## Development

```bash
python -m unittest discover -s tests -v                      # CPU
SDPA_TEST_DEVICE=cuda python -m unittest discover -s tests -v  # GPU
python bench_sdpa.py --tokens 33600 --backend all
```

The tests assert that the copy does not change results (`torch.testing.assert_close`
against the unpatched call), and that masked, small, 3-D and already-contiguous
inputs are passed through without copying.

## License

GPL-3.0, matching ComfyUI. See [LICENSE](LICENSE).
