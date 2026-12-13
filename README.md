# comfyui-sdpa-contiguous

Makes Wan 2.2 (and anything else using ComfyUI's `attention_pytorch`) up to
**5.9× faster in attention** and **2.2× faster end to end** on AMD RDNA3, by
copying **k/v — not q** — into contiguous memory before SDPA.

On an RX 7900 XTX (gfx1100), ROCm 10.1, torch 2.14, a Wan 2.2 14B clip at
640×480×81 drops from **327.1 s to 152.3 s**. Same graph, same machine, the only
difference is this node.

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
kernels then run it several times slower than contiguous k/v. The tensors are
large: at 33,600 tokens each one is 344 MB, and k+v together are 688 MB, against
6 MB of L2.

## Does it affect your card?

```bash
git clone https://github.com/brunobarbosaux-ai/comfyui-sdpa-contiguous.git
cd comfyui-sdpa-contiguous
python bench_sdpa.py            # no models, no ComfyUI, ~1 minute
```

`bench_sdpa.py` builds the same shapes and prints the gains for your device,
with a verdict. If the best gain is under ~1.15×, this package leaves your
install untouched in `auto` mode.

## Install

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/brunobarbosaux-ai/comfyui-sdpa-contiguous.git
# restart ComfyUI
```

On startup you should see:

```
[sdpa-contiguous] probe: contiguous is 1.21x faster (AMD Radeon RX 7900 XTX)
[sdpa-contiguous] enabled (mode=auto)
```

or, if your stack doesn't need it:

```
[sdpa-contiguous] contiguous is only 1.03x faster here (threshold 1.15x), leaving ComfyUI untouched
```

Do **not** reach for a faster attention backend expecting the same win: the
penalty applies to flash, mem-efficient and math alike, so switching backends
cannot recover it.

## Configuration

| variable | values | default |
|---|---|---|
| `COMFY_SDPA_CONTIGUOUS` | `auto`, `on`, `off` | `auto` |

`auto` runs a one-off probe at startup (~0.2 s) and patches only if copying k/v
wins by at least 1.15×. `on` forces it, `off` disables it without uninstalling.

## Results

Synthetic attention, fp16, 40 heads × 128, default backend:

| tokens | strided | k/v contiguous | gain | TF/s strided | TF/s k/v |
|---|---|---|---|---|---|
| 5,070 | 17.2 ms | 14.4 ms | 1.19× | 30.6 | 36.5 |
| 25,200 | 1,722.7 ms | 322.7 ms | 5.34× | 7.5 | 40.3 |
| 32,760 | 3,130.7 ms | 553.6 ms | 5.66× | 7.0 | 39.7 |
| 33,600 | 3,468.6 ms | 592.7 ms | **5.85×** | 6.7 | 39.0 |

Not a missing kernel — every backend is affected equally at 25,200 tokens:

| backend | strided | k/v contiguous | gain |
|---|---|---|---|
| flash | 1,580.1 ms | 317.2 ms | 4.98× |
| mem-efficient | 1,538.5 ms | 317.5 ms | 4.85× |
| math | not usable (materialises s²) | | |

### Why only k/v

`python bench_sdpa.py --variants` measures each tensor separately:

| copied | 25,200 tokens | 33,600 tokens |
|---|---|---|
| nothing (baseline) | 1,639 ms | 3,364 ms |
| q only | 1.07× | 1.06× |
| k only | 2.25× | 2.71× |
| v only | 2.20× | 2.50× |
| **k+v** | **4.80×** | **5.76×** |
| q+k+v | 5.08× | 6.01× |

Copying q buys ~5% for another third of the copy bandwidth, so it is skipped.
That also matches what [diffusers](https://github.com/huggingface/diffusers/pull/15291)
and [unsloth](https://github.com/unslothai/unsloth/pull/22475) do for the same
bug on this hardware.

### End to end

Wan 2.2 14B T2V, 640×480×81, 4-step LightX2V LoRAs, CFG 1, stock ComfyUI with
`--disable-all-custom-nodes` versus the same graph with this node:

| | stock | with node |
|---|---|---|
| wall | 327.1 s | **152.3 s** (2.15×) |
| high-noise steps | 68.5 s/step | 21.6 s/step |
| low-noise steps | 66.5 s/step | 21.0 s/step |

At 640×640×81 the same attention fix takes sampling from 136.2 s/step to
~34 s/step, and the 20-step CFG 3.5 quality path from 1,828 s to 882 s.
Linears are already at hardware peak (8.5–9.2 s/step for everything that is not
attention), so the entire gap is attention.

## How it works

`sdpa_contiguous.py` wraps `comfy.ops.scaled_dot_product_attention` and
materialises contiguous k/v before the call. It deliberately does nothing for:

- **masked attention** — cross-attention keeps the caller's layout, which is
  why only self-attention gets faster (0.35 s vs 10.8 ms per layer);
- **small tensors** (< 128k elements), where the copy would cost more than it
  saves;
- **3-D inputs** and k/v that are already contiguous;
- **q**, which is measured as irrelevant above.

The copy is cheap: 516 MB at 25,200 tokens, well under a millisecond at this
bandwidth, against ~1.4 s saved per layer.

The patch is idempotent (a marker attribute prevents double-wrapping) and a
failure at install time is logged, never raised — a custom node must not stop
ComfyUI from booting.

## Compatibility

Tested against ComfyUI 0.46.0 with torch 2.14.0+rocm10.1 on gfx1100. It depends
only on `comfy.ops.scaled_dot_product_attention` existing, and passes every
argument through untouched. If that attribute is ever renamed, the install is
skipped with a clear log line rather than crashing.

**Load order:** ComfyUI imports custom nodes alphabetically. This patch applies
globally at import, so if you also run another node that wraps SDPA, install
this one so it loads first (e.g. keep an `aaa-` prefix on the directory name).

## Upstream

ComfyUI already works around this layout in `comfy/ops.py` with
`SDPA_CONTIGUOUS_KV_L2_SIZE`: it copies **k/v only**, and only when k+v exceeds
L2. That is the same fix this package applies — but the arch check is hard gated
to `gfx1151`, so `gfx1100` never reaches it. This package is the stopgap while
that gate is widened upstream.

## Development

```bash
python -m unittest discover -s tests -v                        # CPU
SDPA_TEST_DEVICE=cuda python -m unittest discover -s tests -v  # GPU
python bench_sdpa.py --variants
python bench_sdpa.py --tokens 33600 --backend all
```

The tests assert that the copy does not change results
(`torch.testing.assert_close` against the unpatched call) and that masked,
small, 3-D, already-contiguous and q-only-strided inputs are passed through
without copying.

## License

GPL-3.0, matching ComfyUI. See [LICENSE](LICENSE).
