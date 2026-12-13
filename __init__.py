"""ComfyUI entry point.

Nothing is registered as a node: this package is a global patch, applied when
ComfyUI imports the custom node.  Failures are caught so a broken install can
never stop ComfyUI from starting.
"""

from .sdpa_contiguous import install

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

try:
    install()
except Exception as exc:  # pragma: no cover - defensive
    print(f"[sdpa-contiguous] install failed: {exc!r}", flush=True)
