"""Correctness tests for the contiguous k/v wrapper.

Run from the repo root:

    python -m unittest discover -s tests -v
    SDPA_TEST_DEVICE=cuda python -m unittest discover -s tests -v

The copy must not change results: the wrapper only reorders memory, so the
output has to match the unpatched call on the same values.
"""

from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sdpa_contiguous import MARKER, make_wrapper, reset_stats, stats  # noqa: E402

DEVICE = os.environ.get("SDPA_TEST_DEVICE", "cpu")
DTYPE = torch.float16 if DEVICE != "cpu" else torch.float32
ORIG = torch.nn.functional.scaled_dot_product_attention


def make_qkv(b=1, h=4, s=512, d=64):
    gen = torch.Generator(device="cpu").manual_seed(0)
    base = [torch.randn(b, s, h, d, generator=gen).to(DEVICE, DTYPE) for _ in range(3)]
    return [t.transpose(1, 2) for t in base]


class EquivalenceTest(unittest.TestCase):
    def setUp(self):
        reset_stats()
        self.patched = make_wrapper(ORIG)

    def test_marker_is_set(self):
        self.assertTrue(getattr(self.patched, MARKER, False))

    def test_strided_input_is_not_contiguous(self):
        q, _, _ = make_qkv()
        self.assertFalse(q.is_contiguous())

    def test_output_matches_contiguous_reference(self):
        q, k, v = make_qkv()
        got = self.patched(q, k, v)
        want = ORIG(q.contiguous(), k.contiguous(), v.contiguous())
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
        self.assertEqual(stats()["copied"], 1)

    def test_q_only_strided_is_passed_through(self):
        q, k, v = make_qkv()
        kc, vc = k.contiguous(), v.contiguous()
        got = self.patched(q, kc, vc)
        want = ORIG(q, kc, vc)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
        self.assertEqual(stats()["copied"], 0)

    def test_small_inputs_are_passed_through(self):
        q, k, v = make_qkv(s=64)  # 16k elements, below MIN_NUMEL
        got = self.patched(q, k, v)
        want = ORIG(q, k, v)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
        self.assertEqual(stats()["copied"], 0)

    def test_masked_inputs_are_passed_through(self):
        q, k, v = make_qkv()
        mask = torch.zeros(1, 1, q.shape[-2], k.shape[-2], device=DEVICE, dtype=DTYPE)
        got = self.patched(q, k, v, mask)
        want = ORIG(q, k, v, mask)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
        self.assertEqual(stats()["copied"], 0)

    def test_kwarg_mask_is_honoured(self):
        q, k, v = make_qkv()
        mask = torch.zeros(1, 1, q.shape[-2], k.shape[-2], device=DEVICE, dtype=DTYPE)
        got = self.patched(q, k, v, attn_mask=mask)
        want = ORIG(q, k, v, attn_mask=mask)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
        self.assertEqual(stats()["copied"], 0)

    def test_contiguous_input_is_passed_through(self):
        q, k, v = make_qkv()
        got = self.patched(q.contiguous(), k.contiguous(), v.contiguous())
        want = ORIG(q.contiguous(), k.contiguous(), v.contiguous())
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
        self.assertEqual(stats()["copied"], 0)

    def test_3d_input_is_passed_through(self):
        q, k, v = make_qkv()
        q3, k3, v3 = (t.squeeze(0) for t in (q, k, v))
        got = self.patched(q3, k3, v3)
        want = ORIG(q3, k3, v3)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
        self.assertEqual(stats()["copied"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
