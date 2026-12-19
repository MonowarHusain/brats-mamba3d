"""Small CPU regressions for physical masking and SSM conditioning."""
import itertools
import unittest
from unittest.mock import patch

import torch

from models.mc_mamba3d import MCMamba3D
from models.s6_modulated import ModalityConditionedS6Block3D, compute_modality_context
from train import sliding_window_predict


class ModelMaskingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(42)
        self.model = MCMamba3D(base_ch=2, d_state=2).eval()
        self.blocks = [m for m in self.model.modules() if isinstance(m, ModalityConditionedS6Block3D)]
        # The normal zero initialization would hide a broken bypass.
        with torch.no_grad():
            for block in self.blocks:
                block.mod_net[-1].weight.normal_(std=0.2)
                block.mod_net[-1].bias.fill_(0.6)
        self.x = torch.randn(2, 4, 13, 14, 15)
        self.v = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 0]])

    @torch.no_grad()
    def test_all_subsets_both_heads(self):
        v = torch.tensor(list(itertools.product([0., 1.], repeat=4))[1:])
        x = torch.randn(15, 4, 13, 14, 15)
        missing = (v == 0)[:, :, None, None, None]
        clean = x.masked_fill(missing, 0)
        for disabled in (False, True):
            expected = self.model(clean, v, no_mod_cond=disabled)
            self.assertEqual(expected[0].shape, (15, 3, 13, 14, 15))
            self.assertEqual(expected[1].shape, (15, 1))
            for value in (1e5, float("nan"), float("inf"), -float("inf")):
                with self.subTest(disabled=disabled, value=value):
                    actual = self.model(x.masked_fill(missing, value), v, no_mod_cond=disabled)
                    for a, b in zip(actual, expected):
                        self.assertTrue(torch.isfinite(a).all())
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_invalid_masks(self):
        for v in (self.v[0], self.v[:1], self.v[:, :3], self.v.unsqueeze(-1),
                  torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]])):
            with self.assertRaises(ValueError):
                self.model(self.x, v)
        for value in (-1, 2, 0.5, float("nan"), float("inf")):
            v = self.v.float()
            v[0, 1] = value
            with self.assertRaises(ValueError):
                self.model(self.x, v, no_mod_cond=True)

    def test_gradients(self):
        for disabled in (False, True):
            self.model.zero_grad(set_to_none=True)
            x = self.x.masked_fill((self.v == 0)[:, :, None, None, None], float("nan")).requires_grad_()
            seg, et = self.model(x, self.v, no_mod_cond=disabled)
            (seg.square().mean() + et.square().mean()).backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(x.grad[self.v == 0].count_nonzero(), 0)
            self.assertGreater(x.grad[self.v == 1].count_nonzero(), 0)
            for block in self.blocks:
                for p in block.mod_net.parameters():
                    self.assertEqual(p.grad is None, disabled)
                for layer in (block.dt_proj, block.B_proj, block.C_proj):
                    grad = layer.weight.grad
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.count_nonzero(), 0)

    @torch.no_grad()
    def test_bypass_matches_zero_delta_offset_and_unit_write_gate(self):
        self.assertEqual(len(self.blocks), 7)
        conditioned = self.model(self.x, self.v)
        with patch("models.mc_mamba3d.compute_modality_context", side_effect=AssertionError):
            ablated = self.model(self.x, self.v, no_mod_cond=True)
        self.assertFalse(torch.equal(conditioned[0], ablated[0]))
        for block in self.blocks:
            block.mod_net[-1].weight.zero_()
            block.mod_net[-1].bias.zero_()
        reference = self.model(self.x, self.v)
        torch.testing.assert_close(ablated, reference, rtol=0, atol=0)

    def test_statistics_ignore_missing(self):
        x = torch.tensor([2., float("nan"), 6., float("inf")]).view(1, 4, 1, 1, 1)
        ctx = compute_modality_context(x, self.v[:1])
        torch.testing.assert_close(ctx.flatten(), torch.tensor([4., 1., 0., 1., 0.]))

    @torch.no_grad()
    def test_sliding_window(self):
        x, v = self.x[:1], self.v[:1].bool()
        for disabled in (False, True):
            seg, et = self.model(x, v, no_mod_cond=disabled)
            with patch("torch.amp.autocast", return_value=torch.no_grad()):
                probs, score = sliding_window_predict(
                    self.model, x, v, patch_size=x.shape[2:], no_mod_cond=disabled
                )
            torch.testing.assert_close(probs, seg.sigmoid())
            self.assertEqual(score, et.sigmoid().item())
