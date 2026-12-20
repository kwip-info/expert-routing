"""Analytical and numerical checks for the worked example."""
import unittest

import torch

from routing import EXPERTS, LOGITS, ROUTES, TARGET, compare, route


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.logits = torch.tensor(LOGITS, dtype=torch.float64, requires_grad=True)
        self.experts = torch.tensor(EXPERTS, dtype=torch.float64)

    def test_dense_matches_dot_product(self):
        expected = self.logits.softmax(0).dot(self.experts)
        torch.testing.assert_close(route(self.logits, self.experts, 3, False), expected)

    def test_singleton_normalization_blocks_only_router_path(self):
        experts = self.experts.requires_grad_()
        output = route(self.logits, experts, 1, True)
        loss = (output - TARGET).square()
        router_grad, expert_grad = torch.autograd.grad(loss, (self.logits, experts))
        self.assertEqual(output.item(), 3.0)
        self.assertEqual(loss.item(), 4.0)
        self.assertLess(router_grad.norm().item(), 1e-12)
        torch.testing.assert_close(expert_grad, experts.new_tensor([4., 0., 0.]))

    def test_controls_retain_signal(self):
        results = compare()
        for name in ("dense", "top1", "normalized_top2"):
            with self.subTest(route=name):
                self.assertGreater(results[name][2], 1e-6)

    def test_changing_winner_changes_output(self):
        flipped = self.logits.flip(0)
        self.assertEqual(route(flipped, self.experts, 1, True).item(), -1.0)

    def test_finite_differences_away_from_ties(self):
        # The logit gap is 1. Perturbations of 1e-6 preserve the selected set.
        for name, args in ROUTES.items():
            with self.subTest(route=name):
                def loss(x):
                    return (route(x, self.experts, *args) - TARGET).square()

                self.assertTrue(torch.autograd.gradcheck(loss, (self.logits,)))


if __name__ == "__main__":
    unittest.main()
