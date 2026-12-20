"""Trace a scalar task loss back to three router logits. Run with python routing.py."""

import torch

LOGITS = (2.0, 1.0, 0.0)
EXPERTS = (3.0, 1.0, -1.0)
TARGET = 1.0
# Each row gives the number of selected experts and whether to rescale their weights.
ROUTES = {
    "dense": (3, False),
    "top1": (1, False),
    "normalized_top1": (1, True),
    "normalized_top2": (2, True),
}


def route(logits, experts, k, normalize):
    """Mix scalar outputs for a single token using the k highest probabilities."""
    probabilities = logits.softmax(dim=-1)
    weights, indices = probabilities.topk(k)
    if normalize:
        # With k=1 the only weight is p/p. Its derivative is zero.
        weights = weights / weights.sum()
    return (weights * experts[indices]).sum()


def compare():
    """Report prediction, squared error, and L2 norm of its router gradient."""
    logits = torch.tensor(LOGITS, dtype=torch.float64, requires_grad=True)
    experts = torch.tensor(EXPERTS, dtype=torch.float64)
    results = {}
    for name, (k, normalize) in ROUTES.items():
        prediction = route(logits, experts, k, normalize)
        loss = (prediction - TARGET).square()
        (gradient,) = torch.autograd.grad(loss, logits)
        results[name] = prediction.item(), loss.item(), gradient.norm().item()
    return results


if __name__ == "__main__":
    print(f"{'route':<18} {'prediction':>12} {'loss':>12} {'gradient norm':>16}")
    for name, (prediction, loss, norm) in compare().items():
        print(f"{name:<18} {prediction:12.5f} {loss:12.5f} {norm:16.6f}")
