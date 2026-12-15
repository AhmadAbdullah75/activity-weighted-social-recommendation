import math

import torch

from pddsr_comparisons.lightgcn import LightGCN


def test_lightgcn_degree_normalization_layer_average_and_bpr():
    model = LightGCN(2, 3, [[0, 0], [0, 1], [1, 1]], dimension=1, layers=2)
    weights = torch.arange(1., 6.).reshape(-1, 1)
    with torch.no_grad():
        model.embedding.weight.copy_(weights)
    a = 1 / math.sqrt(2)
    adjacency = torch.tensor([[0, 0, a, .5, 0], [0, 0, 0, a, 0],
                              [a, 0, 0, 0, 0], [.5, a, 0, 0, 0], [0, 0, 0, 0, 0]])
    expected = (weights + adjacency @ weights + adjacency @ adjacency @ weights) / 3
    torch.testing.assert_close(model.propagate(), expected)
    users, positives, negatives = (torch.tensor([value]) for value in (0, 0, 2))
    regularization = .01
    margin = expected[0] * (expected[2] - expected[4])
    expected_loss = torch.nn.functional.softplus(-margin).squeeze() + .5 * regularization * (1 + 9 + 25)
    actual = model.bpr(users, positives, negatives, regularization)
    torch.testing.assert_close(actual, expected_loss)
    actual.backward()
    assert torch.isfinite(model.embedding.weight.grad).all()
