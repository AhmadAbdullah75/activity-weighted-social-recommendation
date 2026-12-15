import numpy as np
import torch

from pddsr_comparisons.graphrec import Attention, GraphRec, Neighborhood


def test_neighborhood_attention_matches_group_softmax_with_empty_owner():
    graph = Neighborhood([0, 2, 0], [1, 4, 3], 3)
    owners, neighbors, _ = graph.edges(torch.tensor([2, 1, 0]))
    assert owners.tolist() == [0, 2, 2]
    assert neighbors.tolist() == [4, 1, 3]
    attention = Attention(1)
    with torch.no_grad():
        attention.logits[0].weight[:] = torch.tensor([[1., 0.]])
        attention.logits[0].bias.zero_()
        attention.logits[2].weight.fill_(1.)
        attention.project.weight.fill_(1.)
        attention.project.bias.zero_()
    scores = neighbors.float().unsqueeze(1)
    expected = (scores[1:, 0].softmax(dim=0) * scores[1:, 0]).sum()
    output = attention(torch.zeros(3, 1), owners, scores)
    torch.testing.assert_close(output.flatten(), torch.stack((torch.tensor(4.), torch.tensor(0.), expected)))


def test_graphrec_fractional_opinions_and_cached_pair_scoring():
    model = GraphRec(3, 3, np.array([[0, 0], [0, 1], [1, 0]]), np.array([2., 3.5, 5.]),
                     np.array([[0, 1], [1, 2]]), 2, 0.)
    opinion = model.opinion(torch.tensor([3.5, 5.]))
    expected = torch.stack(((model.opinions.weight[2] + model.opinions.weight[3]) / 2, model.opinions.weight[4]))
    torch.testing.assert_close(opinion, expected)
    users, items = torch.tensor([0, 1, 0, 2]), torch.tensor([1, 1, 0, 2])
    scores = model(users, items)
    u, i = model.user_vectors(torch.arange(3)), model.item_vectors(torch.arange(3))
    torch.testing.assert_close(scores, model.score(u[users], i[items]))
    scores.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
