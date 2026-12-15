import numpy as np
import torch

from pddsr_comparisons.svdpp import SVDPlusPlus


def test_svdpp_uses_complete_training_history_and_shared_item_gradient():
    data = dict(user_ids=np.arange(3), item_ids=np.arange(4),
                pairs=np.array([[0, 0], [0, 1], [0, 2], [1, 1], [2, 3]]),
                ratings=np.array([3., 1., 5., 2., 5.]))
    arrays = dict(train=np.array([0, 1, 3]), user_activity=np.array([2, 1, 0]), item_count=np.array([1, 2, 0, 0]))
    model = SVDPlusPlus(data, arrays, 1)
    with torch.no_grad():
        model.user_factors.weight[:, 0] = torch.tensor([1., 2., 0.])
        model.implicit_factors.weight[:, 0] = torch.tensor([2., 4., 100., 100.])
        model.item_factors.weight[:, 0] = torch.tensor([2., 1., 0., 0.])
        model.user_bias.weight[0, 0] = .5
        model.item_bias.weight[0, 0] = .25
    scores = model(torch.tensor([0, 1, 0, 2]), torch.tensor([0, 1, 1, 0]))
    torch.testing.assert_close(scores, torch.tensor([2.75 + 2 * (1 + 6 / np.sqrt(2)), 8.,
                                                     3.5 + 6 / np.sqrt(2), 2.25], dtype=torch.float32))
    scores.sum().backward()
    torch.testing.assert_close(model.implicit_factors.weight.grad.flatten(),
                               torch.tensor([3 / np.sqrt(2), 1 + 3 / np.sqrt(2), 0., 0.], dtype=torch.float32))
