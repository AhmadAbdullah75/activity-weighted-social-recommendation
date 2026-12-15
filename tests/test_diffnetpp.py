import torch

from pddsr_comparisons.diffnetpp import DiffNetPlusPlus


def test_diffnetpp_residual_diffusion_uses_directed_social_edges_and_both_channels():
    model = DiffNetPlusPlus(2, 2, [[0, 0], [1, 1]], [[0, 1]], dimension=1, layers=1)
    with torch.no_grad():
        for p in model.layers.parameters():
            p.zero_()
        model.users.weight[:, 0] = torch.tensor([1., 2.])
        model.items.weight[:, 0] = torch.tensor([4., 8.])
    u, i = model.propagate()
    torch.testing.assert_close(u, torch.tensor([[1., 4.], [2., 6.]]))
    torch.testing.assert_close(i, torch.tensor([[4., 5.], [8., 10.]]))
    users, positive, negative = (torch.tensor([value]) for value in (0, 0, 1))
    torch.testing.assert_close(model.score(users, positive, (u, i)), torch.tensor([24.]))
    loss = model.bpr(users, positive, negative)
    torch.testing.assert_close(loss, torch.nn.functional.softplus(torch.tensor(24.)))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
