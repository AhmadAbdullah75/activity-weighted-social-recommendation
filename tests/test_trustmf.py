import torch

from pddsr_comparisons.trustmf import TrustMF


def test_trustmf_fuses_branch_logits_and_fits_directed_trust():
    model = TrustMF(2, 1, 1)
    with torch.no_grad():
        model.truster[:, :, 0] = torch.tensor([[1., 2.], [3., 4.]])
        model.trustee[:, :, 0] = torch.tensor([[5., 6.], [7., 8.]])
        model.items[:, :, 0] = torch.tensor([[.5], [.25]])
    user, item, peer = (torch.tensor([value]) for value in (0, 0, 1))
    logits = torch.tensor([.5, 1.75])
    torch.testing.assert_close(model(user, item), 5 * logits.mean().sigmoid().reshape(1))
    rating = torch.tensor([4.])
    trust_logits = torch.tensor([6., 24.])
    expected = ((logits.sigmoid() - .8).square().sum()
                + 2 * (trust_logits.sigmoid() - 1).square().sum()
                + .01 * (1 + 49 + .25 + .0625 + 1 + 9 + 36 + 64)) / 2
    loss = model.loss(user, item, rating, user, peer, 2., .01)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.truster.grad[:, 1].count_nonzero() == 0
    assert model.trustee.grad[:, 1].count_nonzero() == 2
    assert model.items.grad.count_nonzero() == 2
