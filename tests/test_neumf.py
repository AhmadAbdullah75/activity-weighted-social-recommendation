import torch

from pddsr_comparisons.neumf import NeuMF


def test_neumf_combines_separate_gmf_and_mlp_signals():
    model = NeuMF(2, 2, 1)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.gmf_user.weight[0, 0] = 2
        model.gmf_item.weight[1, 0] = 3
        model.mlp_user.weight[0, 0] = 4
        model.mlp_item.weight[1, 0] = 5
        model.mlp[0].weight[0, [0, 2]] = 1
        model.mlp[2].weight[0, 0] = 1
        model.mlp[4].weight[0, 0] = 1
        model.output.weight[0] = torch.tensor([.5, 2.])
    logits = model(torch.tensor([0, 1]), torch.tensor([1, 0]))
    torch.testing.assert_close(logits, torch.tensor([21., 0.]))
    logits.sum().backward()
    for table in (model.gmf_user, model.gmf_item, model.mlp_user, model.mlp_item):
        assert table.weight.grad.abs().sum() > 0
