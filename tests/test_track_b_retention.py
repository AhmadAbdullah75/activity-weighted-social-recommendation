import numpy as np

from pddsr_track_b.retention import mask_edges, retention_summary
from pddsr_reproduction.models.components import denoise


def test_no_change_and_variants_with_hand_computed_counts():
    # Artificial high H makes every branch visible in this small test.
    edges = np.array([[u, v] for u in (0, 1) for v in range(2, 12)])
    config = dict(epsilon=5, gamma=.5, H=.95, log_operator="identity",
                  pruning_rounding="floor", edge_restoration=True)
    arrays = dict(user_activity=np.array([1, 9] + [0]*10),
                  activity_group=np.array([0, 2] + [-1]*10),
                  original_out_degree=np.array([10, 10] + [0]*10))
    q = np.zeros(len(edges))
    baseline, _ = denoise(edges, q, 12, 5, .5, .95)
    np.testing.assert_array_equal(mask_edges(edges, q, arrays, config, "full", 1., 0)[0], baseline)
    # tau=1; adjusted ratios are .7125 and .9025 => 3 and 1 links.
    activity, _ = mask_edges(edges, q, arrays, config, "activity_only", .5, 4)
    assert edges[activity].tolist() == [[0, 2], [0, 3], [0, 4], [1, 2]]
    full, _ = mask_edges(edges, q, arrays, config, "full", .5, 4)
    floor, _ = mask_edges(edges, q, arrays, config, "floor_only", .5, 4)
    assert edges[full].tolist() == edges[floor].tolist() == [[0, 2], [0, 3], [0, 4], [0, 5], [1, 2]]
    changed, _ = mask_edges(edges, edges[:, 1], arrays, config, "full", .5, 4)
    counts = retention_summary(full, changed, edges, edges[:, 1], arrays)
    assert counts["returned_edges"] == 5
    assert counts["newly_isolated_users"] == 0
