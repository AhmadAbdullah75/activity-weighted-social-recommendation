"""Social aggregation and edge-selection ablations for retrained validation controls."""
import numpy as np

CONTROL_NAMES = ("strict_base", "strict_full", "no_social_aggregation", "random_full_budget")
GRAPH_CONTROLS = ("no_social_aggregation", "random_full_budget")


def controlled_mask(edges, confidence_mask, users, control, seed, epoch):
    edges = np.asarray(edges)
    selected = np.asarray(confidence_mask)
    if (control not in GRAPH_CONTROLS or selected.dtype != np.bool_ or
            selected.shape != (len(edges),) or edges.ndim != 2 or edges.shape[1] != 2 or
            users < 1 or epoch < 0):
        raise ValueError("Invalid retrained graph control")
    if control == "no_social_aggregation":
        return np.zeros(len(edges), dtype=bool)
    # Reconstructed from original candidates at every refresh. This stream is
    # independent of training-example/negative sampling and requires no RNG state.
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 90210]))
    priority = rng.random(len(edges))
    retained = np.bincount(edges[selected, 0], minlength=users)
    degree = np.bincount(edges[:, 0], minlength=users)
    order = np.lexsort((edges[:, 1], priority, edges[:, 0]))
    starts = np.cumsum(degree) - degree
    rank = np.arange(len(order)) - starts[edges[order, 0]]
    mask = np.zeros(len(edges), dtype=bool)
    mask[order] = rank < retained[edges[order, 0]]
    return mask
