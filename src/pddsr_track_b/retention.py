"""Phase 1 activity-aware retention, with matched base and component variants."""
import numpy as np

from pddsr_reproduction.models.components import denoise

VARIANTS = ("base", "full", "activity_only", "floor_only")


def mask_edges(edges, confidence, arrays, config, variant, strength=0.5, floor=2):
    """Apply the declared rule to original candidates, with stable confidence ties."""
    if variant not in VARIANTS or not 0 <= strength <= 1 or not isinstance(floor, int) or floor < 0:
        raise ValueError("Invalid retention variant or parameters")
    activity = arrays["user_activity"]
    degree = np.bincount(edges[:, 0], minlength=len(activity))
    base, ratio = denoise(edges, confidence, len(activity), config["epsilon"], config["gamma"],
                          config["H"], config["pruning_rounding"], config["log_operator"])
    if variant == "base" or (strength == 1 and floor == 0):
        return base, ratio
    if variant == "activity_only":
        floor = 0
    if variant == "floor_only":
        strength = 1
        # A floor of zero is the unchanged base, including its rounding.
        if floor == 0:
            return base, ratio
    if strength == 1 and floor == 0:
        return base, ratio
    if config["pruning_rounding"] != "floor" or not config["edge_restoration"]:
        raise ValueError("Track B requires floor rounding and original-edge restoration")
    tau = max(1, int(np.sort(activity[activity > 0])[(int((activity > 0).sum()) + 2) // 3 - 1]))
    ratio = np.clip(ratio * (strength + (1 - strength) * activity / (activity + tau)), 0, 1)
    minimum = np.where(arrays["activity_group"] == 0, np.minimum(floor, degree), 0)
    # ceil((1-ratio)*d) equals d-floor(ratio*d); use the latter to match base rounding.
    count = np.minimum(degree, np.maximum(minimum, degree - np.floor(ratio * degree).astype(int)))
    order = np.lexsort((edges[:, 1], -np.asarray(confidence), edges[:, 0]))
    starts = np.cumsum(degree) - degree
    rank = np.arange(len(order)) - starts[edges[order, 0]]
    keep = np.zeros(len(edges), dtype=bool)
    keep[order] = rank < count[edges[order, 0]]
    return keep, ratio


def retention_summary(before, keep, edges, confidence, arrays):
    users = edges[:, 0]
    original = arrays["original_out_degree"]
    retained = np.bincount(users[keep], minlength=len(original))
    return dict(original_edges=len(edges), retained_edges=int(keep.sum()),
                returned_edges=int((~before & keep).sum()),
                newly_isolated_users=int(((original > 0) & (retained == 0)).sum()),
                retained_mean_confidence=float(confidence[keep].mean()) if keep.any() else None,
                kept_by_activity={str(g): int(retained[arrays["activity_group"] == g].sum())
                                  for g in np.unique(arrays["activity_group"])})
