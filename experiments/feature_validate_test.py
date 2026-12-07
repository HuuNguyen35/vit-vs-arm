import torch
from vitvs_arm.ibvs.controller import compute_feature_error

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

def filter_valid_depths(
    desired_points,
    current_points,
    depths,
    min_depth=0.3,
    max_depth=1.0
):
    """
    Filter invalid feature correspondences.

    Inputs:
        desired_points: (N, 2), normalized coordinates
        current_points: (N, 2), normalized coordinates
        depths: (N,), current depth in meters

    Returns:
        valid_desired: (M, 2)
        valid_current: (M, 2)
        valid_depths: (M,)
        valid_mask: (N,)
    """

    # ------------------------------------------
    # Input validation
    # ------------------------------------------

    if desired_points.ndim != 2 or desired_points.shape[1] != 2:
        raise ValueError("Desired points must have shape (N, 2)")

    if current_points.shape != desired_points.shape:
        raise ValueError("Desired and current point shapes must match")

    if depths.ndim != 1:
        raise ValueError("Depths must have shape (N,)")

    if depths.shape[0] != current_points.shape[0]:
        raise ValueError("Feature and depth counts must match")

    if not 0 < min_depth <= max_depth < float("inf"):
        raise ValueError("Invalid depth operating range")

    if not (
        desired_points.device
        == current_points.device
        == depths.device
    ):
        raise ValueError("Inputs must be on the same device")

    if not all(
        t.is_floating_point()
        for t in (desired_points, current_points, depths)
    ):
        raise ValueError("Inputs must be floating-point tensors")

    if not (
        desired_points.dtype
        == current_points.dtype
        == depths.dtype
    ):
        raise ValueError("Inputs must have the same dtype")

    # ------------------------------------------
    # Depth validation
    # ------------------------------------------

    finite_mask = torch.isfinite(depths)

    range_mask = (
        (depths >= min_depth)
        & (depths <= max_depth)
    )

    # ------------------------------------------
    # Coordinate validation
    # ------------------------------------------

    desired_mask = torch.isfinite(desired_points).all(dim=1)
    current_mask = torch.isfinite(current_points).all(dim=1)

    # ------------------------------------------
    # Combined correspondence mask
    # ------------------------------------------

    valid_mask = (
        finite_mask
        & range_mask
        & desired_mask
        & current_mask
    )

    # ------------------------------------------
    # Preserve correspondence alignment
    # ------------------------------------------

    valid_desired = desired_points[valid_mask]
    valid_current = current_points[valid_mask]
    valid_depths = depths[valid_mask]

    return (
        valid_desired,
        valid_current,
        valid_depths,
        valid_mask
    )