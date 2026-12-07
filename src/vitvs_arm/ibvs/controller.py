import torch

def compute_feature_error(desired_points, current_points):

    error = (current_points - desired_points).reshape(-1, 1)

    return error

def interaction_matrix(current_points, depths):
    """
    Construct the complete IBVS interaction matrix.

    Inputs:
        current_points: (N, 2)
        depths: (N,), depth in meters

    Output:
        L: (2N, 6)

    Camera velocity column order:
        vx, vy, vz, wx, wy, wz

    Feature row order:
        Ax, Ay, Bx, By, ...
    """

    # ------------------------------------------
    # Defensive input validation
    # ------------------------------------------

    if current_points.ndim != 2 or current_points.shape[1] != 2:
        raise ValueError("Current points must have shape (N, 2)")

    if depths.ndim != 1:
        raise ValueError("Depths must have shape (N,)")

    if current_points.shape[0] != depths.shape[0]:
        raise ValueError("Feature and depth counts must match")

    if current_points.shape[0] == 0:
        raise ValueError("No valid feature correspondences")

    if current_points.device != depths.device:
        raise ValueError("Inputs must be on the same device")

    if not (
        current_points.is_floating_point()
        and depths.is_floating_point()
    ):
        raise ValueError("Inputs must be floating-point tensors")

    if current_points.dtype != depths.dtype:
        raise ValueError("Inputs must have the same dtype")

    if not torch.isfinite(current_points).all():
        raise ValueError("Invalid normalized coordinates")

    if not (torch.isfinite(depths) & (depths > 0)).all():
        raise ValueError("Invalid feature depths")

    # ------------------------------------------
    # Extract feature coordinates
    # ------------------------------------------

    x = current_points[:, 0]
    y = current_points[:, 1]
    Z = depths

    zeros = torch.zeros_like(x)

    # ------------------------------------------
    # Horizontal interaction matrix rows
    # ------------------------------------------

    row_x = torch.stack((
        -1 / Z,
        zeros,
        x / Z,
        x * y,
        -(1 + x**2),
        y
    ), dim=1)

    # ------------------------------------------
    # Vertical interaction matrix rows
    # ------------------------------------------

    row_y = torch.stack((
        zeros,
        -1 / Z,
        y / Z,
        1 + y**2,
        -x * y,
        -x
    ), dim=1)

    # ------------------------------------------
    # Interleave horizontal and vertical rows
    # (N, 6) -> (N, 2, 6) -> (2N, 6)
    # ------------------------------------------

    combine = torch.stack((row_x, row_y), dim=1)

    L = combine.reshape(-1, 6)

    # Final numerical validation

    if not torch.isfinite(L).all():
        raise ValueError("Interaction matrix is not finite")

    return L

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