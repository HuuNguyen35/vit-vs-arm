import torch
import sys
from pathlib import Path
from vitvs_arm.ibvs.controller import compute_feature_error

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.feature_validate_test import filter_valid_depths

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

def interaction_matrix_1(
    x: float,
    y: float,
    Z: float,
    device="cpu",
    dtype=torch.float32
):
    """
    Construct an interaction matrix for one valid feature.

    Inputs:
        x, y: Normalized image coordinates
        Z: Depth in meters

    Output:
        L_i: (2, 6)

    Used as a reference implementation for testing.
    """

    L_i = torch.tensor([
        [
            -1 / Z,
            0,
            x / Z,
            x * y,
            -(1 + x**2),
            y
        ],
        [
            0,
            -1 / Z,
            y / Z,
            1 + y**2,
            -x * y,
            -x
        ]
    ], dtype=dtype, device=device)

    return L_i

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

    x = current_points[:, 0]
    y = current_points[:, 1]
    Z = depths

    zeros = torch.zeros_like(x)


    # Horizontal interaction matrix row
    row_x = torch.stack((
        -1 / Z,
        zeros,
        x / Z,
        x * y,
        -(1 + x**2),
        y
    ), dim=1)

    # Vertical interaction matrix rows
    row_y = torch.stack((
        zeros,
        -1 / Z,
        y / Z,
        1 + y**2,
        -x * y,
        -x
    ), dim=1)

    # Interleave horizontal and vertical rows
    # (N, 6) -> (N, 2, 6) -> (2N, 6)

    combine = torch.stack((row_x, row_y), dim=1)

    L = combine.reshape(-1, 6)

    # Final numerical validation

    if not torch.isfinite(L).all():
        raise ValueError("Interaction matrix is not finite")

    return L