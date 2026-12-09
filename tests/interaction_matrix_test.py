"""
Numeric check of the IBVS interaction matrix against finite differences.

This is the one test that uses synthetic data instead of camera images: the
interaction matrix is pure geometry, so it can be checked exactly. Points are
placed in front of the camera, the camera is moved a tiny step along each of
the 6 velocity components, and the measured change of the normalized image
points must equal L @ v.

Run from the repo root (no camera needed):
    .venv\\Scripts\\python.exe tests\\interaction_matrix_test.py
"""

import torch

from vitvs_arm.ibvs.interaction_matrix import compute_feature_error, interaction_matrix

DT = 1e-7          # time step for the finite difference (s)
TOLERANCE = 1e-5   # allowed difference between L @ v and the measured change


def project(points_3d):
    """Camera-frame 3D points (N, 3) -> normalized image points (N, 2)."""
    return points_3d[:, :2] / points_3d[:, 2:3]


def move_points(points_3d, v, dt):
    """Points as seen by a camera moving with twist v = [vx vy vz wx wy wz] for dt.

    A static point moves in the camera frame as P_dot = -v_lin - w x P.
    """
    v_lin, w = v[:3], v[3:]
    p_dot = -v_lin - torch.linalg.cross(w.expand_as(points_3d), points_3d)
    return points_3d + dt * p_dot


def check_against_finite_differences():
    torch.manual_seed(0)
    n = 6
    xy = torch.empty(n, 2, dtype=torch.float64).uniform_(-0.3, 0.3)
    z = torch.empty(n, 1, dtype=torch.float64).uniform_(0.4, 0.9)
    points_3d = torch.cat([xy * z, z], dim=1)

    s = project(points_3d)
    L = interaction_matrix(s, points_3d[:, 2])
    assert L.shape == (2 * n, 6), f"L shape {tuple(L.shape)}"

    names = ("vx", "vy", "vz", "wx", "wy", "wz")
    worst = 0.0
    for k, name in enumerate(names):
        v = torch.zeros(6, dtype=torch.float64)
        v[k] = 1.0
        s_moved = project(move_points(points_3d, v, DT))
        measured = ((s_moved - s) / DT).reshape(-1)   # interleaved [x1, y1, x2, y2, ...]
        predicted = L[:, k]
        error = (measured - predicted).abs().max().item()
        worst = max(worst, error)
        print(f"  {name}: max |L v - ds/dt| = {error:.2e}")
        assert error < TOLERANCE, f"column {name} does not match finite differences"

    print(f"PASS finite differences (worst {worst:.2e})")


def check_interleaving():
    desired = torch.tensor([[0.0, 0.0], [0.1, 0.2]], dtype=torch.float64)
    current = torch.tensor([[0.3, 0.4], [0.5, 0.7]], dtype=torch.float64)
    e = compute_feature_error(desired, current)

    expected = torch.tensor([[0.3], [0.4], [0.4], [0.5]], dtype=torch.float64)
    assert e.shape == (4, 1)
    assert torch.allclose(e, expected), f"error vector {e.flatten().tolist()}"

    # Row 2i of L belongs to x_i and row 2i+1 to y_i: the vx column is -1/Z on x rows only
    depths = torch.tensor([0.5, 0.8], dtype=torch.float64)
    L = interaction_matrix(current, depths)
    assert torch.allclose(L[0::2, 0], -1 / depths)
    assert torch.allclose(L[1::2, 0], torch.zeros(2, dtype=torch.float64))
    print("PASS interleaving (error = current - desired, rows x1, y1, x2, y2)")


if __name__ == "__main__":
    check_against_finite_differences()
    check_interleaving()
