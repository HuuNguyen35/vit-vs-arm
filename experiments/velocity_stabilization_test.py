"""Print the EMA output of the src velocity_stabilization on a short velocity sequence."""

import torch

from vitvs_arm.ibvs.controller import velocity_stabilization

alpha = 0.8

velocity_sequence = torch.tensor([
    [0.05, 0.02, -0.01, 0.10, 0.00, -0.05],
    [0.02, 0.03, -0.02, 0.05, 0.01, -0.03],
    [0.06, 0.01, -0.03, 0.08, 0.02, -0.01]
], dtype=torch.float32).reshape(3, 6, 1)


v_previous = torch.zeros_like(velocity_sequence[0])

for v_new in velocity_sequence:

    v_smoothed = velocity_stabilization(
        v_new, v_previous, alpha
    )

    print("Raw velocity:\n", v_new)
    print("Smoothed velocity:\n", v_smoothed)

    v_previous = v_smoothed
