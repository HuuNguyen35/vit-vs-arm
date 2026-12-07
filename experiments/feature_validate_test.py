"""Print which features the src filter_valid_depths keeps (0.3-1.0 m, finite coordinates)."""

import torch

from vitvs_arm.ibvs.interaction_matrix import filter_valid_depths

desired_points = torch.tensor([
    [0.10, 0.05],
    [-0.20, 0.10],
    [0.00, -0.15],
    [0.30, 0.20],
], dtype=torch.float64)

current_points = desired_points + 0.02

# Valid, missing (0 = invalid from get_feature_depths), too far, valid
depths = torch.tensor([0.55, 0.0, 1.4, 0.8], dtype=torch.float64)

valid_desired, valid_current, valid_depths, valid_mask = filter_valid_depths(
    desired_points, current_points, depths
)

print("valid mask:", valid_mask.tolist())        # expected [True, False, False, True]
print("kept depths:", valid_depths.tolist())
