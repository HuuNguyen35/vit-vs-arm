import torch

from vitvs_arm.vision.geometry import (
    patch2grid,
    grid2pixel,
    resized2original,
    pixel2normalized
)

from vitvs_arm.vision.matching import match_features
from vitvs_arm.camera.depth import get_feature_depths
import numpy as np

torch.manual_seed(42)

# Mock native camera resolution
H, W = 480, 640

# Mock images (H, W, C)
desired_image = np.zeros((H, W, 3), dtype=np.uint8)
color_image = np.zeros((H, W, 3), dtype=np.uint8)

# Mock DINOv2 feature embeddings
desired_features = torch.randn(484, 384)

# Simulate features shifting one patch to the right
current_features = torch.roll(
    desired_features.reshape(22, 22, 384),
    shifts=1,
    dims=1
).reshape(484, 384)


# Mock RealSense depth frame
class MockDepthFrame:
    def get_distance(self, u, v):
        return 0.5  # meters

    def get_width(self):
        return W

    def get_height(self):
        return H


depth_frame = MockDepthFrame()

model_size = (308, 308)
grid_width = model_size[1] // 14

# Native image sizes as (W, H), the order resized2original expects
desired_size = (desired_image.shape[1], desired_image.shape[0])
current_size = (color_image.shape[1], color_image.shape[0])



# Step 1: Match DINOv2 features

selected_desired_idx, selected_current_idx, selected_scores = (
    match_features(
        desired_features,
        current_features,
        grid_w=grid_width
    )
)


# Step 2: Convert patch indices to grid
desired_row, desired_col = patch2grid(selected_desired_idx)

current_row, current_col = patch2grid(selected_current_idx)

# Step 3: Convert grid to model pixel centers

desired_u, desired_v = grid2pixel(desired_row,desired_col)

current_u, current_v = grid2pixel(current_row,current_col)

desired_points = torch.stack((desired_u, desired_v),dim=1) # 24, 2

current_points = torch.stack((current_u, current_v),dim=1)


# Step 4: Convert to native pixel coordinates

desired_native = resized2original(
    desired_points,
    desired_size,
    model_size
)

current_native = resized2original(
    current_points,
    current_size,
    model_size
)


# Step 5: Retrieve current feature depths

depths = get_feature_depths(
    current_native,
    depth_frame
)


# Step 6: Convert to normalized coordinates


desired_normalized = pixel2normalized(
    desired_native
)

current_normalized = pixel2normalized(
    current_native
)


# Step 7: Inspect results

print("Desired native points:\n", desired_native)
print("Current native points:\n", current_native)

print("Desired normalized:\n", desired_normalized)
print("Current normalized:\n", current_normalized)

print("Feature depths:\n", depths)

print("Desired shape:", desired_normalized.shape)
print("Current shape:", current_normalized.shape)
print("Depth shape:", depths.shape)