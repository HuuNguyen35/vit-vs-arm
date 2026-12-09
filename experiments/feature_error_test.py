import torch

from vitvs_arm.vision.geometry import (
    resized2original,
    pixel2normalized
)

from vitvs_arm.ibvs.interaction_matrix import compute_feature_error


# Hypothetical camera configuration; sizes are (W, H) as resized2original expects
original_size = (640, 480)
resized_size = (308, 308)

fx = 600.0
fy = 600.0
cx = 320.0
cy = 240.0


# Synthetic matched patch centers
desired_points = torch.tensor([
    [146.5, 146.5],
    [202.5, 104.5]
], dtype=torch.float32)

current_points = torch.tensor([
    [160.5, 174.5],
    [216.5, 90.5]
], dtype=torch.float32)


# Convert resized pixels to original pixels
original_des = resized2original(
    desired_points,
    original_size,
    resized_size
)

original_curr = resized2original(
    current_points,
    original_size,
    resized_size
)


# Convert original pixels to normalized coordinates
normalize_des = pixel2normalized(
    original_des,
    fx, fy, cx, cy
)

normalize_curr = pixel2normalized(
    original_curr,
    fx, fy, cx, cy
)


# Calculate normalized feature error
error = compute_feature_error(
    normalize_des,
    normalize_curr
)


# Inspect results
print("Original desired points:")
print(original_des)

print("Original current points:")
print(original_curr)

print("Normalized desired points:")
print(normalize_des)

print("Normalized current points:")
print(normalize_curr)

print("Feature error:")
print(error)

print("Error shape:")
print(error.shape)