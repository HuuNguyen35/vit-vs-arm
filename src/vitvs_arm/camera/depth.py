"""Depth lookup at feature pixel locations."""

import torch
import math

def get_feature_depths(points, depth_frame):
    """Look up the metric depth at each feature pixel.

    Args:
        points: (N, 2) float tensor of (u, v) pixel coordinates in the
            original image; rounded to the nearest pixel.
        depth_frame: RealSense depth frame aligned to the color image.

    Returns:
        (N,) float32 tensor on the same device as points, depth in meters.
        0.0 marks an invalid reading or a point outside the image.

    Raises:
        ValueError: If points is not (N, 2) or contains NaN or inf.
    """
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must be (N, 2), got {tuple(points.shape)}")
    if not torch.isfinite(points).all():
        raise ValueError("points contain NaN or inf")

    # Get depth image dimensions
    width = depth_frame.get_width()
    height = depth_frame.get_height()

    # Convert native coordinates to integer pixel coordinates
    depth_pixels = points.round().long()

    # Transfer coordinates to CPU and convert to Python list
    pixels = depth_pixels.cpu().tolist()

    depth_values = []

    for u, v in pixels:

        # Check image boundaries
        if 0 <= u < width and 0 <= v < height:

            # Retrieve metric depth
            Z = depth_frame.get_distance(u, v)

            # Validate depth measurement
            if math.isfinite(Z) and Z > 0:
                depth_values.append(Z)
            else:
                depth_values.append(0.0)

        else:
            depth_values.append(0.0)

    # Convert depth measurements back to a tensor
    depths = torch.tensor(
        depth_values,
        dtype=torch.float32,
        device=points.device
    )

    return depths