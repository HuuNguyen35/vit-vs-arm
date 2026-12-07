import torch
import math

def get_feature_depths(points, depth_frame):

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