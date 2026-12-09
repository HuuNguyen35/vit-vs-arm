"""Coordinate conversions: patch index, resized-image pixel, original pixel, normalized."""


def _check_points(points):
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must be (N, 2), got {tuple(points.shape)}")


def patch2grid(patch_index, grid_width = 22):
    """Convert row-major patch indices to (row, col) grid positions."""
    patch_row = patch_index // grid_width
    patch_col = patch_index % grid_width

    return patch_row, patch_col


def grid2pixel(row, col, patch_size = 14):
    """Convert patch grid positions to patch-center pixels in the resized image.

    Returns:
        (x, y) = (col, row) pixel coordinates in the 308x308 resized image.
        A patch covers pixels [k * patch_size, (k + 1) * patch_size - 1], so
        its center is (patch_size - 1) / 2 = 6.5 px from its first pixel.
    """
    offset = (patch_size - 1)/2

    x_center = (col * patch_size) + offset
    y_center = (row * patch_size ) + offset

    return x_center , y_center


def resized2original(points, original_size = (640, 480), resized_size = (308,308)):
    """Map pixel points from the resized image back to the original image.

    Args:
        points: (N, 2) tensor of (x, y) = (col, row) pixel centers in the resized image.
        original_size: (W, H) of the original image.
        resized_size: (W, H) of the resized image.

    Returns:
        (N, 2) tensor of (x, y) pixel centers in the original image. Uses the
        half-pixel convention, (p + 0.5) * scale - 0.5.

    Raises:
        ValueError: If `points` is not (N, 2).
    """
    _check_points(points)

    scale_y = original_size[1]/resized_size[1]
    scale_x = original_size[0]/resized_size[0]

    original_points = points.clone()

    original_points[:, 0] = (
        (points[:, 0] + 0.5) * scale_x - 0.5
    )

    original_points[:, 1] = (
        (points[:, 1] + 0.5) * scale_y - 0.5
    )

    return original_points

def pixel2normalized(points, fx = 612.3684692382812, fy = 612.6298217773438, cx = 320.696258544921, cy = 248.3040008544922):
    """Convert original-image pixels to normalized camera coordinates.

    Args:
        points: (N, 2) tensor of (x, y) pixel coordinates in the 640x480 image.
        fx, fy, cx, cy: color-camera intrinsics in pixels (D435i defaults).

    Returns:
        (N, 2) tensor of ((x - cx) / fx, (y - cy) / fy), dimensionless.

    Raises:
        ValueError: If `points` is not (N, 2).
    """
    # No undistortion step: the D435i color stream reports zero distortion
    _check_points(points)

    normalized = points.clone()
    normalized[:,0] = (points[:,0] - cx)/fx
    normalized[:,1] = (points[:,1] - cy)/fy

    return normalized
