def patch2grid(patch_index, grid_width = 22, grid_size = 14):
    patch_row = patch_index // grid_width
    patch_col = patch_index % grid_width

    return patch_row, patch_col


def grid2pixel(row, col, patch_size = 14):
    offset = (patch_size - 1)/2
    
    x_center = (col * patch_size) + offset
    y_center = (row * patch_size ) + offset

    return x_center , y_center


def resized2original(points, original_size = (640, 480), resized_size = (308,308)):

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

    normalized = points.clone()
    normalized[:,0] = (points[:,0] - cx)/fx
    normalized[:,1] = (points[:,1] - cy)/fy

    return normalized

def undistort_points():
    pass

