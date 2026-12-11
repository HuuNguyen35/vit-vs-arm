"""Classical HSV background mask: which DINOv2 patches lie on the object.

Built for a plain, single-color background (black first). Ranges use OpenCV
HSV: H 0-179, S 0-255, V 0-255. Hue wrap-around (red) is not handled.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class HSVRange:
    """Inclusive HSV bounds of the background color (OpenCV scale)."""

    lower: tuple   # (H, S, V)
    upper: tuple   # (H, S, V)

    def __post_init__(self):
        limits = (179, 255, 255)
        if len(self.lower) != 3 or len(self.upper) != 3:
            raise ValueError("HSV bounds need 3 values (H, S, V)")
        for lo, hi, top in zip(self.lower, self.upper, limits):
            if not 0 <= lo <= hi <= top:
                raise ValueError(f"invalid HSV range {self.lower} - {self.upper}")


# Starting points for --bg-color; refine on the real background with click sampling
PRESETS = {
    "black": HSVRange((0, 0, 0), (179, 255, 50)),       # dark regardless of hue/saturation
    "white": HSVRange((0, 0, 180), (179, 40, 255)),     # bright and unsaturated
    "green": HSVRange((35, 60, 40), (85, 255, 255)),
    "blue": HSVRange((90, 60, 40), (130, 255, 255)),
}

# Click sampling: half-size of the square around the click, and margin added to
# the sampled min/max per channel (H, S, V) so lighting changes stay inside
SAMPLE_RADIUS_PX = 5
SAMPLE_MARGIN = (10, 40, 40)


def background_pixel_mask(color_bgr, hsv_range):
    """Pixels whose color falls inside the background range.

    Args:
        color_bgr: (H, W, 3) uint8 BGR image.
        hsv_range: HSVRange of the background.

    Returns:
        (H, W) bool array, True = background.
    """
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_range.lower, dtype=np.uint8)
    upper = np.array(hsv_range.upper, dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper) > 0


def patch_foreground_fraction(color_bgr, hsv_range, input_size=308, patch_size=14):
    """Fraction of non-background pixels in each DINOv2 patch.

    The pixel mask is resized to input_size x input_size like the DINOv2 input
    (640x480 is squashed, not cropped), so grid cells line up with the patches.
    INTER_AREA averages, which gives the pixel coverage of each cell.

    Returns:
        (grid_w, grid_w) float32 array in [0, 1], rows top to bottom.
    """
    if input_size % patch_size:
        raise ValueError(f"input_size {input_size} is not a multiple of patch_size {patch_size}")
    grid_w = input_size // patch_size

    foreground = (~background_pixel_mask(color_bgr, hsv_range)).astype(np.float32)
    resized = cv2.resize(foreground, (input_size, input_size), interpolation=cv2.INTER_AREA)
    return resized.reshape(grid_w, patch_size, grid_w, patch_size).mean(axis=(1, 3))


def patch_foreground_mask(color_bgr, hsv_range, input_size=308, patch_size=14, min_fraction=0.5):
    """Patches that may be matched: more than min_fraction of their pixels are object.

    Returns:
        (grid_w * grid_w,) bool CPU tensor in patch-index order (row-major,
        index = row * grid_w + col, as in `patch2grid`).
    """
    fraction = patch_foreground_fraction(color_bgr, hsv_range, input_size, patch_size)
    return torch.from_numpy(fraction > min_fraction).flatten()


def sample_hsv_range(color_bgr, x, y, radius=SAMPLE_RADIUS_PX, margin=SAMPLE_MARGIN):
    """Background range from a square of pixels around a click on the background.

    Args:
        color_bgr: (H, W, 3) uint8 BGR image that was clicked.
        x, y: click position in that image's pixels.
        radius: half-size of the sampled square (clipped at the borders).
        margin: (H, S, V) amounts added around the sampled min and max.

    Returns:
        HSVRange covering the sample plus the margin, clipped to the HSV limits.

    Raises:
        ValueError: If (x, y) is outside the image.
    """
    h, w = color_bgr.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError(f"click ({x}, {y}) is outside the {w}x{h} image")

    patch = color_bgr[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)

    limits = np.array([179, 255, 255])
    lower = np.clip(hsv.min(axis=0) - np.array(margin), 0, limits)
    upper = np.clip(hsv.max(axis=0) + np.array(margin), 0, limits)
    return HSVRange(tuple(int(v) for v in lower), tuple(int(v) for v in upper))
