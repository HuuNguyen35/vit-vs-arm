"""Image preprocessing for DINOv2: BGR frame to a normalized square tensor."""

import torch
from torchvision.transforms import v2
import cv2


def preprocess_image(img, device, size = (308,308), mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225] ):
    """Convert a BGR camera frame into a normalized DINOv2 input tensor.

    The resize squashes the image to `size` (e.g. 640x480 to 308x308), so the
    aspect ratio is not kept.

    Args:
        img: uint8 BGR image, shape (H, W, 3).
        device: torch device the output tensor is moved to.
        size: (height, width) after resizing.
        mean: per-channel (RGB) normalization mean; defaults are ImageNet.
        std: per-channel (RGB) normalization standard deviation.

    Returns:
        float32 tensor of shape (1, 3, 308, 308) for the default size.

    Raises:
        ValueError: If `img` is None or not an (H, W, 3) array.
    """
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        shape = None if img is None else img.shape
        raise ValueError(f"expected an (H, W, 3) BGR image, got {shape}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    preprocess = v2.Compose([
        v2.ToImage(),
        v2.Resize(size, interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
        v2.ToDtype(torch.float32, scale = True),
        v2.Normalize(
            mean = mean,
            std = std
        )
    ])
    return preprocess(img).unsqueeze(0).to(device) #shape (1,3,308,308)