import torch
from torchvision.transforms import v2
import cv2
import matplotlib.pyplot as plt
import torch.nn.functional as F

if torch.cuda.is_available():
    device = "cuda"
elif torch.mps.is_available():
    device = "mps"
else:
    device = "cpu"

model = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vits14"
)

model = model.to(device)
model = model.eval()

shape = (308, 308)

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

preproces = v2.Compose([
    v2.ToImage(),
    v2.Resize(shape, antialias=True),
    v2.Normalize(
        mean = mean,
        std = std
    )
])

image = rgb

def patch2grid(x, patch_index, patch_size = 14):

    grid_width = x.shape[3]//patch_size

    patch_row = patch_index//grid_width
    patch_col = patch_index % grid_width

    return patch_row, patch_col

def grid2pixel(x, row, col, patch_size = 14):

    offset = (patch_size - 1)/2

    x_center = (col * patch_size) + offset
    y_center = (row * patch_size ) + offset

    return x_center , y_center


