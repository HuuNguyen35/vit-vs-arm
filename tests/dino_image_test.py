import torch
from torchvision.transforms import v2
import cv2
import matplotlib.pyplot as plt


if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

model = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vits14"
)

model = model.to(device)
model.eval()

image = cv2.imread("data/desired.png")

if image is None:
    raise FileNotFoundError("Could not load image")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

preprocess = v2.Compose([
    v2.ToImage(),
    v2.Resize((308,308), antialias=True),
    v2.ToDtype(torch.float32, scale = True),
    v2.Normalize(
        mean = mean,
        std = std
    )
])

x = preprocess(rgb)

x = x.unsqueeze(0).to(device)

with torch.no_grad():
    features = model.forward_features(x)

cls = features["x_norm_clstoken"]
patches = features["x_norm_patchtokens"]

# patch index 
# row = patch col + patch row * size of row 

# patches[batch_index, patch_index, feature_index]

patches = patches.squeeze(0)

num_patches, embedding_dim = patches.shape

print("total num of patches", num_patches)
print("embedding dimension", embedding_dim)
print("total numbers of feature elements", patches.numel())

print("first 10 component of patch 100:", patches[100, 0:10])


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

patch_row, patch_col = patch2grid(x,100)

print(patch_row, patch_col)
print(grid2pixel(x,21,21))

feature_grid = patches.reshape(22, 22, 384)
print("number of element", feature_grid.numel())

# feature [row index ,col index, feature index]
feature_100_grid = feature_grid[patch_row, patch_col]

feature_100_flat = patches[100]

assert feature_grid.numel() == patches.numel(), (
    f"Element count mismatch: feature_grid has {feature_grid.numel()} "
    f"({tuple(feature_grid.shape)}) vs patches has {patches.numel()} "
    f"({tuple(patches.shape)})"
)

channel_idx = 100

feature_channel = feature_grid[:,:,channel_idx]
print(feature_channel.shape)

feature_channel = feature_channel.to("cpu")
np_arr = feature_channel.numpy()

U,S,V = torch.pca_lowrank(
    patches,
    q = 3,
    center = True
)

print(U.device)
print(S.device)
print(V.device)













