import torch
from torchvision.transforms import v2
import cv2
import matplotlib.pyplot as plt
import torch.nn.functional as F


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
print(grid2pixel(x,4,12))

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
    q = 8,
    center = True,
    niter = 3
)

print("U shape:", U.shape)
print("S shape:", S.shape) 
print("V shape:", V.shape)

print("Singular values:", S)

explained_variance = S**2/(num_patches - 1) #amount of variance captured by principal components

total_variance = patches.var(dim=0).sum() #total variance across 384 feature dimension

explained_ratio = explained_variance / total_variance 

cumulative_ratio = explained_ratio[:3].sum()

principal_direction = V[:, :3]

feature_mean = patches.mean(dim=0, keepdim=True)

centered_patch = patches - feature_mean

pca_features = centered_patch @ principal_direction

print(pca_features.shape)
print(pca_features[100])

pca_features_min = pca_features.min(dim = 0).values
pca_features_max = pca_features.max(dim = 0).values

pca_normalized = (pca_features - pca_features_min)/(pca_features_max- pca_features_min).clamp_min(1e-8)

print(pca_normalized.shape)
print(pca_normalized.min(dim=0).values)
print(pca_normalized.max(dim=0).values)

grid_size = x.shape[3]//14

pca_grid = pca_normalized.reshape(22,22,3)

pca_image = pca_grid.cpu().numpy()

normalized_patches = F.normalize(
    patches,
    p=2,
    dim=1
)
# Normalize desired and current patch embeddings separately.
# Each feature matrix has shape (484, 384).

# Compute all pairwise cosine similarities:
# similarity_matrix = desired_normalized @ current_normalized.T
# Shape: (484, 484)

# Find the best current patch for each desired patch:
# best_scores, best_indices = similarity_matrix.max(dim=1)
# Both outputs have shape (484,)
# best_scores will store 484 elements in accordance to 484 patches in the desired image

desired_idx = torch.tensor([100, 150, 200, 300])
current_idx = torch.tensor([256, 172, 223, 345])

# Convert patch indices to grid coordinates
row_patch_desire, col_patch_desire = patch2grid(x, desired_idx)
row_patch_curr, col_patch_curr = patch2grid(x, current_idx)

# Convert grid coordinates to pixel centers
pix_desire_x, pix_desire_y = grid2pixel(
    x, row_patch_desire, col_patch_desire
)

pix_curr_x, pix_curr_y = grid2pixel(
    x, row_patch_curr, col_patch_curr
)

# Combine horizontal and vertical coordinates
stack_desire = torch.stack(
    (pix_desire_x, pix_desire_y), dim=1
)

stack_curr = torch.stack(
    (pix_curr_x, pix_curr_y), dim=1
)

# Calculate spatial feature error
pixel_error = stack_curr - stack_desire

# Construct IBVS error vector
error_vector = pixel_error.reshape(-1, 1)

print(stack_desire)
print(stack_curr)
print(pixel_error)
print(error_vector)
print(error_vector.shape)

best_scores = torch.tensor([0.95, 0.91, 0.32, 0.88, 0.41])
best_indices = torch.tensor([23, 56, 120, 78, 210])

valid_mask = best_scores >= 0.8

desired_idx = torch.arange(5)

valid_desired_idx = desired_idx[valid_mask]
valid_current_idx = best_indices[valid_mask]
valid_scores = best_scores[valid_mask]

# ============================================================
# LAB 5.5: Similarity Thresholding + Mutual Matching
# ============================================================

# Simulated cosine similarity matrix
# Rows: desired patches
# Columns: current patches

similarity_matrix = torch.tensor([
    [0.52, 0.91, 0.31, 0.45],
    [0.41, 0.97, 0.55, 0.32],
    [0.32, 0.89, 0.92, 0.51],
    [0.21, 0.42, 0.35, 0.75]
], device=device)

threshold = 0.8

# Step 1: Find the best matches (desired -> current)
best_scores, best_indices = similarity_matrix.max(dim = 1)

# Step 2: Find the reverse matches (current -> desired)
reverse_scores, reverse_indices = similarity_matrix.max(dim=0)

# Step 3: Generate original desired patch indices
desired_idx = torch.arange(similarity_matrix.shape[0], device=similarity_matrix.device)

# Step 4: Create similarity threshold mask
similarity_mask = best_scores >= threshold

# Step 5: Trace current patches back to desired patches
matched_back = reverse_indices[best_indices]

# Step 6: Create mutual correspondence mask
mutual_mask = desired_idx == matched_back

# Step 7: Combine both masks
valid_mask = similarity_mask & mutual_mask

# Step 8: Extract valid correspondences
valid_desired_idx = desired_idx[valid_mask]
valid_current_idx = best_indices[valid_mask]
valid_scores = best_scores[valid_mask]


# ============================================================
# LAB 5.6: Filtered Correspondences to Spatial Error
# ============================================================

# Step 1: Convert valid desired patch indices into grid coordinates
# Each output tensor has shape (N,)
desired_rows, desired_cols = patch2grid(x, valid_desired_idx)

# Step 2: Convert valid current patch indices into grid coordinates
current_rows, current_cols = patch2grid(x, valid_current_idx)

# Step 3: Convert desired grid coordinates into pixel centers
desired_u, desired_v = grid2pixel(x,desired_rows, desired_cols)

# Step 4: Convert current grid coordinates into pixel centers
current_u, current_v = grid2pixel(x, current_rows, current_cols )

# Step 5: Combine u and v coordinates
# Each output tensor should have shape (N, 2)
desired_points = torch.stack((desired_u,desired_v), dim = 1 )
current_points = torch.stack((current_u,current_v), dim = 1 )

# Step 6: Calculate spatial error (current - desired)
# Shape: (N, 2)
pixel_error = current_points - desired_points

# Step 7: Construct the stacked IBVS error vector
# Shape: (2N, 1)
error_vector = pixel_error.reshape(pixel_error.shape[0] * 2,1)

# Step 8: Inspect results
print("Desired points:", desired_points)
print("Current points:", current_points)
print("Pixel error:", pixel_error)
print("Error vector:", error_vector)
print("Error vector shape:", error_vector.shape)

# We only need to remap the coordinates of the selected feature points.

def resized2original(points, original_size, resized_size):

    scale_y = original_size[0]/resized_size[0]
    scale_x = original_size[1]/resized_size[1]

    original_points = points.clone()

    original_points[:,0] = points[:,0] * scale_x
    original_points[:,1] = points[:,1] * scale_y

    return original_points

def pixel2normalized(points, fx, fy, cx, cy):

    normalized = points.clone()
    normalized[:,0] = (points[:,0] - cx)/fx
    normalized[:,1] = (points[:,1] - cy)/fy

    return normalized

original_size = (480, 640)  # (H, W)
resized_size = (308, 308)

fx = 600.0
fy = 600.0
cx = 320.0
cy = 240.0

desired_normalized = torch.tensor([
    [0.0, 0.0],
    [0.2, 0.1],
    [-0.1, 0.3]
])

current_normalized = torch.tensor([
    [0.1, 0.2],
    [0.3, 0.0],
    [-0.2, 0.4]
])

original_des = resized2original(
    desired_points, original_size, resized_size
)

original_curr = resized2original(
    current_points, original_size, resized_size
)

normalize_des = pixel2normalized(
    original_des, fx, fy, cx, cy
)

normalize_curr = pixel2normalized(
    original_curr, fx, fy, cx, cy
)

error = (normalize_curr - normalize_des).reshape(normalize_des.shape[0] * 2, 1)