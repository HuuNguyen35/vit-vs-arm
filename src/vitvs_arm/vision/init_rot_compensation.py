import torch
import torch.nn.functional as F

from vitvs_arm.vision.dinov2 import extract_features, apply_feature_binning


# torch.rot90 k values. k = 1 rotates the image 90 degrees counter-clockwise
# as displayed (rows down, columns right).
ROTATIONS = (0, 1, 2, -1)

# Physical camera rotation that produces the same image change, in degrees
# about the camera +z (optical) axis, right-hand rule: positive = clockwise
# when viewed from behind the camera, which turns the image content
# counter-clockwise. Same order as ROTATIONS: 0, 90, 180, -90.
ROTATION_ANGLES = tuple(k * 90 for k in ROTATIONS)


@torch.no_grad()
def extract_rotated_descriptors(model, current_image, grid_w=22, beta=1):
    """
    Extract DINOv2 descriptors for four digital rotations, using the same
    features as the main loop (layer-11 tokens + hierarchical binning).

    Input:
        current_image: (1, 3, S, S), preprocessed and square

    Returns:
        rotation_descriptors: (4, N, D)
    """
    rotation_descriptors = []

    for k in ROTATIONS:
        rotated_image = torch.rot90(
            current_image,
            k=k,
            dims=(2, 3)
        )

        patches = extract_features(model, rotated_image)            # (1, N, 384)
        binned = apply_feature_binning(patches, grid_w=grid_w, beta=beta)

        rotation_descriptors.append(binned.squeeze(0))              # (N, D)

    return torch.stack(rotation_descriptors, dim=0)


def compute_mean_similarity(
    best_scores,
    valid_mask,
    min_matches=24
):
    """
    Calculate mean cosine similarity for each rotation.

    Input:
        best_scores: (R, N)
        valid_mask: (R, N)

    Returns:
        mean_scores: (R,)
        valid_counts: (R,)
    """
    valid_mask = valid_mask & torch.isfinite(best_scores)

    valid_scores = best_scores.masked_fill(
        ~valid_mask, 0.0
    )

    # Numerator
    score_sums = valid_scores.sum(dim=1)

    # Denominator
    valid_counts = valid_mask.sum(dim=1)

    mean_scores = score_sums / valid_counts.clamp_min(1)

    # Reject insufficient correspondences
    mean_scores = mean_scores.masked_fill(
        (valid_counts < min_matches) | (valid_counts == 0),
        float("-inf")
    )

    return mean_scores, valid_counts


def select_best_rotation(mean_scores):
    """
    Select the best digital image rotation.

    Returns:
        best_angle: int, in degrees (camera rotation about +z, see ROTATION_ANGLES)
    """
    if not torch.isfinite(mean_scores).any().item():
        raise RuntimeError("No valid rotation candidate")

    best_idx = torch.argmax(mean_scores).item()

    best_angle = ROTATION_ANGLES[best_idx]

    return best_angle


@torch.no_grad()
def estimate_initial_rotation(
    model,
    current_image,
    desired_patches,
    grid_w=22,
    beta=1,
    threshold=None,
    min_matches=24
):
    """
    Estimate initial in-plane rotation compensation (ViT-VS paper, Eq. 4).

    Input:
        current_image: (1, 3, S, S), preprocessed
        desired_patches: (N, D) or (1, N, D), same features as the main loop
        threshold: optional minimum cosine similarity (ViT-VS code uses none)

    Returns:
        best_angle: int, camera rotation in degrees about +z
        mean_scores: (4,)
        valid_counts: (4,)
    """

    if desired_patches.ndim == 3:
        desired_patches = desired_patches.squeeze(0)

    # 1. Extract rotated descriptors
    rotation_descriptors = extract_rotated_descriptors(
        model,
        current_image,
        grid_w=grid_w,
        beta=beta
    )

    # 2. Normalize descriptors
    desired_normalized = F.normalize(
        desired_patches,
        p=2,
        dim=1
    )

    rotation_normalized = F.normalize(
        rotation_descriptors,
        p=2,
        dim=2
    )

    # 3. Compute batched cosine similarity
    S = (
        desired_normalized
        @ rotation_normalized.transpose(1, 2)
    )

    # 4. Forward and reverse matching
    best_scores, best_indices = S.max(dim=2)

    _, reverse_indices = S.max(dim=1)

    # 5. Mutual correspondence filtering
    desired_idx = torch.arange(
        S.shape[1],
        device=S.device
    )

    matched_back = torch.gather(
        reverse_indices,
        dim=1,
        index=best_indices
    )

    valid_mask = desired_idx == matched_back

    if threshold is not None:
        valid_mask = valid_mask & (best_scores >= threshold)

    # 6. Calculate mean similarity
    mean_scores, valid_counts = compute_mean_similarity(
        best_scores,
        valid_mask,
        min_matches
    )

    # 7. Select optimal rotation
    best_angle = select_best_rotation(mean_scores)

    return best_angle, mean_scores, valid_counts
