"""Initial in-plane rotation estimate: score four 90-degree digital rotations of the current image."""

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
    """Extract descriptors for the four digital rotations in ROTATIONS.

    Uses the same features as the main loop (block-11 tokens + binning).

    Args:
        current_image: preprocessed square image, shape (1, 3, S, S).
        grid_w: patches per side of the square grid.
        beta: feature binning levels.

    Returns:
        Descriptors of shape (4, N, D), in ROTATIONS order, e.g. (4, 484, 3456).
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
    """Mean cosine similarity of the valid matches for each rotation.

    Args:
        best_scores: (R, N) best similarity per desired patch and rotation.
        valid_mask: (R, N) bool, True where the match counts (non-finite scores are dropped too).
        min_matches: minimum valid matches for a rotation to be scored.

    Returns:
        mean_scores: (R,) mean score, -inf for rotations with fewer than `min_matches` valid matches.
        valid_counts: (R,) number of valid matches.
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
    """Pick the rotation with the highest mean similarity.

    Args:
        mean_scores: (R,) scores from `compute_mean_similarity`.

    Returns:
        Camera rotation about +z in degrees, one of ROTATION_ANGLES.

    Raises:
        RuntimeError: If every score is -inf (no rotation had enough matches).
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
    min_matches=24,
    desired_mask=None,
    current_grid_mask=None,
):
    """Estimate the initial in-plane camera rotation (ViT-VS paper, Eq. 4).

    Args:
        model: DINOv2 model from `load_model`.
        current_image: preprocessed square image, shape (1, 3, S, S).
        desired_patches: desired-image descriptors, (N, D) or (1, N, D), same
            features as the main loop.
        grid_w: patches per side of the square grid.
        beta: feature binning levels.
        threshold: optional minimum cosine similarity for a match to count
            (the ViT-VS reference code uses none).
        min_matches: minimum mutual matches for a rotation to be scored.
        desired_mask: optional (N,) bool, True = desired patch may be matched.
        current_grid_mask: optional (grid_w, grid_w) bool for the unrotated
            current image; it is rotated with each candidate.

    Returns:
        best_angle: camera rotation about +z in degrees (see ROTATION_ANGLES).
        mean_scores: (4,) mean similarity per candidate, -inf if too few matches.
        valid_counts: (4,) mutual matches per candidate.

    Raises:
        RuntimeError: If no candidate has at least `min_matches` valid matches.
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

    # Optional background masks: excluded patches get -inf, so they are never
    # the best match and are dropped as non-finite in the mean
    if desired_mask is not None:
        S[:, ~desired_mask, :] = float("-inf")
    if current_grid_mask is not None:
        # Same rot90 on the (rows, cols) grid as on the image's (H, W)
        rotated_masks = torch.stack([
            torch.rot90(current_grid_mask, k=k, dims=(0, 1)).flatten()
            for k in ROTATIONS
        ])                                                          # (R, N)
        S = S.masked_fill(~rotated_masks[:, None, :], float("-inf"))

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
