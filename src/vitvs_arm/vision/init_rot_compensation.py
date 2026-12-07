import torch
import torch.nn.functional as F


ROTATIONS = (0, 1, 2, -1)


@torch.no_grad()
def extract_rotated_descriptors(model, current_image):
    """
    Extract DINOv2 descriptors for four digital rotations.

    Input:
        current_image: (1, 3, H, W)

    Returns:
        rotation_descriptors: (4, N, D)

    Requires a square preprocessed image.
    """
    rotation_descriptors = []

    model.eval()

    for k in ROTATIONS:
        rotated_image = torch.rot90(
            current_image,
            k=k,
            dims=(2, 3)
        )

        features = model.forward_features(rotated_image)

        patches = features["x_norm_patchtokens"].squeeze(0)

        rotation_descriptors.append(patches)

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
        best_angle: int, in degrees
    """
    if not torch.isfinite(mean_scores).any().item():
        raise RuntimeError("No valid rotation candidate")

    best_idx = torch.argmax(mean_scores).item()

    best_angle = ROTATIONS[best_idx] * 90

    return best_angle


@torch.no_grad()
def estimate_initial_rotation(
    model,
    current_image,
    desired_patches,
    threshold=0.8,
    min_matches=24
):
    """
    Estimate initial in-plane image rotation compensation.

    Input:
        current_image: (1, 3, H, W)
        desired_patches: (N, D)

    Returns:
        best_angle: int, digital rotation in degrees
        mean_scores: (4,)
        valid_counts: (4,)
    """

    # 1. Extract rotated descriptors
    rotation_descriptors = extract_rotated_descriptors(
        model,
        current_image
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

    mutual_mask = desired_idx == matched_back

    similarity_mask = best_scores >= threshold

    valid_mask = mutual_mask & similarity_mask

    # 6. Calculate mean similarity
    mean_scores, valid_counts = compute_mean_similarity(
        best_scores,
        valid_mask,
        min_matches
    )

    # 7. Select optimal rotation
    best_angle = select_best_rotation(mean_scores)

    return best_angle, mean_scores, valid_counts