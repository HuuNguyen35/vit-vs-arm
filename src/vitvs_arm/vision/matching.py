"""Mutual nearest-neighbour matching of DINOv2 patch descriptors (ViT-VS)."""

import torch
import torch.nn.functional as F


def compute_similarity(desired_features, current_features):
    """Cosine similarity between every desired and current patch descriptor.

    Args:
        desired_features: (1, N_d, D) descriptors, e.g. (1, 484, 3456).
        current_features: (1, N_c, D) descriptors.

    Returns:
        Similarity matrix of shape (N_d, N_c); rows are desired patches.
    """
    # Remove batch dimension
    desired_features = desired_features.squeeze(0)
    current_features = current_features.squeeze(0)

    # L2 normalize each descriptor
    norm_desired_features = F.normalize(desired_features, p=2, dim=1)
    norm_curr_features = F.normalize(current_features, p=2, dim=1)

    # Compute cosine similarity
    similarity_matrix = norm_desired_features @ norm_curr_features.T

    return similarity_matrix


def compute_bidirectional_matches(similarity_matrix):
    """Find each desired patch's best current patch and map it back again.

    Args:
        similarity_matrix: (N_d, N_c) cosine similarities.

    Returns:
        best_indices: (N_d,) best current patch index per desired patch.
        matched_back: (N_d,) desired-side index reached by following the
            forward match and then the reverse (current -> desired) match.
        best_scores: (N_d,) similarity of each forward match.
    """
    # Forward matching: desired -> current
    best_scores, best_indices = similarity_matrix.max(dim = 1)

    # Reverse matching: current -> desired
    reverse_scores, reverse_indices = similarity_matrix.max(dim = 0)

    # Trace forward matches back to the desired image
    matched_back = reverse_indices[best_indices]

    return best_indices, matched_back, best_scores


def compute_cyclical_distance(matched_back, grid_w=22):
    """Round-trip error of each desired patch, as in ViT-VS Eq. 3.

    Args:
        matched_back: (N,) round-trip patch indices from `compute_bidirectional_matches`.
        grid_w: patches per side of the square grid.

    Returns:
        (N,) non-positive values: minus the grid distance, in patches, between
        each patch and its round-trip result. 0 means an exact round trip.
    """
    # Original desired patch indices
    desired_idx = torch.arange(
        matched_back.shape[0],
        device=matched_back.device
    ) 

    # Original patch coordinates
    u = torch.stack([
        desired_idx // grid_w,
        desired_idx % grid_w
    ], dim=1).float()  

    # Round-trip patch coordinates
    u_prime = torch.stack([
        matched_back // grid_w,
        matched_back % grid_w
    ], dim=1).float()

    # Equation 3: negative Euclidean distance
    D = -torch.linalg.vector_norm(
        u - u_prime,
        ord=2,
        dim=1
    )

    return D

def mask_similarity(similarity_matrix, desired_mask=None, current_mask=None):
    """Exclude patches from matching by setting their similarities to -inf.

    Args:
        similarity_matrix: (N_d, N_c) cosine similarities.
        desired_mask: optional (N_d,) bool, True = patch may be matched.
        current_mask: optional (N_c,) bool, True = patch may be matched.

    Returns:
        A masked copy; the input is not modified.
    """
    masked = similarity_matrix.clone()
    if desired_mask is not None:
        masked[~desired_mask, :] = float("-inf")
    if current_mask is not None:
        masked[:, ~current_mask] = float("-inf")
    return masked


def match_features(desired_features, current_features, grid_w=22, generator=None,
                   desired_mask=None, current_mask=None):
    """Select up to 24 random mutual nearest-neighbour patch matches.

    The selection among mutual matches is random; pass a seeded `generator`
    to make it repeatable. Fewer than 24 pairs are returned when there are
    fewer mutual matches (possibly none).

    Args:
        desired_features: (1, 484, D) desired descriptors.
        current_features: (1, 484, D) current descriptors.
        grid_w: patches per side of the square grid.
        generator: optional torch.Generator for the random sampling.
        desired_mask: optional (484,) bool on the features' device; only True
            patches may be matched (e.g. object, not background). None = all.
        current_mask: same for the current image.

    Returns:
        selected_desired_idx: (M,) desired patch indices, M <= 24.
        selected_current_idx: (M,) matching current patch indices.
        selected_scores: (M,) cosine similarity of each pair.
    """
    # Compute pairwise cosine similarity
    similarity_matrix = compute_similarity(desired_features,current_features)
    masked = desired_mask is not None or current_mask is not None
    if masked:
        similarity_matrix = mask_similarity(similarity_matrix, desired_mask, current_mask)

    # Find forward and round-trip correspondences
    best_indices, matched_back, best_scores = compute_bidirectional_matches(similarity_matrix)

    # Compute cyclical distance for every desired patch
    D = compute_cyclical_distance(matched_back, grid_w)

    # Extract desired indices with perfect round-trip consistency
    mutual = torch.nonzero(D == 0).squeeze(1) # 1D tensor that contains the index of where distance is 0

    if masked:
        # An all -inf row and column can still "round-trip" through argmax index 0;
        # keep only pairs whose similarity is real (both patches allowed)
        mutual = mutual[torch.isfinite(best_scores[mutual])]

    # Number of valid mutual correspondences
    num_mutual = mutual.shape[0]

    # Randomly sample up to 24 correspondence positions
    random_corr = torch.randperm(
        num_mutual,
        device=mutual.device,
        generator=generator
    )[:24]

    # Retrieve selected desired patch indices
    selected_desired_idx = mutual[random_corr]  

    # Retrieve corresponding current patch indices
    selected_current_idx = best_indices[selected_desired_idx] 

    # Retrieve cosine similarity scores for selected pairs
    selected_scores = best_scores[selected_desired_idx]

    return selected_desired_idx, selected_current_idx, selected_scores



def match_orb_features():
    """Placeholder for the ORB baseline; not implemented."""
    raise NotImplementedError("ORB baseline not implemented yet")