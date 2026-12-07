import torch
import cv2
import torch.nn.functional as F


def compute_similarity(desired_features, current_features):
    # Input: (1, # of patch, # of descriptor)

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
    # Forward matching: desired -> current
    best_scores, best_indices = similarity_matrix.max(dim = 1)

    # Reverse matching: current -> desired
    reverse_scores, reverse_indices = similarity_matrix.max(dim = 0)

    # Trace forward matches back to the desired image
    matched_back = reverse_indices[best_indices]

    return best_indices, matched_back, best_scores


def compute_cyclical_distance(matched_back, grid_w=22):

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

def match_features(desired_features, current_features, grid_w=22):

    # Compute pairwise cosine similarity
    similarity_matrix = compute_similarity(desired_features,current_features)

    # Find forward and round-trip correspondences
    best_indices, matched_back, best_scores = compute_bidirectional_matches(similarity_matrix)

    # Compute cyclical distance for every desired patch
    D = compute_cyclical_distance(matched_back, grid_w) #shape is 484,2 -> 484,

    # Extract desired indices with perfect round-trip consistency
    mutual = torch.nonzero(D == 0).squeeze(1) # 1D tensor that contains the index of where distance is 0

    # Number of valid mutual correspondences
    num_mutual = mutual.shape[0]

    # Randomly sample up to 24 correspondence positions
    random_corr = torch.randperm(
        num_mutual,
        device=mutual.device
    )[:24]

    # Retrieve selected desired patch indices
    selected_desired_idx = mutual[random_corr]  

    # Retrieve corresponding current patch indices
    selected_current_idx = best_indices[selected_desired_idx] 

    # Retrieve cosine similarity scores for selected pairs
    selected_scores = best_scores[selected_desired_idx]

    return selected_desired_idx, selected_current_idx, selected_scores



def estimate_initial_compensation():
    pass

def match_orb_features():
    pass