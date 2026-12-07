import torch
import math

def validate_inputs(L_e, error_vector, gain):
    """Check the controller inputs; returns nothing.

    Args:
        L_e: (2N, 6) interaction matrix, N >= 3, float32 or float64.
        error_vector: (2N, 1) feature error, same dtype and device as L_e.
        gain: Positive finite scalar (int or float).

    Raises:
        ValueError: With the reason if any type, shape, dtype, device, finiteness
            or gain check fails.
    """

    if not isinstance(L_e, torch.Tensor) or not isinstance(error_vector, torch.Tensor):
        raise ValueError("L_e and error_vector must be torch tensors")

    # Verify number of dimensions
    if L_e.ndim != 2 or error_vector.ndim != 2:
        raise ValueError(f"L_e and error_vector must be 2-D, got {L_e.ndim}-D and {error_vector.ndim}-D")

    # Verify number of columns
    if L_e.shape[1] != 6:
        raise ValueError(f"L_e must have 6 columns, got {L_e.shape[1]}")

    if error_vector.shape[1] != 1:
        raise ValueError(f"error_vector must be (2N, 1), got {tuple(error_vector.shape)}")

    # Verify matching number of rows
    if L_e.shape[0] != error_vector.shape[0]:
        raise ValueError(f"L_e has {L_e.shape[0]} rows but error_vector has {error_vector.shape[0]}")

    # At least 6 rows (3 features) for a rank-6 matrix
    if L_e.shape[0] < 6:
        raise ValueError(f"need at least 3 features (6 rows), got {L_e.shape[0]} rows")

    # Each feature must contribute two rows
    if L_e.shape[0] % 2 != 0:
        raise ValueError(f"L_e must have an even number of rows, got {L_e.shape[0]}")

    # Verify supported floating-point data types
    if L_e.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"L_e must be float32 or float64, got {L_e.dtype}")

    if L_e.dtype != error_vector.dtype:
        raise ValueError(f"dtype mismatch: L_e {L_e.dtype}, error_vector {error_vector.dtype}")

    # Verify device consistency
    if L_e.device != error_vector.device:
        raise ValueError(f"device mismatch: L_e {L_e.device}, error_vector {error_vector.device}")

    # Reject NaN and infinity
    if not torch.isfinite(L_e).all():
        raise ValueError("L_e contains NaN or inf")

    if not torch.isfinite(error_vector).all():
        raise ValueError("error_vector contains NaN or inf")

    # Verify scalar control gain
    if isinstance(gain, bool) or not isinstance(gain, (int, float)):
        raise ValueError(f"gain must be a number, got {type(gain).__name__}")

    if not math.isfinite(gain) or gain <= 0:
        raise ValueError(f"gain must be finite and > 0, got {gain}")

def validate_interaction_matrix(
    L_e,
    max_condition=1000.0,
    rtol=1e-6
):
    """Check that L_e has numerical rank 6 and an acceptable condition number; returns nothing.

    Args:
        L_e: (2N, 6) interaction matrix.
        max_condition: Largest allowed sigma_max / sigma_min.
        rtol: Singular values <= rtol * sigma_max count as zero.

    Raises:
        ValueError: With the reason if the singular values are non-finite, the
            rank is below 6, or the condition number exceeds max_condition.
    """

    # Calculate singular values
    singular_values = torch.linalg.svdvals(L_e)

    # Reject invalid singular values
    if not torch.isfinite(singular_values).all():
        raise ValueError("Unreliable interaction matrix: non-finite singular values")

    # Largest and smallest singular values
    sigma_max = singular_values[0].item()
    sigma_min = singular_values[-1].item()

    # Calculate numerical rank
    tolerance = rtol * sigma_max

    rank = (singular_values > tolerance).sum().item()

    if rank < 6:
        raise ValueError(f"Unreliable interaction matrix: rank {rank} < 6")

    # rank == 6 guarantees sigma_min > 0
    condition_number = sigma_max / sigma_min

    if condition_number > max_condition:
        raise ValueError(
            f"Unreliable interaction matrix: condition {condition_number:.0f} > {max_condition:.0f}"
        )

def compute_camera_velocity(
    L_e,
    error_vector,
    gain,
    max_condition=1000.0,
    rtol=1e-6
):
    """Compute the camera velocity v = -gain * pinv(L_e) @ error_vector.

    Args:
        L_e: (2N, 6) interaction matrix.
        error_vector: (2N, 1) feature error (current - desired).
        gain: Positive scalar control gain (lambda).
        max_condition: Largest allowed condition number of L_e.
        rtol: Relative cutoff for rank and pseudoinverse.

    Returns:
        (6, 1) velocity [vx, vy, vz, wx, wy, wz] in m/s and rad/s, camera
        optical frame.

    Raises:
        ValueError: If rtol or max_condition is out of range, the inputs are
            invalid, L_e is rank-deficient or ill-conditioned, or the result is
            non-finite.
    """

    # Validate numerical configuration
    if not math.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError(f"rtol must be in (0, 1), got {rtol}")

    if not math.isfinite(max_condition) or max_condition < 1:
        raise ValueError(f"max_condition must be >= 1, got {max_condition}")

    validate_inputs(L_e, error_vector, gain)
    validate_interaction_matrix(L_e, max_condition=max_condition, rtol=rtol)

    # Calculate pseudoinverse
    p_inv = torch.linalg.pinv(L_e, rtol=rtol)

    # Calculate camera velocity
    v = -gain * (p_inv @ error_vector)

    # Validate computed velocity
    if not torch.isfinite(v).all():
        raise ValueError("Non-finite camera velocity")

    return v

def limit_camera_velocity(
    v,
    max_linear,
    max_angular
):
    """Scale v so its linear and angular norms stay within the limits, keeping its direction.

    Args:
        v: (6, 1) velocity [vx, vy, vz, wx, wy, wz].
        max_linear: Limit on the linear norm, m/s.
        max_angular: Limit on the angular norm, rad/s.

    Returns:
        (6, 1) velocity multiplied by one common scale <= 1.

    Raises:
        ValueError: If a limit is not positive and finite, or v is not a finite
            (6, 1) tensor.
    """

    # Validate velocity limits
    if not math.isfinite(max_linear) or max_linear <= 0:
        raise ValueError("Invalid linear velocity limit")

    if not math.isfinite(max_angular) or max_angular <= 0:
        raise ValueError("Invalid angular velocity limit")

    # Validate camera velocity
    if not isinstance(v, torch.Tensor) or v.shape != (6, 1):
        raise ValueError("Velocity must be a (6, 1) tensor")

    if not torch.isfinite(v).all():
        raise ValueError("Non-finite camera velocity")

    # Separate linear and angular velocity
    linear = v[:3]
    angular = v[3:]

    # Calculate magnitudes
    linear_norm = torch.linalg.vector_norm(linear).item()
    angular_norm = torch.linalg.vector_norm(angular).item()

    # Calculate scaling factors
    linear_scale = 1.0
    angular_scale = 1.0

    if linear_norm > max_linear:
        linear_scale = max_linear / linear_norm

    if angular_norm > max_angular:
        angular_scale = max_angular / angular_norm

    # Preserve the complete camera twist direction
    scale = min(linear_scale, angular_scale)

    return v * scale

def velocity_stabilization(v_new, v_previous, alpha):
    """Smooth the velocity with an EMA: alpha * v_new + (1 - alpha) * v_previous.

    Args:
        v_new: Newest velocity, e.g. (6, 1).
        v_previous: Previous smoothed velocity, same shape as v_new.
        alpha: Weight of the new velocity, in (0, 1].

    Returns:
        Smoothed velocity with the same shape as the inputs.

    Raises:
        ValueError: If the shapes differ or alpha is outside (0, 1].
    """
    if v_new.shape != v_previous.shape:
        raise ValueError(f"shape mismatch: {tuple(v_new.shape)} vs {tuple(v_previous.shape)}")
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")

    v_t = alpha * v_new + (1 - alpha) * v_previous
    return v_t
