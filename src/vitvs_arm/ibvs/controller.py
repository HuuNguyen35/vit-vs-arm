import torch
import math

def validate_inputs(L_e, error_vector, gain):

    # Verify input types
    if not isinstance(L_e, torch.Tensor):
        return False

    if not isinstance(error_vector, torch.Tensor):
        return False

    # Verify number of dimensions
    if L_e.ndim != 2 or error_vector.ndim != 2:
        return False

    # Verify number of columns
    if L_e.shape[1] != 6:
        return False

    if error_vector.shape[1] != 1:
        return False

    # Verify matching number of rows
    if L_e.shape[0] != error_vector.shape[0]:
        return False

    # Require at least three feature correspondences
    if L_e.shape[0] < 6:
        return False

    # Each feature must contribute two rows
    if L_e.shape[0] % 2 != 0:
        return False

    # Verify supported floating-point data types
    if L_e.dtype not in (torch.float32, torch.float64):
        return False

    if L_e.dtype != error_vector.dtype:
        return False

    # Verify device consistency
    if L_e.device != error_vector.device:
        return False

    # Reject NaN and infinity
    if not torch.isfinite(L_e).all():
        return False

    if not torch.isfinite(error_vector).all():
        return False

    # Verify scalar control gain
    if isinstance(gain, bool):
        return False

    if not isinstance(gain, (int, float)):
        return False

    if not math.isfinite(gain) or gain <= 0:
        return False

    return True

def validate_interaction_matrix(
    L_e,
    max_condition=1000.0,
    rtol=1e-6
):

    # Calculate singular values
    singular_values = torch.linalg.svdvals(L_e)

    # Reject invalid singular values
    if not torch.isfinite(singular_values).all():
        return False

    # Largest and smallest singular values
    sigma_max = singular_values[0].item()
    sigma_min = singular_values[-1].item()

    if sigma_max <= 0:
        return False

    # Calculate numerical rank
    tolerance = rtol * sigma_max

    rank = (singular_values > tolerance).sum().item()

    if rank < 6:
        return False

    # Calculate condition number
    condition_number = sigma_max / sigma_min

    if condition_number > max_condition:
        return False

    return True

def compute_camera_velocity(
    L_e,
    error_vector,
    gain,
    max_condition=1000.0,
    rtol=1e-6
):

    # Validate input data
    if not validate_inputs(L_e, error_vector, gain):
        raise ValueError("Invalid controller inputs")

    # Validate numerical configuration
    if not math.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("Invalid relative tolerance")

    if not math.isfinite(max_condition) or max_condition < 1:
        raise ValueError("Invalid condition threshold")

    # Validate interaction matrix
    if not validate_interaction_matrix(
        L_e,
        max_condition=max_condition,
        rtol=rtol
    ):
        raise ValueError("Unreliable interaction matrix")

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

    # Validate velocity limits
    if not math.isfinite(max_linear) or max_linear <= 0:
        raise ValueError("Invalid linear velocity limit")

    if not math.isfinite(max_angular) or max_angular <= 0:
        raise ValueError("Invalid angular velocity limit")

    # Validate camera velocity
    if v.shape != (6, 1):
        raise ValueError("Invalid velocity shape")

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

def safe_camera_velocity(
    L_e,
    error_vector,
    gain,
    max_linear,
    max_angular,
    max_condition=1000.0,
    rtol=1e-6
):

    # Prepare fallback zero velocity
    if (
        isinstance(L_e, torch.Tensor)
        and L_e.dtype in (torch.float32, torch.float64)
    ):
        stop_velocity = L_e.new_zeros((6, 1))
    else:
        stop_velocity = torch.zeros(6, 1)

    try:

        # Compute validated camera velocity
        v = compute_camera_velocity(
            L_e,
            error_vector,
            gain,
            max_condition=max_condition,
            rtol=rtol
        )

        # Apply velocity limits
        v = limit_camera_velocity(
            v,
            max_linear,
            max_angular
        )

        if not torch.isfinite(v).all():
            raise ValueError("Non-finite limited velocity")

    except (ValueError, RuntimeError, TypeError) as exc:
        return stop_velocity, False

    return v, True

def velocity_stabilization(v_new, v_previous, alpha):
    v_t = alpha * v_new + (1 - alpha) * v_previous
    return v_t