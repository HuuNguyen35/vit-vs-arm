"""
ViT-VS pipeline orchestration: desired image + current RGB-D frame -> camera velocity.

Connects the existing modules; no robot commands are sent from here.

Output contract (handoff to the robot side):
    v: (6, 1) float64 tensor on CPU, [vx, vy, vz, wx, wy, wz]
       m/s and rad/s, camera optical frame (x right, y down, z forward)
    valid=False always comes with v = 0 and a reason; zero velocity from a
    failure is never convergence.

Deviations from the ViT-VS reference code (AlessandroScherl/ViT-VS @ 9ff58d8):
    - Patch centers mapped with exact half-pixel scaling (ref: idx*14+7, rounded).
    - Normalized coordinates use the camera's calibrated intrinsics (ref: cx=W/2, cy=H/2).
    - Features with missing/out-of-range depth are dropped (ref: depth set to 100 m).
    - Velocity limited by linear/angular norm (ref: per-component clip at 1.0).
    - Rank and condition checks on L; any failure gives zero velocity and resets the EMA.
    - Converged = median matched-feature distance within 1.5 patches for 5 frames
      (ref code judges convergence from ground-truth pose error in simulation).
    - Initial rotation scored on digitally rotated images with all mutual matches
      (ref code moves its simulated camera to each candidate and uses 48 pairs).
"""

import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from vitvs_arm.vision.preprocessing import preprocess_image
from vitvs_arm.vision.dinov2 import load_model, extract_features, apply_feature_binning
from vitvs_arm.vision.matching import match_features
from vitvs_arm.vision.geometry import patch2grid, grid2pixel, resized2original, pixel2normalized
from vitvs_arm.vision.init_rot_compensation import estimate_initial_rotation
from vitvs_arm.camera.depth import get_feature_depths
from vitvs_arm.ibvs.interaction_matrix import (
    compute_feature_error,
    interaction_matrix,
    filter_valid_depths,
)
from vitvs_arm.ibvs.controller import (
    compute_camera_velocity,
    limit_camera_velocity,
    velocity_stabilization,
)


@dataclass
class PipelineConfig:
    # DINOv2 (paper defaults: ViT-S/14, 308 x 308, layer 11, binning beta = 1)
    input_size: int = 308
    patch_size: int = 14
    beta: int = 1

    # IBVS (ref code: lambda = 0.03, EMA alpha = 0.8)
    gain: float = 0.03
    alpha: float = 0.8

    # Safety limits; agree final values with the robot side
    max_linear: float = 0.05      # m/s
    max_angular: float = 0.2      # rad/s
    min_depth: float = 0.3        # m
    max_depth: float = 1.0        # m
    max_condition: float = 1000.0
    min_features: int = 3

    # Converged when the median pixel distance between matched features stays
    # within goal_patches patches for goal_frames consecutive valid frames.
    # Matches move in whole-patch steps (~29 x 22 px at 640 x 480), so the
    # margin is set in patches; 1.5 also accepts a one-patch diagonal offset.
    goal_patches: float = 1.5
    goal_frames: int = 5

    @property
    def grid_w(self):
        return self.input_size // self.patch_size

    def goal_px(self, image_width):
        """Goal margin in native pixels (1.5 * 14 * 640 / 308 = 43.6 px)."""
        return self.goal_patches * self.patch_size * image_width / self.input_size


@dataclass
class StepResult:
    v: torch.Tensor                       # (6, 1) command after EMA; zero if not valid or converged
    valid: bool
    reason: str = ""
    converged: bool = False               # at goal: v = 0, stop servoing
    pixel_error: float = float("nan")     # median px distance of matched features with valid depth
    seq: int = 0
    frame_number: Optional[int] = None
    timestamp_ms: Optional[float] = None
    latency_ms: float = 0.0
    v_raw: Optional[torch.Tensor] = None  # (6, 1) before EMA
    n_matches: int = 0
    n_valid: int = 0
    error_norm: float = float("nan")
    rank: int = 0
    condition: float = float("nan")
    desired_px: Optional[torch.Tensor] = None   # (N, 2) native pixels, desired image
    current_px: Optional[torch.Tensor] = None   # (N, 2) native pixels, current image
    valid_mask: Optional[torch.Tensor] = None   # (N,) features that passed depth checks
    extra: dict = field(default_factory=dict)


@dataclass
class RotationEstimate:
    angle_deg: int            # rotate the camera about +z (optical axis) by this angle
    mean_scores: list         # mean similarity per candidate, order ROTATION_ANGLES
    valid_counts: list        # mutual matches per candidate
    margin: float             # best minus second-best mean similarity


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class IBVSPipeline:
    """
    Usage:
        pipe = IBVSPipeline(PipelineConfig(), cam.get_intrinsics())
        pipe.set_desired(desired_bgr)
        result = pipe.step(cam.read())
    """

    def __init__(self, config, intrinsics, device=None, model=None):
        self.config = config
        self.intrinsics = intrinsics
        self.device = device or select_device()

        # Load DINOv2 once
        self.model = model if model is not None else load_model(self.device)

        self._desired_features = None
        self._desired_wh = None
        self._v_prev = None
        self._goal_count = 0
        self._last_frame_number = None
        self._seq = 0

    # Desired image

    def set_desired(self, color_bgr):
        """Extract and cache desired features. color_bgr: (H, W, 3) uint8 BGR."""
        self._desired_features = self.extract(color_bgr)
        self._desired_wh = (color_bgr.shape[1], color_bgr.shape[0])
        self.reset()

    @property
    def has_desired(self):
        return self._desired_features is not None

    # Stages

    def extract(self, color_bgr):
        """BGR image -> (1, grid_w^2, D) binned DINOv2 descriptors."""
        cfg = self.config
        img = preprocess_image(color_bgr, self.device, size=(cfg.input_size, cfg.input_size))
        patches = extract_features(self.model, img)
        return apply_feature_binning(patches, grid_w=cfg.grid_w, beta=cfg.beta)

    def patches_to_native(self, indices, image_wh):
        """Patch indices (N,) -> (N, 2) [u, v] pixels in an image of size (W, H)."""
        cfg = self.config
        row, col = patch2grid(indices, grid_width=cfg.grid_w)
        x, y = grid2pixel(row, col, patch_size=cfg.patch_size)
        points = torch.stack((x, y), dim=1).float()
        return resized2original(
            points,
            original_size=image_wh,
            resized_size=(cfg.input_size, cfg.input_size),
        )

    def match_dino(self, color_bgr):
        """Current BGR image -> (desired_px, current_px) native pixels, same order."""
        current_features = self.extract(color_bgr)

        desired_idx, current_idx, _ = match_features(
            self._desired_features, current_features, grid_w=self.config.grid_w
        )

        current_wh = (color_bgr.shape[1], color_bgr.shape[0])
        desired_px = self.patches_to_native(desired_idx, self._desired_wh)
        current_px = self.patches_to_native(current_idx, current_wh)
        return desired_px.cpu(), current_px.cpu()

    def compute_velocity(self, desired_px, current_px, depth_frame, result):
        """
        Shared IBVS back end for any matcher (DINOv2 or ORB).
        Fills diagnostics in `result`; returns the limited velocity (6, 1)
        or raises ValueError with the failure reason.
        """
        cfg = self.config
        K = self.intrinsics

        result.desired_px = desired_px
        result.current_px = current_px
        result.n_matches = int(current_px.shape[0])

        if result.n_matches < cfg.min_features:
            raise ValueError(f"too few matches ({result.n_matches})")

        # Current-image depth (meters) at native current pixels
        depths = get_feature_depths(current_px, depth_frame)

        # IBVS math in float64 on CPU (tiny matrices, avoids backend linalg gaps)
        desired_n = pixel2normalized(desired_px.double(), fx=K.fx, fy=K.fy, cx=K.cx, cy=K.cy)
        current_n = pixel2normalized(current_px.double(), fx=K.fx, fy=K.fy, cx=K.cx, cy=K.cy)

        valid_desired, valid_current, valid_depths, valid_mask = filter_valid_depths(
            desired_n, current_n, depths.double(),
            min_depth=cfg.min_depth, max_depth=cfg.max_depth,
        )
        result.valid_mask = valid_mask
        result.n_valid = int(valid_mask.sum().item())

        if result.n_valid < cfg.min_features:
            raise ValueError(f"too few valid depths ({result.n_valid}/{result.n_matches})")

        e = compute_feature_error(valid_desired, valid_current)
        L = interaction_matrix(valid_current, valid_depths)

        result.error_norm = torch.linalg.vector_norm(e).item()

        sv = torch.linalg.svdvals(L)
        result.rank = int((sv > 1e-6 * sv[0]).sum().item())
        result.condition = (sv[0] / sv[-1]).item() if sv[-1] > 0 else float("inf")

        v = compute_camera_velocity(L, e, cfg.gain, max_condition=cfg.max_condition)
        result.v_raw = v
        return limit_camera_velocity(v, cfg.max_linear, cfg.max_angular)

    # Loop

    def step(self, frame):
        """
        One IBVS iteration on a camera Frame (color BGR, aligned depth_frame,
        frame_number, timestamp_ms). Never raises for bad data: returns
        valid=False with zero velocity and a reason.
        """
        if not self.has_desired:
            raise RuntimeError("Call set_desired() before step()")

        t0 = time.perf_counter()
        self._seq += 1

        result = StepResult(
            v=torch.zeros(6, 1, dtype=torch.float64),
            valid=False,
            seq=self._seq,
            frame_number=getattr(frame, "frame_number", None),
            timestamp_ms=getattr(frame, "timestamp_ms", None),
        )

        try:
            # Freshness: never act twice on the same frame
            if (
                result.frame_number is not None
                and self._last_frame_number is not None
                and result.frame_number <= self._last_frame_number
            ):
                raise ValueError(f"stale frame ({result.frame_number})")
            self._last_frame_number = result.frame_number

            desired_px, current_px = self.match_dino(frame.color)
            v = self.compute_velocity(desired_px, current_px, frame.depth_frame, result)
            result.valid = True

            # Goal check: median matched-feature distance within the margin
            result.pixel_error = self.median_pixel_error(result)
            if result.pixel_error <= self.config.goal_px(frame.color.shape[1]):
                self._goal_count += 1
            else:
                self._goal_count = 0

            if self._goal_count >= self.config.goal_frames:
                # Converged: zero velocity; EMA cleared so no motion carries over
                self._v_prev = None
                result.v = torch.zeros(6, 1, dtype=torch.float64)
                result.converged = True
            else:
                # EMA: first valid velocity passes through (as in the ref code)
                if self._v_prev is None:
                    v_smooth = v
                else:
                    v_smooth = velocity_stabilization(v, self._v_prev, self.config.alpha)

                self._v_prev = v_smooth
                result.v = v_smooth

        except (ValueError, RuntimeError) as exc:
            # Stop output bypasses EMA and clears its state
            self.reset()
            result.v = torch.zeros(6, 1, dtype=torch.float64)
            result.valid = False
            result.reason = str(exc)

        result.latency_ms = (time.perf_counter() - t0) * 1000.0
        return result

    def reset(self):
        """Clear EMA and goal state (after a stop, a new desired image, or before a run)."""
        self._v_prev = None
        self._goal_count = 0

    @staticmethod
    def median_pixel_error(result):
        """Median distance (px) between matched desired and current points with valid depth."""
        if result.desired_px is None or result.valid_mask is None or result.n_valid == 0:
            return float("nan")
        d = torch.linalg.vector_norm(result.current_px - result.desired_px, dim=1)
        return d[result.valid_mask].median().item()

    # Initial rotation compensation (run once before the loop)

    def estimate_rotation(self, color_bgr):
        """
        Best digital rotation of the current image against the cached desired
        features. Returns a RotationEstimate; the arm then rotates the camera
        about its optical axis by angle_deg. Raises RuntimeError if no
        candidate has enough matches.
        """
        if not self.has_desired:
            raise RuntimeError("Call set_desired() before estimate_rotation()")

        cfg = self.config
        img = preprocess_image(color_bgr, self.device, size=(cfg.input_size, cfg.input_size))

        angle, mean_scores, valid_counts = estimate_initial_rotation(
            self.model,
            img,
            self._desired_features,
            grid_w=cfg.grid_w,
            beta=cfg.beta,
        )

        scores = mean_scores.tolist()
        finite = sorted((s for s in scores if s != float("-inf")), reverse=True)
        margin = finite[0] - finite[1] if len(finite) > 1 else float("inf")

        return RotationEstimate(
            angle_deg=angle,
            mean_scores=scores,
            valid_counts=valid_counts.tolist(),
            margin=margin,
        )
