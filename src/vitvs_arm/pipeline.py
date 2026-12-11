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
    - Optional patch-based convergence uses median matched-feature distance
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
from vitvs_arm.vision.background_mask import patch_foreground_mask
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
    """Tunable settings for the DINOv2 front end, IBVS controller and safety limits."""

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

    # Converged when the median distance between matched features stays within
    # goal_patches for goal_frames consecutive valid frames. Distance is
    # measured in patches per axis because a patch is ~29 x 22 px at 640 x 480;
    # 1.5 also accepts a one-patch diagonal offset. None disables the goal check.
    goal_patches: Optional[float] = 1.5
    goal_frames: int = 5

    # Seed for the random choice of matches; None = different every run
    seed: Optional[int] = None

    # Background mask (only when a background range is set): a patch may be
    # matched if more than this fraction of its pixels are not background
    fg_fraction: float = 0.5

    # Zero the outgoing command when both smoothed speeds are within these limits.
    linear_deadband: float = 0.0   # m/s
    angular_deadband: float = 0.0  # rad/s

    @property
    def grid_w(self):
        return self.input_size // self.patch_size

    def patch_size_px(self, image_wh):
        """Size (w, h) of one patch in native pixels, e.g. (29.1, 21.8) at 640 x 480."""
        scale = self.patch_size / self.input_size
        return image_wh[0] * scale, image_wh[1] * scale


@dataclass
class StepResult:
    """Outcome and diagnostics of one pipeline step."""

    v: torch.Tensor                       # (6, 1) command after EMA and deadband
    valid: bool
    reason: str = ""
    converged: bool = False               # at goal: v = 0, stop servoing
    patch_error: float = float("nan")     # median distance (patches) of matched features with valid depth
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
    """Result of the initial rotation search."""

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
    """Turns a desired image and live RGB-D frames into camera velocity commands.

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
        self._desired_bgr = None          # kept to recompute its mask when the background changes
        self._desired_fg = None           # (N,) bool on device, None = no background mask
        self._background = None           # HSVRange, None = mask off
        self.last_fg_counts = None        # (desired, current) matchable patches of the last match
        self._v_prev = None
        self._goal_count = 0
        self._last_frame_number = None
        self._seq = 0

        self._generator = None
        if config.seed is not None:
            self._generator = torch.Generator(device=self.device).manual_seed(config.seed)

    # Desired image

    def set_desired(self, color_bgr):
        """Cache the desired image's features and reset the servo state.

        Args:
            color_bgr: (H, W, 3) uint8 BGR desired image.
        """
        self._desired_features = self.extract(color_bgr)
        self._desired_wh = (color_bgr.shape[1], color_bgr.shape[0])
        self._desired_bgr = color_bgr.copy()
        self._desired_fg = self.foreground_mask(color_bgr)
        self.reset()

    @property
    def has_desired(self):
        return self._desired_features is not None

    # Background mask

    def set_background(self, hsv_range):
        """Set the background color range (None turns the mask off).

        The desired image's mask is recomputed, so a new range can be sampled
        after the desired image was captured.
        """
        self._background = hsv_range
        if self._desired_bgr is not None:
            self._desired_fg = self.foreground_mask(self._desired_bgr)

    @property
    def background(self):
        return self._background

    def foreground_grid(self, color_bgr):
        """(grid_w, grid_w) bool tensor on the device, True = patch may be matched; None if mask off."""
        if self._background is None:
            return None
        cfg = self.config
        mask = patch_foreground_mask(color_bgr, self._background, cfg.input_size,
                                     cfg.patch_size, cfg.fg_fraction)
        return mask.reshape(cfg.grid_w, cfg.grid_w).to(self.device)

    def foreground_mask(self, color_bgr):
        """(N,) bool tensor on the device in patch-index order; None if mask off."""
        grid = self.foreground_grid(color_bgr)
        return None if grid is None else grid.flatten()

    # Stages

    def extract(self, color_bgr):
        """Return binned DINOv2 descriptors, shape (1, grid_w^2, D), for a BGR image."""
        cfg = self.config
        img = preprocess_image(color_bgr, self.device, size=(cfg.input_size, cfg.input_size))
        patches = extract_features(self.model, img)
        return apply_feature_binning(patches, grid_w=cfg.grid_w, beta=cfg.beta)

    def patches_to_native(self, indices, image_wh):
        """Map patch indices (N,) to (N, 2) [u, v] pixel centers in an image of size image_wh = (W, H)."""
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
        """Match the current BGR image to the desired one with DINOv2 features.

        Returns:
            Tuple (desired_px, current_px), each (N, 2) CPU tensors of native
            pixels [u, v], row i of one matching row i of the other.
        """
        current_features = self.extract(color_bgr)
        current_fg = self.foreground_mask(color_bgr)

        if current_fg is None:
            self.last_fg_counts = None
        else:
            self.last_fg_counts = (int(self._desired_fg.sum()), int(current_fg.sum()))

        desired_idx, current_idx, _ = match_features(
            self._desired_features, current_features,
            grid_w=self.config.grid_w, generator=self._generator,
            desired_mask=self._desired_fg, current_mask=current_fg,
        )

        current_wh = (color_bgr.shape[1], color_bgr.shape[0])
        desired_px = self.patches_to_native(desired_idx, self._desired_wh)
        current_px = self.patches_to_native(current_idx, current_wh)
        return desired_px.cpu(), current_px.cpu()

    def compute_velocity(self, desired_px, current_px, depth_frame, result):
        """Shared IBVS back end for any matcher (DINOv2 or ORB): matches to limited velocity.

        Args:
            desired_px: (N, 2) native pixels in the desired image.
            current_px: (N, 2) native pixels in the current image.
            depth_frame: Depth image aligned to the current color image.
            result: StepResult whose diagnostic fields are filled in place.

        Returns:
            (6, 1) float64 velocity after the norm limits, before the EMA.

        Raises:
            ValueError: If there are too few matches or valid depths, or the
                controller rejects the interaction matrix.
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
        """Run one IBVS iteration on a camera Frame (color, depth_frame, frame_number, timestamp_ms).

        Bad data does not raise: the result has valid=False, zero velocity and a reason.

        Returns:
            StepResult with the command after smoothing and deadband in `v`.

        Raises:
            RuntimeError: If set_desired() has not been called.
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

        # Freshness: never act twice on the same frame. A stale frame gives STOP
        # but keeps the EMA and goal count, since nothing new was measured.
        if result.frame_number is not None:
            if self._last_frame_number is not None and result.frame_number <= self._last_frame_number:
                result.reason = f"stale frame ({result.frame_number})"
                result.latency_ms = (time.perf_counter() - t0) * 1000.0
                return result
            self._last_frame_number = result.frame_number

        try:
            desired_px, current_px = self.match_dino(frame.color)
            if self.last_fg_counts is not None:
                result.extra["fg_patches"] = self.last_fg_counts   # (desired, current)
            v = self.compute_velocity(desired_px, current_px, frame.depth_frame, result)
            result.valid = True
            self._apply_goal_and_ema(v, result, (frame.color.shape[1], frame.color.shape[0]))

        except (ValueError, RuntimeError) as exc:
            # Stop output bypasses EMA and clears its state
            self.reset()
            result.v = torch.zeros(6, 1, dtype=torch.float64)
            result.valid = False
            result.reason = str(exc)

        result.latency_ms = (time.perf_counter() - t0) * 1000.0
        return result

    def _apply_goal_and_ema(self, v, result, image_wh):
        """Check convergence, then smooth and apply the deadband to the outgoing velocity."""
        cfg = self.config

        # Always measure patch error for the live diagnostics.
        result.patch_error = self.median_patch_error(result, cfg.patch_size_px(image_wh))
        if cfg.goal_patches is not None:
            if result.patch_error <= cfg.goal_patches:
                self._goal_count += 1
            else:
                self._goal_count = 0

            if self._goal_count >= cfg.goal_frames:
                # Converged: zero velocity; EMA cleared so no motion carries over
                self._v_prev = None
                result.v = torch.zeros(6, 1, dtype=torch.float64)
                result.converged = True
                return

        # EMA: first valid velocity passes through (as in the ref code)
        if self._v_prev is None:
            v_smooth = v
        else:
            v_smooth = velocity_stabilization(v, self._v_prev, cfg.alpha)

        # Keep the smoothed value as EMA history even when the outgoing command is zero.
        self._v_prev = v_smooth
        result.v = v_smooth
        if (
            (cfg.linear_deadband > 0 or cfg.angular_deadband > 0)
            and torch.linalg.vector_norm(v_smooth[:3]).item() <= cfg.linear_deadband
            and torch.linalg.vector_norm(v_smooth[3:]).item() <= cfg.angular_deadband
        ):
            result.v = torch.zeros_like(v_smooth)

    def reset(self):
        """Clear EMA and goal state (after a stop, a new desired image, or before a run)."""
        self._v_prev = None
        self._goal_count = 0

    def start_run(self):
        """Reset before a new servo run, including the frame-number check
        (the camera's frame counter can restart between runs)."""
        self.reset()
        self._last_frame_number = None

    @staticmethod
    def median_patch_error(result, patch_wh):
        """Median distance between matched points with valid depth, in patches (NaN if none).

        Offsets are divided per axis by patch_wh = (w, h) in pixels before taking the norm.
        """
        if result.desired_px is None or result.valid_mask is None or result.n_valid == 0:
            return float("nan")
        offset = (result.current_px - result.desired_px) / torch.tensor(patch_wh)
        d = torch.linalg.vector_norm(offset, dim=1)
        return d[result.valid_mask].median().item()

    # Initial rotation compensation (run once before the loop)

    def estimate_rotation(self, color_bgr):
        """Find the digital rotation of the current image that best matches the desired features.

        The arm should then rotate the camera about its optical axis by angle_deg.

        Args:
            color_bgr: (H, W, 3) uint8 BGR current image.

        Returns:
            RotationEstimate for the best candidate angle.

        Raises:
            RuntimeError: If set_desired() has not been called, or (from the
                rotation search) no candidate has enough matches.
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
            desired_mask=self._desired_fg,
            current_grid_mask=self.foreground_grid(color_bgr),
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
