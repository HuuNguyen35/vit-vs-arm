"""
OpenCV drawing helpers for the live pipeline view (diagnostics only, not
part of the control path).
"""

import time
from collections import deque

import cv2
import numpy as np

GREEN, RED, YELLOW, WHITE, GRAY = (0, 255, 0), (0, 0, 255), (0, 255, 255), (255, 255, 255), (80, 80, 80)

PANEL_HEIGHT = 290


class JitterMeter:
    """
    Frame-to-frame velocity jitter over the last `window` servoing frames
    (valid, not converged). Used to compare EMA alpha / gain settings.

        linear:  mean norm of the change in [vx, vy, vz] between consecutive frames (m/s)
        angular: mean norm of the change in [wx, wy, wz] between consecutive frames (rad/s)
        flips_per_s: sign changes per second, counted per component and summed over all 6
    """

    def __init__(self, window=30):
        self.window = window
        self.reset()

    def reset(self):
        self._samples = deque(maxlen=self.window)   # (time_s, v as numpy (6,))

    def update(self, r):
        """Record the velocity of a StepResult `r`; any other frame clears the history."""
        if r.valid and not r.converged:
            self._samples.append((time.perf_counter(), r.v.flatten().numpy().copy()))
        else:
            self.reset()

    def stats(self):
        """Return dict with keys linear, angular, flips_per_s, frames; None with fewer than 2 samples."""
        if len(self._samples) < 2:
            return None
        t = np.array([s[0] for s in self._samples])
        v = np.stack([s[1] for s in self._samples])
        dv = np.diff(v, axis=0)
        flips = int(np.sum(v[1:] * v[:-1] < 0))
        elapsed = max(t[-1] - t[0], 1e-6)
        return {
            "linear": float(np.linalg.norm(dv[:, :3], axis=1).mean()),
            "angular": float(np.linalg.norm(dv[:, 3:], axis=1).mean()),
            "flips_per_s": float(flips / elapsed),
            "frames": len(self._samples),
        }

# Show an arrow only when |component| > ARROW_FRACTION * its limit
ARROW_FRACTION = 0.10

# (label, unit, instruction if > 0, instruction if < 0), camera optical frame
COMPONENTS = (
    ("vx", "m/s",   "move right",     "move left"),
    ("vy", "m/s",   "move down",      "move up"),
    ("vz", "m/s",   "move forward",   "move back"),
    ("wx", "rad/s", "tilt up",        "tilt down"),
    ("wy", "rad/s", "pan right",      "pan left"),
    ("wz", "rad/s", "roll clockwise", "roll counter-clockwise"),
)


def text(img, s, org, color=WHITE, scale=0.5):
    """Outlined text, readable on any background."""
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)


def side_by_side(desired, current):
    """Desired | current; a black placeholder when there is no desired image yet."""
    left = desired if desired is not None else np.zeros_like(current)
    return np.hstack([left, current])


def shade_background_patches(image, foreground_grid, color=RED, strength=0.45):
    """Tint the patches that are excluded from matching, in place.

    Args:
        image: (H, W, 3) BGR image (e.g. one half of the side-by-side canvas).
        foreground_grid: (grid_w, grid_w) bool array, True = patch may be matched.
            Cells are spread evenly over the image, matching the squashed
            DINOv2 input.
        color: tint color.
        strength: blend weight of the tint, 0-1.
    """
    h, w = image.shape[:2]
    background = (~np.asarray(foreground_grid)).astype(np.uint8)
    shaded = cv2.resize(background, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    tint = np.empty_like(image)
    tint[:] = color
    image[shaded] = cv2.addWeighted(image, 1.0 - strength, tint, strength, 0)[shaded]


def draw_matches(desired, current, r):
    """Desired | current side by side with a line per match.

    Args:
        desired: BGR desired image, or None for a black placeholder.
        current: BGR current image.
        r: StepResult whose desired_px / current_px are (N, 2) (x, y) pixels in
            the native images; None skips the lines.

    Returns:
        Canvas of width 2 * W. Lines are green with valid depth, red without.
    """
    w = current.shape[1]
    canvas = side_by_side(desired, current)

    if r.desired_px is not None:
        mask = r.valid_mask.tolist() if r.valid_mask is not None else [False] * len(r.desired_px)
        for (du, dv), (cu, cv_), ok in zip(r.desired_px.tolist(), r.current_px.tolist(), mask):
            color = GREEN if ok else RED
            p1 = (int(round(du)), int(round(dv)))
            p2 = (int(round(cu)) + w, int(round(cv_)))
            cv2.circle(canvas, p1, 3, color, -1)
            cv2.circle(canvas, p2, 3, color, -1)
            cv2.line(canvas, p1, p2, color, 1)

    return canvas


def draw_panel(width, r, cfg, jitter=None):
    """Status panel: diagnostics plus a value, arrow and instruction row per velocity component.

    Args:
        width: panel width in pixels.
        r: StepResult to display.
        cfg: PipelineConfig, used for the velocity limits that scale the arrows.
        jitter: optional result of JitterMeter.stats().

    Returns:
        BGR image of shape (PANEL_HEIGHT, width, 3).
    """
    panel = np.zeros((PANEL_HEIGHT, width, 3), dtype=np.uint8)

    if r.converged:
        status, color = "CONVERGED", GREEN
    elif r.valid:
        status, color = "VALID", GREEN
    else:
        status, color = f"STOP: {r.reason}", RED
    text(panel, status, (10, 25), color, 0.6)

    if r.converged:
        text(panel, "AT GOAL", (width - 150, 25), GREEN, 0.8)

    object_patches = ""
    if "fg_patches" in r.extra:
        object_patches = "   object patches {}/{}".format(*r.extra["fg_patches"])
    text(panel,
         f"matches {r.n_matches}   depth ok {r.n_valid}   median error {r.patch_error:.2f} patches   "
         f"cond {r.condition:.0f}   latency {r.latency_ms:.0f} ms   seq {r.seq}{object_patches}",
         (10, 50))

    limits = (cfg.max_linear,) * 3 + (cfg.max_angular,) * 3
    center_x = 470
    half_len = 160
    for i, ((name, unit, pos, neg), limit) in enumerate(zip(COMPONENTS, limits)):
        y = 85 + 30 * i
        value = r.v[i, 0].item()
        text(panel, f"{name} {value:+.4f} {unit}", (10, y + 5))

        cv2.line(panel, (center_x - half_len, y), (center_x + half_len, y), GRAY, 1)
        cv2.line(panel, (center_x, y - 8), (center_x, y + 8), GRAY, 1)

        if abs(value) > ARROW_FRACTION * limit:
            length = int(half_len * min(abs(value) / limit, 1.0))
            end = center_x + length if value > 0 else center_x - length
            cv2.arrowedLine(panel, (center_x, y), (end, y), YELLOW, 3, tipLength=0.25)
            text(panel, pos if value > 0 else neg, (center_x + half_len + 20, y + 5), YELLOW)

    settings = f"alpha {cfg.alpha}   gain {cfg.gain}"
    if jitter is None:
        text(panel, f"{settings}   jitter: collecting...", (10, 275))
    else:
        text(panel,
             f"{settings}   jitter (last {jitter['frames']} frames): "
             f"linear {jitter['linear']:.4f} m/s   angular {jitter['angular']:.4f} rad/s   "
             f"sign flips {jitter['flips_per_s']:.1f}/s",
             (10, 275))

    return panel


def draw_message_panel(width, lines, color=YELLOW):
    """Panel with plain text lines (instructions, idle state, rotation requests)."""
    panel = np.zeros((PANEL_HEIGHT, width, 3), dtype=np.uint8)
    for i, line in enumerate(lines):
        text(panel, line, (10, 30 + 28 * i), color, 0.6)
    return panel
