"""
Main ViT-VS program: RealSense camera -> DINOv2 + IBVS pipeline -> velocity link.

    .venv\\Scripts\\python.exe -m vitvs_arm.run --dry-run       # no Pi: prints messages
    Live Pi link: python -m vitvs_arm.run --host tinpi.local --tcp-port 5000
    --forgiving-margin enables automatic stopping at 1.5 patches for 5 valid frames.
    velocity deadband (applied after EMA smoothing):
             --linear-deadband 0    linear speed threshold in m/s
             --angular-deadband 0   angular speed threshold in rad/s
             Both thresholds default to zero, which disables the deadband.
    background mask (--bg-color; off by default):
             --bg-color black|white|green|blue   turn on the HSV mask with this preset;
                                   only object patches are matched (main loop and
                                   rotation estimate)
             --fg-fraction 0.5     a patch is object if more than this fraction of its
                                   pixels are not background

Flow:
    1. 'd'  capture the desired image (idle or teleop)
    2. move the camera / arm to the start pose
    3. 's'  start: initial rotation estimate -> rotate request -> wait until
            done (dry run: press 'c'; Pi link: polled each frame, 30 s timeout)
            -> IBVS loop
    4. loop sends one velocity message per frame:
         OK         velocity to execute
         STOP       bad frame (no matches/depth, ill-conditioned): zero velocity,
                    loop keeps running and resumes when data is valid again
         CONVERGED  with --forgiving-margin: zero velocity, back to idle
    keys: space = emergency stop (always sends STOP, back to idle),
          q or closing the window = quit
    with --bg-color: 'b' then left-click the background in the right image =
          sample its HSV range (idle/teleop only; re-masks the desired image),
          'm' = tint the patches excluded from matching

Every exit path (q, window closed, Ctrl+C, error) sends a STOP message first.
"""

import argparse
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from vitvs_arm.camera.realsense import RealSenseCamera
from vitvs_arm.comms.dry_run_link import DryRunLink
from vitvs_arm.comms.tcp_link import TCPLink
from vitvs_arm.pipeline import IBVSPipeline, PipelineConfig
from vitvs_arm.vision.background_mask import PRESETS, sample_hsv_range
from vitvs_arm.vision.visualization import (
    GREEN, RED, YELLOW,
    JitterMeter, draw_matches, draw_message_panel, draw_panel, shade_background_patches, side_by_side,
)

WINDOW = "ViT-VS (left: desired, right: current)"
ROTATE_TIMEOUT_S = 30.0

# IDLE, WAIT_ROTATE, SERVO = "IDLE", "WAIT_ROTATE", "SERVO"
IDLE, WAIT_ROTATE, SERVO, TELEOP = "IDLE", "WAIT_ROTATE", "SERVO", "TELEOP"
# key -> (joint index, direction)
TELEOP_KEYS = {
    ord("1"): (0, +1), ord("w"): (0, -1),   # base
    ord("2"): (1, +1), ord("e"): (1, -1),   # shoulder
    ord("3"): (2, +1), ord("r"): (2, -1),   # elbow
    ord("4"): (3, +1), ord("y"): (3, -1),   # wrist pitch
    ord("5"): (4, +1), ord("u"): (4, -1),   # wrist roll
}

def parse_args():
    """Parse and validate command-line options (exits on invalid combinations)."""
    p = argparse.ArgumentParser(description="ViT-VS visual servoing (laptop side)")
    p.add_argument("--dry-run", action="store_true", help="print messages instead of sending to the Pi")
    p.add_argument("--no-rotation", action="store_true", help="skip initial rotation compensation")
    p.add_argument("--quiet", action="store_true", help="dry run: print only STOP/CONVERGED/rotate")
    p.add_argument("--host", default="tinpi.local")
    p.add_argument("--tcp-port", type=int, default=5000)

    add_tuning_args(p)
    defaults = PipelineConfig()
    p.add_argument(
        "--forgiving-margin",
        action="store_true",
        help=f"stop after {defaults.goal_frames} valid frames with median feature error "
             f"within {defaults.goal_patches} patches (default off)",
    )
    add_background_args(p)
    args = p.parse_args()

    if not args.dry_run and not args.host:
        p.error("give --host for the Pi link, or --dry-run")
    check_tuning_args(p, args)
    check_background_args(p, args)
    return args


def add_background_args(p):
    """HSV background mask: match only patches on the object, not the plain background."""
    defaults = PipelineConfig()
    g = p.add_argument_group("background mask (--bg-color)")
    g.add_argument("--bg-color", choices=sorted(PRESETS),
                   help="turn on the HSV background mask with this color's starting range; "
                        "refine it live with 'b' + a click on the background (default off)")
    g.add_argument("--fg-fraction", type=float, default=defaults.fg_fraction,
                   help="a patch may be matched if more than this fraction of its pixels are "
                        f"not background, 0-1 (default {defaults.fg_fraction})")


def check_background_args(p, args):
    """Reject an out-of-range --fg-fraction via p.error."""
    if not 0 <= args.fg_fraction < 1:
        p.error("--fg-fraction must be in [0, 1)")


def add_tuning_args(p):
    """Velocity tuning options shared with tests/pipeline_live_test.py."""
    defaults = PipelineConfig()
    p.add_argument("--alpha", type=float, default=defaults.alpha,
                   help=f"EMA weight of the newest velocity, 0 < alpha <= 1 (default {defaults.alpha}, paper value)")
    p.add_argument("--gain", type=float, default=defaults.gain,
                   help=f"IBVS gain lambda > 0 (default {defaults.gain})")
    # The pipeline sends a zero command when both smoothed speeds are at or
    # below their thresholds. Servoing continues and the EMA keeps its history.
    p.add_argument("--linear-deadband", type=float, default=defaults.linear_deadband,
                   help=f"smoothed linear speed threshold in m/s (default {defaults.linear_deadband})")
    p.add_argument("--angular-deadband", type=float, default=defaults.angular_deadband,
                   help=f"smoothed angular speed threshold in rad/s (default {defaults.angular_deadband}); "
                        "zero the command when both speeds are at or below their thresholds")


def check_tuning_args(p, args):
    """Reject invalid velocity tuning values via p.error."""
    if not 0 < args.alpha <= 1:
        p.error("--alpha must be in (0, 1]")
    if not args.gain > 0:
        p.error("--gain must be > 0")
    for flag, value in (
        ("--linear-deadband", args.linear_deadband),
        ("--angular-deadband", args.angular_deadband),
    ):
        if not math.isfinite(value) or value < 0:
            p.error(f"{flag} must be a finite number >= 0")


def rotation_instruction(angle_deg):
    """Human-readable roll instruction for a dry run, e.g. "roll the camera 90 deg clockwise"."""
    if angle_deg == 180:
        return "roll the camera 180 deg"
    direction = "clockwise" if angle_deg > 0 else "counter-clockwise"
    return f"roll the camera {abs(angle_deg)} deg {direction} (seen from behind)"


@dataclass
class UiState:
    """Mutable state of the key-driven UI: mode, status text and rotation request."""

    state: str = IDLE
    lines: list = field(default_factory=lambda: ["press 'd' to capture the desired image, or 't' for teleop"])    
    lines_color: tuple = YELLOW
    desired_view: Optional[np.ndarray] = None
    rotate_seq: Optional[int] = None
    rotate_t0: float = 0.0
    teleop_step: float = 2.0

    # Background mask (--bg-color)
    show_mask: bool = False                # 'm': tint the patches excluded from matching
    sampling: bool = False                 # 'b' pressed: the next click samples the background
    click: Optional[tuple] = None          # (x, y) of the last left click in the window

    def show(self, lines, color):
        """Set the message lines and their color for the panel."""
        self.lines, self.lines_color = lines, color


def teleop_lines(ui):
    """Message-panel text for teleop mode."""
    return [
        f"TELEOP  step {ui.teleop_step:.1f} deg   ([ / ] to change)",
        "+: 1 2 3 4 5   -: w e r y u  (base, shoulder, elbow, pitch, roll)",
        "'d' capture desired image   's' start IBVS   't' exit teleop",
    ]

def render(ui, frame, r, cfg, jitter, pipe):
    """Window image: matches + velocity panel while servoing, else both images + messages."""
    if r is not None:
        canvas = draw_matches(ui.desired_view, frame.color, r)
    else:
        canvas = side_by_side(ui.desired_view, frame.color)

    if ui.show_mask and pipe.background is not None:
        w = frame.color.shape[1]
        if ui.desired_view is not None:
            shade_background_patches(canvas[:, :w], pipe.foreground_grid(ui.desired_view).cpu().numpy())
        shade_background_patches(canvas[:, w:], pipe.foreground_grid(frame.color).cpu().numpy())

    if r is not None:
        return np.vstack([canvas, draw_panel(canvas.shape[1], r, cfg, jitter.stats())])
    return np.vstack([canvas, draw_message_panel(canvas.shape[1], ui.lines, ui.lines_color)])


def describe_range(hsv_range):
    """Short text of an HSVRange, e.g. "H 0-179  S 0-255  V 0-50"."""
    return "  ".join(f"{c} {lo}-{hi}" for c, lo, hi in zip("HSV", hsv_range.lower, hsv_range.upper))


def sample_background(ui, pipe, frame):
    """Handle a click after 'b': sample the background color on the current (right) image."""
    x, y = ui.click
    ui.click = None
    h, w = frame.color.shape[:2]
    if not (w <= x < 2 * w and y < h):
        ui.show(["click on the background in the RIGHT (current) image", "or press 'b' again to cancel"], RED)
        return
    ui.sampling = False
    hsv_range = sample_hsv_range(frame.color, x - w, y)
    pipe.set_background(hsv_range)   # also re-masks the desired image
    ui.show([f"background sampled: {describe_range(hsv_range)}",
             "'m' shows the masked patches"], GREEN)
    print(f"Background range sampled: {describe_range(hsv_range)}")


def start_servo(ui, pipe, link, jitter, frame, no_rotation):
    """Handle 's' in IDLE: estimate the initial rotation, request it, or go straight to SERVO."""
    if not pipe.has_desired:
        ui.show(["capture a desired image first ('d')"], RED)
        return

    pipe.start_run()
    jitter.reset()

    if no_rotation:
        ui.state = SERVO
        return

    try:
        rot = pipe.estimate_rotation(frame.color)
    except RuntimeError as exc:
        link.send_stop(f"rotation estimate failed: {exc}")
        ui.show([f"rotation estimate failed: {exc}"], RED)
        return

    scores = ", ".join(
        f"{a}: {s:.3f} ({n})"
        for a, s, n in zip((0, 90, 180, -90), rot.mean_scores, rot.valid_counts)
    )
    print(f"Rotation estimate {rot.angle_deg} deg  margin {rot.margin:.3f}  "
          f"[angle: mean sim (matches)] {scores}")

    if rot.angle_deg == 0:
        ui.state = SERVO
        return

    ui.rotate_seq = link.send_rotate(rot.angle_deg)
    ui.rotate_t0 = time.monotonic()
    ui.state = WAIT_ROTATE

    if link.needs_manual_confirm:
        next_step = "then press 'c' to start servoing"
    else:
        next_step = "waiting for the Pi to finish the rotation"
    ui.show([
        f"rotation requested: {rot.angle_deg} deg   (margin {rot.margin:.3f})",
        rotation_instruction(rot.angle_deg),
        next_step,
    ], YELLOW)


def main():
    """Run the camera loop: capture, servo, send velocities, handle keys."""
    args = parse_args()

    if args.dry_run:
        link = DryRunLink(print_velocity=not args.quiet)
    else:
        link = TCPLink(host=args.host, port=args.tcp_port)

    cfg = PipelineConfig(
        alpha=args.alpha,
        gain=args.gain,
        linear_deadband=args.linear_deadband,
        angular_deadband=args.angular_deadband,
        fg_fraction=args.fg_fraction,
        goal_patches=PipelineConfig().goal_patches if args.forgiving_margin else None,
    )
    jitter = JitterMeter()

    try:
        with RealSenseCamera() as cam:
            pipe = IBVSPipeline(cfg, cam.get_intrinsics())
            print(f"Device: {pipe.device}   alpha {cfg.alpha}   gain {cfg.gain:.3g}")
            if cfg.goal_patches is not None:
                print(f"Forgiving margin: {cfg.goal_patches} patches for {cfg.goal_frames} frames")

            ui = UiState()

            if args.bg_color:
                pipe.set_background(PRESETS[args.bg_color])
                print(f"Background mask: {args.bg_color} ({describe_range(pipe.background)}), "
                      f"fg fraction > {cfg.fg_fraction}; 'b' + click to sample, 'm' to show")

            def on_mouse(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    ui.click = (x, y)

            cv2.namedWindow(WINDOW)
            cv2.setMouseCallback(WINDOW, on_mouse)

            while True:
                try:
                    frame = cam.read()
                except RuntimeError as exc:
                    # Camera problem: stop the arm, keep trying to read
                    if ui.state != IDLE:
                        link.send_stop(f"camera: {exc}")
                        ui.state = IDLE
                    ui.show([f"camera read failed: {exc}", "retrying..."], RED)
                    print(f"Camera read failed: {exc}")
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
                    continue

                r = None
                if ui.state == SERVO:
                    r = pipe.step(frame)
                    link.send_velocity(r)
                    jitter.update(r)
                    if r.converged:
                        ui.state = IDLE
                        ui.show(["CONVERGED", "press 's' to start again, 'd' for a new desired image"], GREEN)
                        print("CONVERGED")

                if ui.click is not None:
                    if ui.sampling and ui.state in (IDLE, TELEOP):
                        sample_background(ui, pipe, frame)
                    else:
                        ui.click = None   # clicks only matter after 'b'

                cv2.imshow(WINDOW, render(ui, frame, r, cfg, jitter, pipe))
                key = cv2.waitKey(1) & 0xFF

                window_closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                if key == ord("q") or window_closed:
                    break

                # Pi link: check for rotate_done without blocking, so space/q still work
                if ui.state == WAIT_ROTATE and not link.needs_manual_confirm:
                    if link.poll_rotate_done(ui.rotate_seq):
                        pipe.reset()
                        jitter.reset()
                        ui.state = SERVO
                    elif time.monotonic() - ui.rotate_t0 > ROTATE_TIMEOUT_S:
                        link.send_stop("rotation not confirmed")
                        ui.state = IDLE
                        ui.show(["rotation not confirmed by the Pi"], RED)

                if key == ord(" "):
                    # Always STOP, even when idle: the arm may still be moving
                    link.send_stop("emergency stop (space)")
                    if ui.state != IDLE:
                        ui.state = IDLE
                        ui.show(["EMERGENCY STOP", "press 's' to restart"], RED)

                elif key == ord("t") and ui.state == IDLE:
                    link.send_stop("entering teleop")
                    ui.state = TELEOP
                    ui.show(teleop_lines(ui), YELLOW)

                elif key == ord("t") and ui.state == TELEOP:
                    ui.state = IDLE
                    ui.show(["teleop off", "press 'd' to capture, 's' to start"], YELLOW)

                elif ui.state == TELEOP and key in TELEOP_KEYS:
                    joint, sign = TELEOP_KEYS[key]
                    link.send_teleop(joint, sign * ui.teleop_step)

                elif ui.state == TELEOP and key in (ord("["), ord("]")):
                    factor = 2.0 if key == ord("]") else 0.5
                    ui.teleop_step = float(np.clip(ui.teleop_step * factor, 0.5, 10.0))
                    ui.show(teleop_lines(ui), YELLOW)

                elif key == ord("d") and ui.state in (IDLE, TELEOP):
                    pipe.set_desired(frame.color)
                    ui.desired_view = frame.color.copy()
                    if ui.state == TELEOP:
                        ui.show(["desired image captured"] + teleop_lines(ui), YELLOW)
                    else:
                        ui.show(["desired image captured", "move to the start pose, then press 's'"], YELLOW)
                    print("Desired image captured")

                elif key == ord("s") and ui.state in (IDLE, TELEOP):
                    ui.sampling = False
                    start_servo(ui, pipe, link, jitter, frame, args.no_rotation)

                elif key == ord("b") and pipe.background is not None and ui.state in (IDLE, TELEOP):
                    # Sampling only while not servoing, so the mask never changes mid-run
                    ui.sampling = not ui.sampling
                    if ui.sampling:
                        ui.show(["click on the background in the RIGHT (current) image",
                                 f"current range: {describe_range(pipe.background)}   ('b' cancels)"], YELLOW)
                    else:
                        ui.show(["background sampling cancelled"], YELLOW)

                elif key == ord("m") and pipe.background is not None:
                    ui.show_mask = not ui.show_mask

                elif key == ord("c") and ui.state == WAIT_ROTATE and link.needs_manual_confirm:
                    # Next loop iteration reads a fresh frame after the rotation
                    pipe.reset()
                    jitter.reset()
                    ui.state = SERVO

    finally:
        link.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
