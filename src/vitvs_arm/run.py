"""
Main ViT-VS program: RealSense camera -> DINOv2 + IBVS pipeline -> velocity link.

    .venv\\Scripts\\python.exe -m vitvs_arm.run --dry-run       # no Pi: prints messages
    .venv\\Scripts\\python.exe -m vitvs_arm.run --port COM5     # Pi link (not implemented yet)
    options: --no-rotation  --quiet  --baud 115200  --alpha 0.8  --gain 0.03
             --goal-patches 1.5  --goal-frames 5   convergence margin (patches) and
                                                   consecutive measurements needed
    velocity deadband (applied after EMA smoothing):
             --linear-deadband 0    linear speed threshold in m/s
             --angular-deadband 0   angular speed threshold in rad/s
             Both thresholds default to zero, which disables the deadband.
    stop-and-settle mode (--settle; see `--help` for units):
             --move-time 0.5       s each velocity is held before STOP
             --step-fraction 0.3   error fraction removed per cycle; gain = fraction / move-time
             --settle-min 1.0      s to wait after STOP before checking stillness
             --still-thresh 2.0    mean abs grayscale frame difference (0-255) counted as still
             --still-frames 3      consecutive still frames before the next measurement
             --settle-timeout 5.0  s after STOP; not still by then -> STOP, back to idle
    background mask (--bg-color; off by default):
             --bg-color black|white|green|blue   turn on the HSV mask with this preset;
                                   only object patches are matched (main loop and
                                   rotation estimate)
             --fg-fraction 0.5     a patch is object if more than this fraction of its
                                   pixels are not background

Flow:
    1. 'd'  capture the desired image (idle only)
    2. move the camera / arm to the start pose
    3. 's'  start: initial rotation estimate -> rotate request -> wait until
            done (dry run: press 'c'; Pi link: polled each frame, 30 s timeout)
            -> IBVS loop
    4. loop sends one velocity message per frame:
         OK         velocity to execute
         STOP       bad frame (no matches/depth, ill-conditioned): zero velocity,
                    loop keeps running and resumes when data is valid again
         CONVERGED  at goal: zero velocity, back to idle
       with --settle, each cycle instead measures only on a still arm, so the
       camera's jerk and ringing never enter the feature error:
         SERVO   one frame -> velocity (an invalid frame sends STOP and retries)
         MOVE    the same velocity resent every frame for --move-time
                 (keeps the Pi's 0.3 s watchdog fed), then STOP
         SETTLE  wait --settle-min, then --still-frames frames below
                 --still-thresh -> SERVO; not still by --settle-timeout -> idle
       --goal-frames then counts cycles; EMA (--alpha) is kept across cycles.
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
from vitvs_arm.comms.serial_link import DryRunLink, SerialLink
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
# Only reached with --settle: hold the last velocity, then wait for the arm to stop moving
MOVE, SETTLE = "MOVE", "SETTLE"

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
    p.add_argument("--port", help="serial port of the Pi link, e.g. COM5")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--no-rotation", action="store_true", help="skip initial rotation compensation")
    p.add_argument("--quiet", action="store_true", help="dry run: print only STOP/CONVERGED/rotate")
    p.add_argument("--host", default="tinpi.local")
    p.add_argument("--tcp-port", type=int, default=5000)
    p.add_argument(
        "--transport",
        choices=("serial", "tcp"),
        default="serial",
        help="Communication transport"
    )

    add_tuning_args(p)
    add_goal_args(p)
    add_settle_args(p)
    add_background_args(p)
    args = p.parse_args()

    if not args.dry_run and not args.host:
        p.error("give --host for the Pi link, or --dry-run")
    check_tuning_args(p, args)
    check_goal_args(p, args)
    check_settle_args(p, args)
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


def add_goal_args(p):
    """--goal-patches / --goal-frames: convergence margin, used by both modes."""
    defaults = PipelineConfig()
    p.add_argument("--goal-patches", type=float, default=defaults.goal_patches,
                   help="converged when the median matched-feature offset is within this many "
                        f"patches (1 patch ~ 29 x 22 px at 640x480; default {defaults.goal_patches})")
    p.add_argument("--goal-frames", type=int, default=defaults.goal_frames,
                   help="consecutive measurements within --goal-patches needed to converge; "
                        f"with --settle this counts cycles (default {defaults.goal_frames})")


def check_goal_args(p, args):
    """Reject non-positive --goal-patches or --goal-frames via p.error."""
    if not args.goal_patches > 0:
        p.error("--goal-patches must be > 0")
    if args.goal_frames < 1:
        p.error("--goal-frames must be >= 1")


def add_settle_args(p):
    """Stop-and-settle mode: measure on a still arm, hold v for --move-time, STOP, wait until still."""
    g = p.add_argument_group("stop-and-settle mode (--settle)")
    g.add_argument("--settle", action="store_true",
                   help="measure only when the arm is still: one image -> hold its velocity for "
                        "--move-time -> STOP -> wait until the image is still -> next image")
    g.add_argument("--move-time", type=float, default=0.5,
                   help="seconds each velocity is held before STOP (default 0.5)")
    g.add_argument("--step-fraction", type=float, default=0.3,
                   help="fraction of the feature error to remove per cycle, 0-1; replaces --gain "
                        "with step_fraction / move_time (velocity limits still clip; default 0.3)")
    g.add_argument("--settle-min", type=float, default=1.0,
                   help="seconds to wait after STOP before checking stillness (default 1.0)")
    g.add_argument("--still-thresh", type=float, default=2.0,
                   help="still when the mean absolute grayscale difference between consecutive "
                        "frames is below this, 0-255 (default 2.0)")
    g.add_argument("--still-frames", type=int, default=3,
                   help="consecutive still frames needed before the next measurement (default 3)")
    g.add_argument("--settle-timeout", type=float, default=5.0,
                   help="seconds after STOP; if not still by then, STOP and return to idle (default 5.0)")


def check_settle_args(p, args):
    """Reject out-of-range stop-and-settle options via p.error."""
    if not args.move_time > 0:
        p.error("--move-time must be > 0")
    if not 0 < args.step_fraction <= 1:
        p.error("--step-fraction must be in (0, 1]")
    if args.settle_min < 0:
        p.error("--settle-min must be >= 0")
    if not args.still_thresh > 0:
        p.error("--still-thresh must be > 0")
    if args.still_frames < 1:
        p.error("--still-frames must be >= 1")
    if not args.settle_timeout > args.settle_min:
        p.error("--settle-timeout must be greater than --settle-min")


def pipeline_config(args):
    """PipelineConfig from the CLI; with --settle the gain is step_fraction / move_time."""
    gain = args.step_fraction / args.move_time if args.settle else args.gain
    return PipelineConfig(
        alpha=args.alpha,
        gain=gain,
        linear_deadband=args.linear_deadband,
        angular_deadband=args.angular_deadband,
        goal_patches=args.goal_patches,
        goal_frames=args.goal_frames,
        fg_fraction=args.fg_fraction,
    )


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

    # Stop-and-settle mode
    move_result: Optional[object] = None   # StepResult whose velocity is held during MOVE
    move_t0: float = 0.0
    settle_t0: float = 0.0
    prev_gray: Optional[np.ndarray] = None
    still_count: int = 0
    frame_diff: float = float("nan")       # latest mean abs grayscale difference, 0-255
    cycle: int = 0                         # measurements in this run, shown on the panel
    last_patch_error: float = float("nan")

    # Background mask (--bg-color)
    show_mask: bool = False                # 'm': tint the patches excluded from matching
    sampling: bool = False                 # 'b' pressed: the next click samples the background
    click: Optional[tuple] = None          # (x, y) of the last left click in the window

    def show(self, lines, color):
        """Set the message lines and their color for the panel."""
        self.lines, self.lines_color = lines, color

    def start_move(self, r):
        """Hold r's velocity from now on (MOVE state)."""
        self.move_result, self.move_t0 = r, time.monotonic()
        self.cycle += 1
        self.last_patch_error = r.patch_error
        self.state = MOVE

    def start_settle(self):
        """Begin waiting for a still image (SETTLE state)."""
        self.move_result = None
        self.settle_t0 = time.monotonic()
        self.prev_gray, self.still_count, self.frame_diff = None, 0, float("nan")
        self.state = SETTLE

def teleop_lines(ui):
    """Message-panel text for teleop mode."""
    return [
        f"TELEOP  step {ui.teleop_step:.1f} deg   ([ / ] to change)",
        "+: 1 2 3 4 5   -: w e r y u  (base, shoulder, elbow, pitch, roll)",
        "'d' capture desired image   's' start IBVS   't' exit teleop",
    ]

def mean_frame_difference(prev_gray, gray):
    """Mean absolute difference of two grayscale images, 0-255 (NaN without a previous frame)."""
    if prev_gray is None:
        return float("nan")
    return float(cv2.absdiff(prev_gray, gray).mean())


def update_settle(ui, frame, args):
    """One SETTLE iteration: returns "still", "timeout" or "waiting".

    Frames during the first --settle-min seconds never count as still, so the
    check cannot pass before the arm has had time to start ringing.
    """
    gray = cv2.cvtColor(frame.color, cv2.COLOR_BGR2GRAY)
    ui.frame_diff = mean_frame_difference(ui.prev_gray, gray)
    ui.prev_gray = gray

    elapsed = time.monotonic() - ui.settle_t0
    if elapsed >= args.settle_min and ui.frame_diff < args.still_thresh:
        ui.still_count += 1
    else:
        ui.still_count = 0   # NaN (first frame) also lands here

    if ui.still_count >= args.still_frames:
        return "still"
    if elapsed > args.settle_timeout:
        return "timeout"
    return "waiting"


def settle_lines(ui, args, cfg):
    """Live message-panel text for the MOVE and SETTLE states."""
    now = time.monotonic()
    last = (f"cycle {ui.cycle}   last error {ui.last_patch_error:.2f} patches "
            f"(goal <= {cfg.goal_patches})")
    if ui.state == MOVE:
        left = max(0.0, args.move_time - (now - ui.move_t0))
        v = ui.move_result.v.flatten().tolist()
        return [
            f"MOVE  {left:.2f} s left",
            last,
            "v " + " ".join(f"{x:+.4f}" for x in v),
        ]
    elapsed = now - ui.settle_t0
    phase = "min wait" if elapsed < args.settle_min else "checking"
    return [
        f"SETTLE  {elapsed:.1f} / {args.settle_timeout:.1f} s  ({phase})",
        f"frame diff {ui.frame_diff:.2f}  (still < {args.still_thresh})   "
        f"still {ui.still_count}/{args.still_frames}",
        last,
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
    ui.cycle = 0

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
        try:
            #link = SerialLink(args.port, args.baud)
            link = TCPLink(host=args.host,port=args.tcp_port)
        except NotImplementedError as exc:
            raise SystemExit(str(exc))

    cfg = pipeline_config(args)
    jitter = JitterMeter()

    try:
        with RealSenseCamera() as cam:
            pipe = IBVSPipeline(cfg, cam.get_intrinsics())
            mode = "stop-and-settle" if args.settle else "continuous"
            print(f"Device: {pipe.device}   mode {mode}   alpha {cfg.alpha}   gain {cfg.gain:.3g}   "
                  f"goal {cfg.goal_patches} patches x {cfg.goal_frames}")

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
                    elif args.settle and r.valid:
                        # Velocity was just sent; keep resending it during MOVE.
                        # Invalid frames stay in SERVO (STOP sent) and retry, as in continuous mode.
                        ui.start_move(r)

                elif ui.state == MOVE:
                    if time.monotonic() - ui.move_t0 >= args.move_time:
                        link.send_stop("settle")
                        ui.start_settle()
                    else:
                        # Resend every loop so the Pi's 0.3 s velocity watchdog stays fed
                        link.send_velocity(ui.move_result)

                elif ui.state == SETTLE:
                    outcome = update_settle(ui, frame, args)
                    if outcome == "still":
                        # Next loop iteration reads a new frame of the still arm
                        ui.state = SERVO
                    elif outcome == "timeout":
                        link.send_stop("did not settle")
                        ui.state = IDLE
                        ui.show([f"did not settle within {args.settle_timeout:.1f} s "
                                 f"(last diff {ui.frame_diff:.2f}, threshold {args.still_thresh})",
                                 "press 's' to restart"], RED)
                        print("Did not settle")

                if ui.state in (MOVE, SETTLE):
                    ui.show(settle_lines(ui, args, cfg), YELLOW)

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
