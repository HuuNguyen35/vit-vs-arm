"""
Main ViT-VS program: RealSense camera -> DINOv2 + IBVS pipeline -> velocity link.

    .venv\\Scripts\\python.exe -m vitvs_arm.run --dry-run       # no Pi: prints messages
    .venv\\Scripts\\python.exe -m vitvs_arm.run --port COM5     # Pi link (not implemented yet)
    options: --no-rotation  --quiet  --baud 115200  --alpha 0.8  --gain 0.03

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
    keys: space = emergency stop (always sends STOP, back to idle),
          q or closing the window = quit

Every exit path (q, window closed, Ctrl+C, error) sends a STOP message first.
"""

import argparse
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from vitvs_arm.camera.realsense import RealSenseCamera
from vitvs_arm.comms.serial_link import DryRunLink, SerialLink
from vitvs_arm.comms.tcp_link import TCPLink
from vitvs_arm.pipeline import IBVSPipeline, PipelineConfig
from vitvs_arm.vision.visualization import (
    GREEN, RED, YELLOW,
    JitterMeter, draw_matches, draw_message_panel, draw_panel, side_by_side,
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
    args = p.parse_args()

    if not args.dry_run and not args.host:
        p.error("give --host for the Pi link, or --dry-run")
    check_tuning_args(p, args)
    return args


def add_tuning_args(p):
    """--alpha / --gain, shared with tests/pipeline_live_test.py."""
    defaults = PipelineConfig()
    p.add_argument("--alpha", type=float, default=defaults.alpha,
                   help=f"EMA weight of the newest velocity, 0 < alpha <= 1 (default {defaults.alpha}, paper value)")
    p.add_argument("--gain", type=float, default=defaults.gain,
                   help=f"IBVS gain lambda > 0 (default {defaults.gain})")


def check_tuning_args(p, args):
    """Reject out-of-range --alpha or --gain via p.error."""
    if not 0 < args.alpha <= 1:
        p.error("--alpha must be in (0, 1]")
    if not args.gain > 0:
        p.error("--gain must be > 0")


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

def render(ui, frame, r, cfg, jitter):
    """Window image: matches + velocity panel while servoing, else both images + messages."""
    if r is not None:
        canvas = draw_matches(ui.desired_view, frame.color, r)
        return np.vstack([canvas, draw_panel(canvas.shape[1], r, cfg, jitter.stats())])
    canvas = side_by_side(ui.desired_view, frame.color)
    return np.vstack([canvas, draw_message_panel(canvas.shape[1], ui.lines, ui.lines_color)])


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
        try:
            #link = SerialLink(args.port, args.baud)
            link = TCPLink(host=args.host,port=args.tcp_port)
        except NotImplementedError as exc:
            raise SystemExit(str(exc))

    cfg = PipelineConfig(alpha=args.alpha, gain=args.gain)
    jitter = JitterMeter()

    try:
        with RealSenseCamera() as cam:
            pipe = IBVSPipeline(cfg, cam.get_intrinsics())
            print(f"Device: {pipe.device}   alpha {cfg.alpha}   gain {cfg.gain}")

            ui = UiState()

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

                cv2.imshow(WINDOW, render(ui, frame, r, cfg, jitter))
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
                    start_servo(ui, pipe, link, jitter, frame, args.no_rotation)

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
