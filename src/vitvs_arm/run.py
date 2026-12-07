"""
Main ViT-VS program: RealSense camera -> DINOv2 + IBVS pipeline -> velocity link.

    .venv\\Scripts\\python.exe -m vitvs_arm.run --dry-run       # no Pi: prints messages
    .venv\\Scripts\\python.exe -m vitvs_arm.run --port COM5     # Pi link (not implemented yet)
    options: --no-rotation  --quiet  --baud 115200  --alpha 0.8  --gain 0.03

Flow:
    1. 'd'  capture the desired image (idle only)
    2. move the camera / arm to the start pose
    3. 's'  start: initial rotation estimate -> rotate request -> wait until
            done (dry run: press 'c') -> IBVS loop
    4. loop sends one velocity message per frame:
         OK         velocity to execute
         STOP       bad frame (no matches/depth, ill-conditioned): zero velocity,
                    loop keeps running and resumes when data is valid again
         CONVERGED  at goal: zero velocity, back to idle
    keys: space = emergency stop (back to idle), q = quit

Every exit path (q, Ctrl+C, error) sends a STOP message first.
"""

import argparse

import cv2
import numpy as np

from vitvs_arm.camera.realsense import RealSenseCamera
from vitvs_arm.comms.serial_link import DryRunLink, SerialLink
from vitvs_arm.pipeline import IBVSPipeline, PipelineConfig
from vitvs_arm.vision.visualization import (
    GREEN, RED, YELLOW,
    JitterMeter, draw_matches, draw_message_panel, draw_panel, side_by_side,
)

WINDOW = "ViT-VS (left: desired, right: current)"
ROTATE_TIMEOUT_S = 30.0

IDLE, WAIT_ROTATE, SERVO = "IDLE", "WAIT_ROTATE", "SERVO"


def parse_args():
    p = argparse.ArgumentParser(description="ViT-VS visual servoing (laptop side)")
    p.add_argument("--dry-run", action="store_true", help="print messages instead of sending to the Pi")
    p.add_argument("--port", help="serial port of the Pi link, e.g. COM5")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--no-rotation", action="store_true", help="skip initial rotation compensation")
    p.add_argument("--quiet", action="store_true", help="dry run: print only STOP/CONVERGED/rotate")
    add_tuning_args(p)
    args = p.parse_args()

    if not args.dry_run and not args.port:
        p.error("give --port for the Pi link, or --dry-run")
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
    if not 0 < args.alpha <= 1:
        p.error("--alpha must be in (0, 1]")
    if not args.gain > 0:
        p.error("--gain must be > 0")


def rotation_instruction(angle_deg):
    if angle_deg == 180:
        return "roll the camera 180 deg"
    direction = "clockwise" if angle_deg > 0 else "counter-clockwise"
    return f"roll the camera {abs(angle_deg)} deg {direction} (seen from behind)"


def main():
    args = parse_args()

    if args.dry_run:
        link = DryRunLink(print_velocity=not args.quiet)
    else:
        try:
            link = SerialLink(args.port, args.baud)
        except NotImplementedError as exc:
            raise SystemExit(str(exc))

    cfg = PipelineConfig(alpha=args.alpha, gain=args.gain)
    jitter = JitterMeter()

    try:
        with RealSenseCamera() as cam:
            pipe = IBVSPipeline(cfg, cam.get_intrinsics())
            print(f"Device: {pipe.device}   alpha {cfg.alpha}   gain {cfg.gain}")

            state = IDLE
            desired_view = None
            lines = ["press 'd' to capture the desired image"]
            lines_color = YELLOW

            while True:
                try:
                    frame = cam.read()
                except RuntimeError as exc:
                    # Camera problem: stop the arm, keep trying to read
                    if state != IDLE:
                        link.send_stop(f"camera: {exc}")
                        state = IDLE
                    lines, lines_color = [f"camera read failed: {exc}", "press 's' to restart"], RED
                    print(f"Camera read failed: {exc}")
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
                    continue

                if state == SERVO:
                    r = pipe.step(frame)
                    link.send_velocity(r)
                    jitter.update(r)

                    canvas = draw_matches(desired_view, frame.color, r)
                    view = np.vstack([canvas, draw_panel(canvas.shape[1], r, cfg, jitter.stats())])

                    if r.converged:
                        state = IDLE
                        lines, lines_color = ["CONVERGED", "press 's' to start again, 'd' for a new desired image"], GREEN
                        print("CONVERGED")
                else:
                    canvas = side_by_side(desired_view, frame.color)
                    view = np.vstack([canvas, draw_message_panel(canvas.shape[1], lines, lines_color)])

                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord(" ") and state != IDLE:
                    link.send_stop("emergency stop (space)")
                    state = IDLE
                    lines, lines_color = ["EMERGENCY STOP", "press 's' to restart"], RED

                elif key == ord("d") and state == IDLE:
                    pipe.set_desired(frame.color)
                    desired_view = frame.color.copy()
                    lines, lines_color = ["desired image captured",
                                          "move to the start pose, then press 's'"], YELLOW
                    print("Desired image captured")

                elif key == ord("s") and state == IDLE:
                    if not pipe.has_desired:
                        lines, lines_color = ["capture a desired image first ('d')"], RED
                        continue

                    pipe.reset()
                    jitter.reset()

                    if args.no_rotation:
                        state = SERVO
                        continue

                    try:
                        rot = pipe.estimate_rotation(frame.color)
                    except RuntimeError as exc:
                        link.send_stop(f"rotation estimate failed: {exc}")
                        lines, lines_color = [f"rotation estimate failed: {exc}"], RED
                        continue

                    scores = ", ".join(
                        f"{a}: {s:.3f} ({n})"
                        for a, s, n in zip((0, 90, 180, -90), rot.mean_scores, rot.valid_counts)
                    )
                    print(f"Rotation estimate {rot.angle_deg} deg  margin {rot.margin:.3f}  "
                          f"[angle: mean sim (matches)] {scores}")

                    if rot.angle_deg == 0:
                        state = SERVO
                        continue

                    seq = link.send_rotate(rot.angle_deg)

                    if link.needs_manual_confirm:
                        state = WAIT_ROTATE
                        lines, lines_color = [
                            f"rotation requested: {rot.angle_deg} deg",
                            rotation_instruction(rot.angle_deg),
                            "then press 'c' to start servoing",
                        ], YELLOW
                    elif link.wait_rotate_done(seq, ROTATE_TIMEOUT_S):
                        state = SERVO
                    else:
                        link.send_stop("rotation not confirmed")
                        lines, lines_color = ["rotation not confirmed by the Pi"], RED

                elif key == ord("c") and state == WAIT_ROTATE:
                    # Next loop iteration reads a fresh frame after the rotation
                    pipe.reset()
                    jitter.reset()
                    state = SERVO

    finally:
        link.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
