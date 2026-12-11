"""
Live hand-held test of the ViT-VS pipeline with the D435i.
Computes and displays the camera velocity; sends NOTHING to a robot.
You move the camera by hand in place of the arm.

Run from the repo root with the camera plugged in:
    .venv\\Scripts\\python.exe tests\\pipeline_live_test.py [--alpha 0.8] [--gain 0.03]

Comparing alpha values: press 'd', move the camera off the desired view
and hold it still there for ~10 s (not converged). Note the jitter line at
the bottom; lower is steadier. Then check it still converges by following
the arrows.

Keys:
    d  capture the desired image from the current camera view
    r  reset the EMA and goal state
    q  quit

What to check:
    1. Hold still after 'd': VALID, small numbers, no arrows, then AT GOAL.
    2. Move the camera away, then follow the arrows: the arrows and the
       median error (in patches) shrink and AT GOAL comes back (within 1.5
       patches per axis, about 44 px sideways or 33 px vertically at
       640 x 480; see PipelineConfig).
    3. Cover the lens: STOP with a reason, all velocities zero.
"""

import argparse

import cv2
import numpy as np

from vitvs_arm.camera.realsense import RealSenseCamera
from vitvs_arm.pipeline import IBVSPipeline, PipelineConfig
from vitvs_arm.run import add_tuning_args, check_tuning_args
from vitvs_arm.vision.visualization import (
    JitterMeter, draw_matches, draw_panel, side_by_side, text, YELLOW,
)

WINDOW = "ViT-VS live test (left: desired, right: current)"


def main():
    parser = argparse.ArgumentParser(description="Live hand-held pipeline test")
    add_tuning_args(parser)
    args = parser.parse_args()
    check_tuning_args(parser, args)

    cfg = PipelineConfig(
        alpha=args.alpha,
        gain=args.gain,
        linear_deadband=args.linear_deadband,
        angular_deadband=args.angular_deadband,
    )
    jitter = JitterMeter()

    try:
        with RealSenseCamera() as cam:
            pipe = IBVSPipeline(cfg, cam.get_intrinsics())
            print(f"Device: {pipe.device}   alpha {cfg.alpha}   gain {cfg.gain}. "
                  f"Press 'd' to capture the desired image, 'q' to quit.")
            print(f"AT GOAL when median error <= {cfg.goal_patches} patches "
                  f"for {cfg.goal_frames} frames")

            desired_view = None

            while True:
                try:
                    frame = cam.read()
                except RuntimeError as exc:
                    print(f"Camera read failed: {exc}")
                    # Still read keys so 'q' works while the camera is failing
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
                    continue

                if pipe.has_desired:
                    r = pipe.step(frame)
                    jitter.update(r)
                    canvas = draw_matches(desired_view, frame.color, r)
                    view = np.vstack([canvas, draw_panel(canvas.shape[1], r, cfg, jitter.stats())])
                else:
                    view = side_by_side(None, frame.color)
                    text(view, "press 'd' to capture the desired image", (20, 40), YELLOW, 0.6)

                cv2.imshow(WINDOW, view)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("d"):
                    pipe.set_desired(frame.color)
                    desired_view = frame.color.copy()
                    print("Desired image captured")
                if key == ord("r"):
                    pipe.reset()
                    jitter.reset()
                    print("EMA, goal and jitter state reset")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
