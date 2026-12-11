
"""Run the existing IBVS pipeline using Gazebo RGB-D camera frames.

No camera or robot commands are sent. This is a velocity-output dry run.

Run from the repository root:
    PYTHONPATH=src python3 -m vitvs_arm.simulation.run_gazebo_ibvs
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vitvs_arm.pipeline import IBVSPipeline, PipelineConfig
from vitvs_arm.simulation.gazebo_camera import (
    GazeboRGBDCamera,
    GazeboDepthFrame,
)


@dataclass
class PipelineIntrinsics:
    """Intrinsics interface expected by IBVSPipeline."""

    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class PipelineFrame:
    """Frame interface expected by IBVSPipeline.step()."""

    color: np.ndarray
    depth_frame: GazeboDepthFrame
    frame_number: int
    timestamp_ms: float


def main():
    project_root = Path(__file__).resolve().parents[3]
    desired_path = project_root / "data" / "chill_guy.png"

    # Load desired image in OpenCV BGR format.
    desired_bgr = cv2.imread(str(desired_path), cv2.IMREAD_COLOR)

    if desired_bgr is None:
        raise FileNotFoundError(
            f"Could not load desired image: {desired_path}"
        )

    print(f"Loaded desired image: {desired_path}")
    print(f"Desired image dimensions: {desired_bgr.shape[1]}x{desired_bgr.shape[0]}")

    # Connect to Gazebo.
    print("\nInitializing Gazebo RGB-D camera...")
    camera = GazeboRGBDCamera()

    calibration = camera.wait_for_calibration()

        # Stretch desired image to match the camera's pixel coordinate system.
    desired_bgr = cv2.resize(
        desired_bgr,
        (calibration.width, calibration.height),
        interpolation=cv2.INTER_LINEAR,
    )

    print(
        f"Desired image resized for IBVS: "
        f"{desired_bgr.shape[1]}x{desired_bgr.shape[0]}"
    )

    print("Gazebo camera calibration:")
    print(f"  Resolution: {calibration.width}x{calibration.height}")
    print(f"  fx: {calibration.K[0, 0]:.3f}")
    print(f"  fy: {calibration.K[1, 1]:.3f}")
    print(f"  cx: {calibration.K[0, 2]:.3f}")
    print(f"  cy: {calibration.K[1, 2]:.3f}")

    intrinsics = PipelineIntrinsics(
        fx=float(calibration.K[0, 0]),
        fy=float(calibration.K[1, 1]),
        cx=float(calibration.K[0, 2]),
        cy=float(calibration.K[1, 2]),
    )

    # Configure the existing IBVS pipeline.
    config = PipelineConfig(
        max_linear=0.05,
        max_angular=0.2,
        min_depth=0.3,
        max_depth=5.0,
    )

    print("\nInitializing IBVS pipeline...")
    pipeline = IBVSPipeline(config, intrinsics)

    print("Extracting desired-image features...")
    pipeline.set_desired(desired_bgr)
    pipeline.start_run()

    print("Desired features initialized.")

    # Receive frames and calculate camera velocities.
    frame_number = 0

    print("\nStarting IBVS dry run.")
    print("No camera movement commands will be sent.")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            gazebo_frame = camera.wait_for_frame(timeout=5.0)
            frame_number += 1

            # Gazebo publishes RGB; the existing pipeline expects BGR.
            color_bgr = cv2.cvtColor(
                gazebo_frame.rgb,
                cv2.COLOR_RGB2BGR,
            )

            # Adapt Gazebo's NumPy depth image to the existing
            # RealSense-compatible depth lookup interface.
            depth_frame = GazeboDepthFrame(gazebo_frame.depth)

            frame = PipelineFrame(
                color=color_bgr,
                depth_frame=depth_frame,
                frame_number=frame_number,
                timestamp_ms=gazebo_frame.timestamp * 1000.0,
            )

            result = pipeline.step(frame)

            velocity = result.v.reshape(-1).tolist()

            if result.valid:
                status = "CONVERGED" if result.converged else "VALID"

                print(
                    f"[{frame_number:06d}] {status} | "
                    f"v = [{', '.join(f'{x:+.5f}' for x in velocity)}] | "
                    f"matches = {result.n_matches} | "
                    f"valid depths = {result.n_valid} | "
                    f"error = {result.patch_error:.3f} patches | "
                    f"latency = {result.latency_ms:.1f} ms"
                )
            else:
                print(
                    f"[{frame_number:06d}] INVALID | "
                    f"reason: {result.reason} | "
                    f"latency = {result.latency_ms:.1f} ms"
                )

    except KeyboardInterrupt:
        print("\nStopping IBVS dry run.")

    finally:
        pipeline.reset()
        print("IBVS pipeline stopped.")


if __name__ == "__main__":
    main()
