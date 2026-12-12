"""Run IBVS with direct Gazebo camera pose control.

Run from the repository root:
    PYTHONPATH=src .venv/bin/python -m vitvs_arm.simulation.gazebo_controller
"""

from pathlib import Path
import time

import cv2
import numpy as np

from threading import Event, Lock
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node

from vitvs_arm.pipeline import IBVSPipeline, PipelineConfig
from vitvs_arm.simulation.gazebo_camera import (
    GazeboRGBDCamera,
    GazeboDepthFrame,
)
from vitvs_arm.simulation.run_gazebo_ibvs import (
    PipelineIntrinsics,
    PipelineFrame,
)
from vitvs_arm.simulation.gazebo_pose_client import GazeboPoseClient


# ---------------------------------------------------------------------
# Controller configuration
# ---------------------------------------------------------------------

MODEL_NAME = "ibvs_camera"
SET_POSE_SERVICE = "/world/ibvs_world/set_pose"

# The sensor is offset +0.03 m along camera_link's local X axis.
SENSOR_OFFSET = np.array([0.03, 0.0, 0.0])

# Convert OpenCV optical coordinates (right, down, forward)
# into Gazebo camera_link coordinates (forward, left, up).
OPTICAL_TO_LINK = np.array([
    [0.0,  0.0,  1.0],
    [-1.0, 0.0,  0.0],
    [0.0, -1.0, 0.0],
])

# Conservative initial motion settings.
VELOCITY_SCALE = 1.0
MAX_DT = 0.1
MAX_LINEAR_STEP = 0.001       # meters per update
MAX_ANGULAR_STEP = 0.005      # radians per update

# Model-origin workspace limits in world coordinates.
X_LIMITS = (-0.5, 2.35)
Y_LIMITS = (-1.0, 1.0)
Z_LIMITS = (0.5, 2.0)

# ---------------------------------------------------------------------
# Quaternion helpers
# ---------------------------------------------------------------------

def quaternion_to_rotation(q):
    """Convert quaternion [x, y, z, w] into a 3x3 rotation matrix."""

    x, y, z, w = q
    norm = np.linalg.norm(q)

    if norm < 1e-12:
        raise ValueError("Invalid zero-length quaternion")

    x, y, z, w = q / norm

    return np.array([
        [
            1 - 2 * (y*y + z*z),
            2 * (x*y - z*w),
            2 * (x*z + y*w),
        ],
        [
            2 * (x*y + z*w),
            1 - 2 * (x*x + z*z),
            2 * (y*z - x*w),
        ],
        [
            2 * (x*z - y*w),
            2 * (y*z + x*w),
            1 - 2 * (x*x + y*y),
        ],
    ])


def quaternion_multiply(a, b):
    """Hamilton product of quaternions [x, y, z, w]."""

    ax, ay, az, aw = a
    bx, by, bz, bw = b

    return np.array([
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz,
    ])


def integrate_orientation(q, angular_velocity_world, dt):
    """Integrate world-frame angular velocity into a quaternion."""

    speed = np.linalg.norm(angular_velocity_world)

    if speed < 1e-12:
        return q.copy()

    angle = speed * dt
    axis = angular_velocity_world / speed

    dq = np.concatenate((
        axis * np.sin(angle / 2.0),
        [np.cos(angle / 2.0)],
    ))

    q_new = quaternion_multiply(dq, q)
    return q_new / np.linalg.norm(q_new)


# ---------------------------------------------------------------------
# Gazebo pose control
# ---------------------------------------------------------------------

class GazeboCameraController:

    POSE_TOPIC = "/world/ibvs_world/pose/info"

    def __init__(self):
        self.pose_node = Node()
        self.pose_client = GazeboPoseClient()

        self.position = None
        self.orientation = None

        self._pose_received = Event()
        self._pose_lock = Lock()

        if not self.pose_node.subscribe(
            Pose_V,
            self.POSE_TOPIC,
            self._pose_callback,
        ):
            raise RuntimeError(
                f"Could not subscribe to {self.POSE_TOPIC}"
            )

    def _pose_callback(self, msg):
        for pose in msg.pose:
            if pose.name != MODEL_NAME:
                continue

            with self._pose_lock:
                # Only use the topic to initialize the controller.
                if self._pose_received.is_set():
                    return

                self.position = np.array([
                    pose.position.x,
                    pose.position.y,
                    pose.position.z,
                ])

                self.orientation = np.array([
                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w,
                ])

                self._pose_received.set()

            return

    def wait_for_initial_pose(self, timeout=5.0):
        if not self._pose_received.wait(timeout):
            raise TimeoutError(
                f"Did not receive the pose of {MODEL_NAME} "
                f"from {self.POSE_TOPIC}"
            )

        print(f"Gazebo model position: {self.position}")
        print(f"Gazebo model orientation: {self.orientation}")

    def move(self, velocity_camera, dt):
        """Apply camera optical-frame twist to the Gazebo model."""

        if dt <= 0:
            return

        R_world_link = quaternion_to_rotation(self.orientation)
        R_world_optical = R_world_link @ OPTICAL_TO_LINK

        linear_camera = velocity_camera[:3]
        angular_camera = velocity_camera[3:]

        linear_world = R_world_optical @ linear_camera
        angular_world = R_world_optical @ angular_camera

        linear_step = linear_world * dt
        angular_step = angular_world * dt

        linear_norm = np.linalg.norm(linear_step)
        angular_norm = np.linalg.norm(angular_step)

        if linear_norm > MAX_LINEAR_STEP:
            linear_step *= MAX_LINEAR_STEP / linear_norm

        if angular_norm > MAX_ANGULAR_STEP:
            angular_step *= MAX_ANGULAR_STEP / angular_norm

        old_position = self.position.copy()
        old_orientation = self.orientation.copy()

        sensor_position = (
            self.position + R_world_link @ SENSOR_OFFSET
        )

        sensor_position_new = sensor_position + linear_step

        orientation_new = integrate_orientation(
            self.orientation,
            angular_step / dt,
            dt,
        )

        R_world_link_new = quaternion_to_rotation(orientation_new)

        position_new = (
            sensor_position_new
            - R_world_link_new @ SENSOR_OFFSET
        )

        position_new[0] = np.clip(position_new[0], *X_LIMITS)
        position_new[1] = np.clip(position_new[1], *Y_LIMITS)
        position_new[2] = np.clip(position_new[2], *Z_LIMITS)

        success, accepted = self.pose_client.set_pose(
            position_new,
            orientation_new,
        )

        if not success or not accepted:
            raise RuntimeError(
                "Gazebo failed to set camera pose:\n"
                f"Transport success: {success}\n"
                f"Service accepted pose: {accepted}\n"
                f"Attempted position: {position_new}\n"
                f"Attempted orientation: {orientation_new}"
            )

        self.position = position_new
        self.orientation = orientation_new

    def close(self):
        self.pose_client.close()


# ---------------------------------------------------------------------
# Main IBVS loop
# ---------------------------------------------------------------------



def show_camera_comparison(
    desired_bgr,
    current_bgr,
    desired_px=None,
    current_px=None,
    valid_mask=None,
):
    """Display desired/current frames with correspondence lines across panels."""

    height, width = desired_bgr.shape[:2]

    current_bgr = cv2.resize(
        current_bgr,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    desired_display = desired_bgr.copy()
    current_display = current_bgr.copy()

    comparison = np.hstack([
        desired_display,
        current_display,
    ])


    if (
        desired_px is not None
        and current_px is not None
    ):
        desired_points = desired_px.detach().cpu().numpy()
        current_points = current_px.detach().cpu().numpy()

        if valid_mask is not None:
            valid = valid_mask.detach().cpu().numpy().astype(bool)
        else:
            valid = np.zeros(len(desired_points), dtype=bool)

        for p_des, p_cur, depth_valid in zip(
            desired_points, current_points, valid
        ):
            dx, dy = map(int, np.round(p_des))
            cx, cy = map(int, np.round(p_cur))

            # Green = valid depth; red = invalid depth.
            color = (0, 255, 0) if depth_valid else (0, 0, 255)

            cv2.line(
                comparison,
                (dx, dy),
                (cx + width, cy),
                color,
                1,
                cv2.LINE_AA,
            )

            cv2.circle(comparison, (dx, dy), 3, color, -1)
            cv2.circle(comparison, (cx + width, cy), 3, color, -1)

    cv2.putText(
        comparison,
        "DESIRED VIEW",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        comparison,
        "CURRENT CAMERA VIEW",
        (width + 15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    cv2.imshow("IBVS: Desired vs Current View", comparison)

    return cv2.waitKey(1) & 0xFF

def main():

    project_root = Path(__file__).resolve().parents[3]
    desired_path = project_root / "data" / "sim_goal_view.png"

    desired_bgr = cv2.imread(
        str(desired_path),
        cv2.IMREAD_COLOR,
    )

    if desired_bgr is None:
        raise FileNotFoundError(
            f"Could not load desired image: {desired_path}"
        )

    print(f"Loaded desired image: {desired_path}")

    print("\nInitializing Gazebo RGB-D camera...")
    camera = GazeboRGBDCamera()
    calibration = camera.wait_for_calibration()

    desired_bgr = cv2.resize(
        desired_bgr,
        (calibration.width, calibration.height),
        interpolation=cv2.INTER_LINEAR,
    )

    desired_bgr = cv2.flip(desired_bgr, 1)

    print(
        f"Camera resolution: "
        f"{calibration.width}x{calibration.height}"
    )

    intrinsics = PipelineIntrinsics(
        fx=float(calibration.K[0, 0]),
        fy=float(calibration.K[1, 1]),
        cx=float(calibration.K[0, 2]),
        cy=float(calibration.K[1, 2]),
    )

    config = PipelineConfig(
        max_linear=0.3,
        max_angular=0.5,
        min_depth=0.1,
        max_depth=4.0,
    )

    print("\nInitializing IBVS pipeline...")
    pipeline = IBVSPipeline(config, intrinsics)
    pipeline.set_desired(desired_bgr)
    pipeline.start_run()

    print("IBVS pipeline initialized.")

    print("\nInitializing Gazebo camera controller...")
    controller = GazeboCameraController()
    controller.wait_for_initial_pose()

    print(f"Velocity scale: {VELOCITY_SCALE}")

    # Get the initial camera image before starting the control loop.
    initial_frame = camera.wait_for_frame(timeout=5.0)

    initial_bgr = cv2.cvtColor(
        initial_frame.rgb,
        cv2.COLOR_RGB2BGR,
    )

    print("\nDesired and current camera views displayed.")
    print("Starting closed-loop IBVS.")
    print("Press Q in the image window or Ctrl+C to stop.\n")

    frame_number = 0
    last_update_time = time.monotonic()

    try:
        while True:

            if frame_number == 0:
                gazebo_frame = initial_frame
            else:
                gazebo_frame = camera.wait_for_frame(timeout=5.0)

            frame_number += 1

            color_bgr = cv2.cvtColor(
                gazebo_frame.rgb,
                cv2.COLOR_RGB2BGR,
            )

            depth_frame = GazeboDepthFrame(
                gazebo_frame.depth
            )

            frame = PipelineFrame(
                color=color_bgr,
                depth_frame=depth_frame,
                frame_number=frame_number,
                timestamp_ms=gazebo_frame.timestamp * 1000.0,
            )

            result = pipeline.step(frame)

            key = show_camera_comparison(
                desired_bgr,
                color_bgr,
                result.desired_px,
                result.current_px,
                result.valid_mask,
            )

            if key == ord("q"):
                print("\nUser stopped the controller.")
                break

            now = time.monotonic()
            dt = min(now - last_update_time, MAX_DT)
            last_update_time = now

            if result.converged:
                print(
                    f"[{frame_number:06d}] CONVERGED | "
                    f"error = {result.patch_error:.3f} patches"
                )
                break

            if not result.valid:
                print(
                    f"[DEBUG] matches={result.n_matches}, "
                    f"valid_depths={result.n_valid}, "
                    f"rank={result.rank}, "
                    f"condition={result.condition:.1f}"
                )

                if result.current_px is not None and result.valid_mask is not None:
                    points = result.current_px[result.valid_mask].cpu().numpy()

                    if len(points):
                        print(
                            f"[DEBUG] valid feature bounds: "
                            f"x=[{points[:, 0].min():.0f}, {points[:, 0].max():.0f}], "
                            f"y=[{points[:, 1].min():.0f}, {points[:, 1].max():.0f}]"
                        )

                print(
                    f"[{frame_number:06d}] INVALID | "
                    f"holding camera | {result.reason}"
                )
                continue

            velocity = (
                result.v.detach()
                .cpu()
                .numpy()
                .reshape(6)
            )

            # Reduce the pipeline command for the first closed-loop test.
            velocity *= VELOCITY_SCALE

            controller.move(velocity, dt)

            print(
                f"[{frame_number:06d}] MOVING | "
                f"v = [{', '.join(f'{x:+.4f}' for x in velocity)}] | "
                f"position = [{', '.join(f'{x:+.3f}' for x in controller.position)}] | "
                f"error = {result.patch_error:.3f} patches"
            )

    except KeyboardInterrupt:
        print("\nStopping camera controller.")

    finally:
        pipeline.reset()
        print("IBVS pipeline stopped.")
        controller.close()


if __name__ == "__main__":
    main()
