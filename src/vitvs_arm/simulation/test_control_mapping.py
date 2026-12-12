
"""Test all six camera optical-frame velocity mappings in Gazebo.

Run with Gazebo already running and unpaused:

PYTHONPATH=src .venv/bin/python -m vitvs_arm.simulation.test_control_mapping
"""

import time
import numpy as np

from vitvs_arm.simulation.gazebo_controller import (
    GazeboCameraController,
    quaternion_to_rotation,
    quaternion_multiply,
    MAX_DT,
    MAX_LINEAR_STEP,
    MAX_ANGULAR_STEP,
    OPTICAL_TO_LINK,
)


# ------------------------------------------------------------
# Test configuration
# ------------------------------------------------------------

DT = 0.1
STEPS = 10
SETTLE_TIME = 1.0

LINEAR_TEST_SPEED = 0.05   # m/s
ANGULAR_TEST_SPEED = 0.20  # rad/s

# Six unit directions in the camera optical frame.
DOFS = [
    ("Linear X (right)",       0,  LINEAR_TEST_SPEED),
    ("Linear Y (down)",        1,  LINEAR_TEST_SPEED),
    ("Linear Z (forward)",     2,  LINEAR_TEST_SPEED),
    ("Angular X (roll)",       3,  ANGULAR_TEST_SPEED),
    ("Angular Y (pitch)",      4,  ANGULAR_TEST_SPEED),
    ("Angular Z (yaw)",        5,  ANGULAR_TEST_SPEED),
]


def quaternion_conjugate(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quaternion_to_rotation_vector(q):
    """Convert quaternion [x,y,z,w] to an axis-angle rotation vector."""

    q = np.asarray(q, dtype=float)
    q /= np.linalg.norm(q)

    # Use the shortest representation.
    if q[3] < 0:
        q = -q

    sin_half = np.linalg.norm(q[:3])

    if sin_half < 1e-10:
        return np.zeros(3)

    angle = 2.0 * np.arctan2(sin_half, q[3])
    axis = q[:3] / sin_half

    return axis * angle


def reset_pose(controller, position, orientation):
    """Restore the original Gazebo model pose."""

    success, accepted = controller.pose_client.set_pose(
        position.copy(),
        orientation.copy(),
    )

    if not success or not accepted:
        raise RuntimeError("Failed to restore initial Gazebo camera pose.")

    controller.position = position.copy()
    controller.orientation = orientation.copy()

    time.sleep(SETTLE_TIME)


def run_test(controller, baseline_position, baseline_orientation,
             dof_name, dof_index, speed, direction):

    # Restore the same starting pose before every individual test.
    reset_pose(
        controller,
        baseline_position,
        baseline_orientation,
    )

    velocity = np.zeros(6)
    velocity[dof_index] = direction * speed

    R_world_link = quaternion_to_rotation(baseline_orientation)

    optical_to_world = R_world_link @ OPTICAL_TO_LINK

    if dof_index < 3:
        expected_direction = optical_to_world[:, dof_index]
        print(
            f"\n{'=' * 60}\n"
            f"TEST: {dof_name} | "
            f"{'POSITIVE' if direction > 0 else 'NEGATIVE'}\n"
            f"Expected world translation direction: "
            f"{expected_direction}"
        )
    else:
        expected_direction = optical_to_world[:, dof_index - 3]
        print(
            f"\n{'=' * 60}\n"
            f"TEST: {dof_name} | "
            f"{'POSITIVE' if direction > 0 else 'NEGATIVE'}\n"
            f"Expected world rotation axis: "
            f"{expected_direction}"
        )

    # Feed the artificial velocity into the actual controller.
    for _ in range(STEPS):
        controller.move(velocity, DT)
        time.sleep(DT)

    time.sleep(SETTLE_TIME)

    final_position = controller.position.copy()
    final_orientation = controller.orientation.copy()

    position_delta = final_position - baseline_position

    q_delta = quaternion_multiply(
        final_orientation,
        quaternion_conjugate(baseline_orientation),
    )

    rotation_delta = quaternion_to_rotation_vector(q_delta)

    print(f"Initial position: {baseline_position}")
    print(f"Final position:   {final_position}")
    print(f"Position delta:   {position_delta}")
    print(f"Rotation delta:   {rotation_delta}")

    if dof_index < 3:
        actual_norm = np.linalg.norm(position_delta)
        print(f"Translation magnitude: {actual_norm:.6f} m")
    else:
        actual_norm = np.linalg.norm(rotation_delta)
        print(f"Rotation magnitude: {actual_norm:.6f} rad")


def main():

    print("\nConnecting to Gazebo camera controller...")

    controller = GazeboCameraController()

    try:
        controller.wait_for_initial_pose()

        baseline_position = controller.position.copy()
        baseline_orientation = controller.orientation.copy()

        print("\nInitial camera pose:")
        print("Position:", baseline_position)
        print("Orientation:", baseline_orientation)

        print("\nStarting six-DOF control mapping test.")
        print("Watch the Gazebo camera model during each test.")
        print("Press Ctrl+C to stop.\n")

        for dof_name, dof_index, speed in DOFS:

            for direction in (1, -1):

                run_test(
                    controller,
                    baseline_position,
                    baseline_orientation,
                    dof_name,
                    dof_index,
                    speed,
                    direction,
                )

        print("\nAll six DOFs tested.")

    except KeyboardInterrupt:
        print("\nTest interrupted.")

    finally:
        print("\nRestoring initial camera pose...")

        try:
            reset_pose(
                controller,
                baseline_position,
                baseline_orientation,
            )
        except Exception as exc:
            print("Could not restore initial pose:", exc)

        controller.close()
        print("Test finished.")


if __name__ == "__main__":
    main()
