
"""
Main Raspberry Pi robot controller.

Laptop:
    RealSense -> DINOv2 -> IBVS -> USB Serial

Raspberry Pi:
    SerialReceiver -> RobotController
                   -> ArmKinematics
                   -> MotorController
                   -> PCA9685 -> MG996R servos

Run:
    python -m vitvs_arm.robot.robot_controller --port /dev/ttyACM0

Protocol:
    Laptop -> Pi:
        vel      Camera velocity command
        rotate   Camera rotation request

    Pi -> Laptop:
        rotate_done

Safety:
    - Reject malformed messages.
    - Ignore duplicate/out-of-order sequence numbers.
    - Stop motion if no valid velocity message arrives within timeout.
    - STOP and CONVERGED hold the current commanded pose.
    - Rotation is nonblocking and can be interrupted by STOP.
    - Joint velocity and servo position limits are enforced.
"""

import argparse
import time
import curses

import numpy as np

from motor_controller import MotorController
from arm_kinematics import ArmKinematics
from serial_link_receiver import SerialReceiver
from tcp_server import TCPServer

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

NUM_JOINTS = 5

LOOP_HZ = 50.0
LOOP_DT = 1.0 / LOOP_HZ

SERIAL_TIMEOUT = 0.3

DAMPING = 0.05
MAX_JOINT_VELOCITY = 0.5  # rad/s

ROTATION_DURATION = 1.0

CAMERA_OFFSET = 0.015
TELEOP_MAX_STEP_DEG = 10.0

class RobotController:

    # def __init__(self, port="/dev/ttyACM0", baud=115200):
    def __init__(self, host="0.0.0.0", tcp_port=5000):

        print("\nInitializing robot controller...")

        # -------------------------------------------------
        # Initialize motor controller
        # -------------------------------------------------

        self.motor = MotorController()

        # MotorController owns the home position and trajectory.
        print("Moving robot to home position...")
        self.motor.home()

        self.q = self._get_current_joint_angles()

        # -------------------------------------------------
        # Initialize kinematics and serial communication
        # -------------------------------------------------

        self.kinematics = ArmKinematics(
            camera_offset=CAMERA_OFFSET
        )

        # Uncomment which reciever type used for the pi
        # self.receiver = SerialReceiver(
        #     port=port,
        #     baud=baud
        # )

        self.receiver = TCPServer(
            host=host,
            port=tcp_port
        )

        # -------------------------------------------------
        # Controller state
        # -------------------------------------------------

        self.running = False
        self.active = False

        self.velocity = np.zeros(6, dtype=float)

        self.last_velocity_time = None
        self.last_seq = -1
        self.last_loop_time = time.monotonic()

        # Nonblocking rotation state.
        # None means no rotation is currently running.
        self.rotation = None

        print("Robot initialized.")
        print(f"Commanded joint angles (deg): {np.rad2deg(self.q)}")
        # print(f"Serial port: {port}")
        print(f"TCP server: {host}:{tcp_port}")
        print(f"Control frequency: {LOOP_HZ:.0f} Hz")
        print("Waiting for laptop commands...\n")

    # -----------------------------------------------------
    # Initial joint state
    # -----------------------------------------------------

    def _get_current_joint_angles(self):
        """
        Recover joint coordinates from MotorController's
        current commanded servo angles.

        current_angles contains servo angles in degrees,
        not robot joint coordinates.
        """

        servo_angles = self.motor.current_angles

        if servo_angles is None:
            raise RuntimeError(
                "MotorController has no commanded servo position "
                "after homing."
            )

        servo_angles = np.asarray(servo_angles, dtype=float)

        offsets = np.asarray(
            self.motor.servo_offsets,
            dtype=float
        )

        directions = np.asarray(
            self.motor.servo_directions,
            dtype=float
        )

        if servo_angles.shape != (NUM_JOINTS,):
            raise ValueError(
                f"Expected {NUM_JOINTS} servo angles, "
                f"got {servo_angles.shape}"
            )

        if not np.all(np.isfinite(servo_angles)):
            raise ValueError("Invalid servo angles after homing.")

        if np.any(np.abs(directions) < 1e-9):
            raise ValueError("Servo directions cannot be zero.")

        q_deg = (servo_angles - offsets) / directions

        return np.deg2rad(q_deg)

    # -----------------------------------------------------
    # Serial message handling
    # -----------------------------------------------------

    def handle_message(self, msg):

        msg_type = msg.get("type")
        seq = msg.get("seq")

        # Validate sequence number.
        if (
            not isinstance(seq, int)
            or isinstance(seq, bool)
            or seq <= self.last_seq
        ):
            return

        if msg_type == "vel":

            if not self._handle_velocity(msg):
                return

        elif msg_type == "rotate":

            if not self._handle_rotation(msg):
                return

        elif msg_type == "teleop":

            if not self._handle_teleop(msg):
                return

        else:
            return

        self.last_seq = seq

    def _handle_velocity(self, msg):
        """
        Process an incoming camera velocity command.

        Returns True if the message was accepted.
        """

        status = msg.get("status")

        # STOP and CONVERGED interrupt any ongoing movement.
        if status in ("STOP", "CONVERGED"):

            self.velocity[:] = 0.0
            self.active = False
            self.last_velocity_time = None

            if self.rotation is not None:
                print("[ROTATE] Rotation interrupted.")

            self.rotation = None

            print(f"[{status}] Holding current commanded position.")

            return True

        if status != "OK":
            return False

        # Do not allow IBVS commands to interfere with rotation.
        if self.rotation is not None:
            return False

        try:
            velocity = np.asarray(msg.get("v"), dtype=float)
        except (TypeError, ValueError):
            return False

        if velocity.shape != (6,) or not np.all(np.isfinite(velocity)):
            return False

        self.velocity = velocity
        self.last_velocity_time = time.monotonic()
        self.active = True

        print(
            f"[IBVS] Received camera velocity: "
            f"{np.round(self.velocity, 5)}"
        )

        return True

    
    def _handle_teleop(self, msg):
        """Jog one joint by a small delta. Rejected during IBVS or rotation."""

        if self.rotation is not None or self.active:
            return False

        joint = msg.get("joint")
        if (
            not isinstance(joint, int)
            or isinstance(joint, bool)
            or not 0 <= joint < NUM_JOINTS
        ):
            return False

        try:
            delta_deg = float(msg.get("delta_deg"))
        except (TypeError, ValueError):
            return False

        if (
            not np.isfinite(delta_deg)
            or abs(delta_deg) > TELEOP_MAX_STEP_DEG
        ):
            return False

        q_next = self.q.copy()
        q_next[joint] += np.deg2rad(delta_deg)

        # Clamp to servo limits; at a limit the joint simply won't move.
        q_next = self._clamp_joint_positions(q_next)

        self.motor.set_joint_angles(q_next)
        self.q = q_next

        print(f"[TELEOP] joint {joint} {delta_deg:+.1f} deg -> "
                f"{np.round(np.rad2deg(self.q), 1)}")
        return True

    # -----------------------------------------------------
    # Nonblocking rotation
    # -----------------------------------------------------

    def _handle_rotation(self, msg):
        """
        Start a nonblocking camera rotation trajectory.

        The actual movement is perfo
        rmed by update_rotation()
        inside the main control loop.
        """

        if self.rotation is not None:
            print("[ROTATE] Already rotating. Request rejected.")
            return False

        try:
            angle_deg = float(msg.get("angle_deg"))
        except (TypeError, ValueError):
            return False

        if not np.isfinite(angle_deg):
            return False

        print(
            f"\n[ROTATE] Requested camera rotation: "
            f"{angle_deg:.1f} deg"
        )

        # Stop normal IBVS control.
        self.active = False
        self.velocity[:] = 0.0
        self.last_velocity_time = None

        target_q = self.q.copy()
        target_q[4] += np.deg2rad(angle_deg)

        if not self._within_servo_limits(target_q):
            print("[ROTATE] Requested rotation exceeds servo limits.")
            return False

        # Store trajectory information instead of moving immediately.
        self.rotation = {
            "seq": msg["seq"],
            "start_q": self.q.copy(),
            "target_q": target_q,
            "start_time": time.monotonic(),
            "duration": ROTATION_DURATION,
        }

        print("[ROTATE] Rotation trajectory started.")

        return True

    def update_rotation(self):
        """
        Advance the rotation trajectory.

        Uses quintic smoothstep interpolation:

            s(u) = 10u^3 - 15u^4 + 6u^5

        This gives zero velocity and acceleration at both endpoints.
        """

        if self.rotation is None:
            return

        trajectory = self.rotation

        elapsed = time.monotonic() - trajectory["start_time"]
        duration = trajectory["duration"]

        u = np.clip(elapsed / duration, 0.0, 1.0)

        # Quintic smoothstep.
        s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5

        q_start = trajectory["start_q"]
        q_target = trajectory["target_q"]

        q_next = q_start + s * (q_target - q_start)

        # Send the current trajectory position to the servos.
        self.motor.set_joint_angles(q_next)
        self.q = q_next

        # Complete the rotation.
        if u >= 1.0:

            seq = trajectory["seq"]

            self.q = q_target.copy()
            self.rotation = None

            self.receiver.send_rotate_done(seq)

            print("[ROTATE] Rotation complete.")

    # -----------------------------------------------------
    # Servo limits
    # -----------------------------------------------------

    def _raw_servo_angles(self, q):
        """Convert joint coordinates into calibrated servo angles."""

        return (
            np.asarray(self.motor.servo_directions) * np.rad2deg(q)
            + np.asarray(self.motor.servo_offsets)
        )

    def _within_servo_limits(self, q):
        """Check whether all servo angles are within configured limits."""

        servo_angles = self._raw_servo_angles(q)

        return bool(
            np.all(servo_angles >= self.motor.min_angle)
            and np.all(servo_angles <= self.motor.max_angle)
        )

    def _limit_joint_velocity(self, qdot):
        """Limit joint velocity and prevent movement farther into servo limits."""

        qdot = np.clip(
            qdot,
            -MAX_JOINT_VELOCITY,
            MAX_JOINT_VELOCITY
        )

        servo_angles = self._raw_servo_angles(self.q)

        directions = np.asarray(
            self.motor.servo_directions,
            dtype=float
        )

        lower = self.motor.min_angle
        upper = self.motor.max_angle

        for i in range(NUM_JOINTS):

            servo_velocity = qdot[i] * directions[i]

            if servo_angles[i] <= lower and servo_velocity < 0:
                qdot[i] = 0.0

            elif servo_angles[i] >= upper and servo_velocity > 0:
                qdot[i] = 0.0

        return qdot

    def _clamp_joint_positions(self, q):
        """Clamp a joint configuration to the configured servo limits."""

        directions = np.asarray(
            self.motor.servo_directions,
            dtype=float
        )

        offsets = np.asarray(
            self.motor.servo_offsets,
            dtype=float
        )

        servo_angles = self._raw_servo_angles(q)

        servo_angles = np.clip(
            servo_angles,
            self.motor.min_angle,
            self.motor.max_angle
        )

        q_deg = (servo_angles - offsets) / directions

        return np.deg2rad(q_deg)

    # -----------------------------------------------------
    # Camera velocity -> joint velocity
    # -----------------------------------------------------

    def camera_velocity_to_joint_velocity(self, camera_velocity):
        """
        Convert camera twist into joint velocities.

        camera_velocity:
            [vx, vy, vz, wx, wy, wz]

        Returns:
            [q0_dot, q1_dot, q2_dot, q3_dot, q4_dot]

        Uses damped least squares:

            q_dot = J.T @ inv(J @ J.T + lambda^2 I) @ V
        """

        J = self.kinematics.get_jacobian(self.q)

        if J.shape != (6, NUM_JOINTS):
            raise ValueError(
                f"Expected a 6x5 camera Jacobian, got {J.shape}"
            )

        identity = np.eye(6)

        A = J @ J.T + (DAMPING ** 2) * identity

        qdot = J.T @ np.linalg.solve(
            A,
            camera_velocity
        )

        if not np.all(np.isfinite(qdot)):
            raise ValueError("Invalid joint velocity calculated.")

        return self._limit_joint_velocity(qdot)

    # -----------------------------------------------------
    # Robot update
    # -----------------------------------------------------

    def update_robot(self, dt):

        # Rotation has priority over normal IBVS motion.
        if self.rotation is not None:
            self.update_rotation()
            return

        if not self.active:
            return

        # Communication watchdog.
        if (
            self.last_velocity_time is None
            or time.monotonic() - self.last_velocity_time > SERIAL_TIMEOUT
        ):
            self.velocity[:] = 0.0
            self.active = False

            print(
                "[TIMEOUT] No velocity command received. "
                "Holding position."
            )

            return

        if dt <= 0.0:
            return

        qdot = self.camera_velocity_to_joint_velocity(
            self.velocity
        )

        print(
            f"[ROBOT] qdot (rad/s): {np.round(qdot, 5)}"
        )

        q_next = self.q + qdot * dt

        # Enforce servo limits.
        q_next = self._clamp_joint_positions(q_next)

        self.q = q_next

        self.motor.set_joint_angles(self.q)

    # -----------------------------------------------------
    # Main loop
    # -----------------------------------------------------

    def run(self):

        self.running = True

        try:

            while self.running:

                loop_start = time.monotonic()

                # 1. Receive laptop messages.
                messages = self.receiver.read_messages()

                for msg in messages:
                    self.handle_message(msg)

                # 2. Calculate loop time.
                dt = loop_start - self.last_loop_time
                self.last_loop_time = loop_start

                dt = np.clip(dt, 0.0, LOOP_DT * 2.0)

                # 3. Update rotation or IBVS motion.
                self.update_robot(dt)

                # 4. Maintain control frequency.
                elapsed = time.monotonic() - loop_start
                sleep_time = LOOP_DT - elapsed

                if sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\nKeyboard interrupt received.")

        finally:
            self.shutdown()

    # -----------------------------------------------------
    # Shutdown
    # -----------------------------------------------------

    def shutdown(self):

        print("\nShutting down robot controller...")

        self.running = False
        self.active = False
        self.velocity[:] = 0.0
        self.rotation = None

        try:
            self.receiver.close()
        except Exception:
            pass

        # Intentionally do not call MotorController.close().
        # Its close() method disables PCA9685 outputs, which
        # can release servo holding torque and allow the arm
        # to sag under gravity.

        print("Serial connection closed.")
        print("Robot controller stopped.")




def run_teleop(step_deg=2.0):
    """
    Standalone keyboard teleoperation for the ROT3U arm.

    Each keypress jogs one joint by step_deg.
    PWM stays active when teleop exits.
    """

    print("\nInitializing teleoperation...")

    motor = MotorController()

    print("Moving to home position...")
    motor.home(duration=2.0)

    offsets = np.asarray(motor.servo_offsets, dtype=float)
    directions = np.asarray(motor.servo_directions, dtype=float)

    if np.any(np.abs(directions) < 1e-9):
        raise ValueError("Servo directions cannot be zero.")

    # Recover joint coordinates from the commanded servo angles.
    q = np.deg2rad(
        (motor.current_angles - offsets) / directions
    )

    joint_names = [
        "Base",
        "Shoulder",
        "Elbow",
        "Wrist Pitch",
        "Wrist Roll"
    ]

    # Positive and negative jog keys.
    key_map = {
        ord("1"): (0, 1),
        ord("q"): (0, -1),

        ord("2"): (1, 1),
        ord("w"): (1, -1),

        ord("3"): (2, 1),
        ord("e"): (2, -1),

        ord("4"): (3, 1),
        ord("r"): (3, -1),

        ord("5"): (4, 1),
        ord("t"): (4, -1),
    }

    def terminal(stdscr):
        nonlocal q

        curses.curs_set(0)
        stdscr.nodelay(True)
        stdscr.keypad(True)
        stdscr.timeout(50)

        while True:
            stdscr.erase()

            stdscr.addstr(0, 0, "ROT3U ARM TELEOPERATION")
            stdscr.addstr(1, 0, "=" * 35)

            stdscr.addstr(3, 0, "JOINT CONTROLS")
            stdscr.addstr(4, 0, "  1 / q : Base       + / -")
            stdscr.addstr(5, 0, "  2 / w : Shoulder   + / -")
            stdscr.addstr(6, 0, "  3 / e : Elbow      + / -")
            stdscr.addstr(7, 0, "  4 / r : Wrist Pitch + / -")
            stdscr.addstr(8, 0, "  5 / t : Wrist Roll  + / -")

            stdscr.addstr(10, 0, f"Jog increment: {step_deg:.1f} degrees")
            stdscr.addstr(12, 0, "CURRENT JOINT POSITIONS")

            for i, name in enumerate(joint_names):
                angle = np.rad2deg(q[i])
                stdscr.addstr(
                    13 + i,
                    0,
                    f"{name:<15}: {angle:7.2f} deg"
                )

            stdscr.addstr(19, 0, "SPACE: Hold current position")
            stdscr.addstr(20, 0, "ESC: Exit teleoperation")
            stdscr.addstr(22, 0, "PWM remains active after exiting.")

            stdscr.refresh()

            key = stdscr.getch()

            if key == -1:
                continue

            # Exit without disabling PWM.
            if key == 27:
                break

            if key == ord(" "):
                continue

            if key not in key_map:
                continue

            joint, direction = key_map[key]

            # Jog the selected joint.
            q_next = q.copy()

            q_next[joint] += (
                direction * np.deg2rad(step_deg)
            )

            # Convert to calibrated servo angles.
            servo_angles = motor.joint_to_servo_angles(q_next)

            # Recover the actual achievable joint coordinates
            # after applying servo limits.
            q_next = np.deg2rad(
                (servo_angles - offsets) / directions
            )

            # Command all joints. Unchanged joints retain
            # their previous commanded positions.
            motor.set_joint_angles(q_next)

            q = q_next

    try:
        curses.wrapper(terminal)

    finally:
        # Intentionally leave PWM enabled.
        # Do NOT call motor.close() or motor.disable_all().
        print("\nTeleoperation ended.")
        print("Servos are still receiving PWM commands.")
        print(
            "Final commanded joint angles (deg):",
            np.round(np.rad2deg(q), 2)
        )

# ---------------------------------------------------------
# Entry point
# ---------------------------------------------------------


def main():

    parser = argparse.ArgumentParser(
        description="ROT3U Raspberry Pi robot controller"
    )

    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="TCP server bind address"
    )

    parser.add_argument(
        "--tcp-port",
        type=int,
        default=5000,
        help="TCP server port"
    )

    parser.add_argument(
        "--teleop",
        action="store_true",
        help="Start keyboard teleoperation instead of TCP control"
    )

    parser.add_argument(
        "--step",
        type=float,
        default=2.0,
        help="Teleoperation jog increment in degrees"
    )

    args = parser.parse_args()

    if args.step <= 0:
        parser.error("--step must be positive")

    if args.teleop:
        run_teleop(step_deg=args.step)
        return

    robot = None

    try:
        robot = RobotController(
            host=args.host,
            tcp_port=args.tcp_port
        )

        robot.run()

    except Exception as exc:
        print(f"\n[FATAL ERROR] {exc}")

        if robot is not None:
            robot.shutdown()

        raise


if __name__ == "__main__":
    main()
