
import time
import numpy as np

import board
from adafruit_pca9685 import PCA9685


class MotorController:
    """
    ROT3U 5-DOF robotic arm motor controller.

    Communicates with a PCA9685 PWM driver over I2C
    to control five MG996R servo motors.

    Joint ordering:
        q[0] = Base rotation
        q[1] = Shoulder pitch
        q[2] = Elbow pitch
        q[3] = Wrist pitch
        q[4] = Wrist roll

    Input joint angles are in radians.
    """

    def __init__(
        self,
        address=0x40,
        frequency=50,
        channels=None,
        min_angle=0.0,
        max_angle=150.0,
        min_pulse=1000,
        max_pulse=2000,
        servo_offsets=None,
        servo_directions=None,
    ):

        self.num_joints = 5

        self.channels = channels if channels is not None else [0, 1, 2, 3, 4]
        self.min_angle = min_angle
        self.max_angle = max_angle

        self.min_pulse = min_pulse
        self.max_pulse = max_pulse

        # Mechanical calibration parameters
        self.servo_offsets = (
            servo_offsets if servo_offsets is not None
            else [0.0] * self.num_joints
        )

        self.servo_directions = (
            servo_directions if servo_directions is not None
            else [1.0] * self.num_joints
        )

        if len(self.channels) != self.num_joints:
            raise ValueError("Exactly five PCA9685 channels are required.")

        if len(self.servo_offsets) != self.num_joints:
            raise ValueError("Exactly five servo offsets are required.")

        if len(self.servo_directions) != self.num_joints:
            raise ValueError("Exactly five servo directions are required.")

        self.i2c = board.I2C()

        self.pca = PCA9685(
            self.i2c,
            address=address
        )

        self.pca.frequency = frequency

        self.frequency = frequency

        # Store last commanded servo angles
        self.home_angles = np.array([140, 0, 60, 0, 0], dtype=float)
        self.current_angles = self.joint_to_servo_angles(
            np.deg2rad(self.home_angles)
        )

        print("Motor controller initialized.")
        print(f"PCA9685 address: 0x{address:02X}")
        print(f"PWM frequency: {frequency} Hz")
        print(f"Servo channels: {self.channels}")

    def joint_to_servo_angles(self, q):
        """
        Convert robot joint angles (radians)
        into calibrated servo angles (degrees).
        """

        q = np.asarray(q, dtype=float)

        if q.shape != (self.num_joints,):
            raise ValueError("Expected five joint angles.")

        if not np.all(np.isfinite(q)):
            raise ValueError("Joint angles must be finite.")

        q_deg = np.rad2deg(q)

        servo_angles = (
            np.asarray(self.servo_directions) * q_deg
            + np.asarray(self.servo_offsets)
        )

        return np.clip(
            servo_angles,
            self.min_angle,
            self.max_angle
        )

    def angle_to_pulse(self, angle):
        """
        Convert servo angle (degrees)
        into PWM pulse width (microseconds).
        """

        angle = np.clip(
            angle,
            self.min_angle,
            self.max_angle
        )

        pulse = (
            self.min_pulse
            + (angle - self.min_angle)
            / (self.max_angle - self.min_angle)
            * (self.max_pulse - self.min_pulse)
        )

        return pulse

    def pulse_to_duty_cycle(self, pulse_us):
        """
        Convert pulse width into PCA9685
        16-bit duty cycle.
        """

        period_us = 1_000_000 / self.frequency

        duty_cycle = int(
            (pulse_us / period_us) * 65535
        )

        return np.clip(duty_cycle, 0, 65535)

    def set_servo_angle(self, joint, angle):
        """
        Command one servo using its calibrated angle.

        Args:
            joint: Joint index (0-4).
            angle: Servo angle in degrees.
        """

        if not 0 <= joint < self.num_joints:
            raise ValueError("Joint index must be between 0 and 4.")

        angle = np.clip(
            angle,
            self.min_angle,
            self.max_angle
        )

        pulse = self.angle_to_pulse(angle)

        duty = self.pulse_to_duty_cycle(pulse)

        channel = self.channels[joint]

        self.pca.channels[channel].duty_cycle = duty

    def set_joint_angles(self, q):
        """
        Command all five joints.

        Args:
            q: Desired robot joint angles in radians.
        """

        servo_angles = self.joint_to_servo_angles(q)

        for joint, angle in enumerate(servo_angles):
            self.set_servo_angle(joint, angle)

        self.current_angles = servo_angles.copy()

        return servo_angles

    # def move_joints(self, q_target, duration=1.0, steps=50):
    #     """
    #     Gradually move all servos toward a target configuration.

    #     Args:
    #         q_target: Desired joint angles in radians.
    #         duration: Movement duration in seconds.
    #         steps: Number of intermediate commands.
    #     """

    #     q_target = np.asarray(q_target, dtype=float)

    #     if q_target.shape != (self.num_joints,):
    #         raise ValueError("Expected five target joint angles.")

    #     if not np.all(np.isfinite(q_target)):
    #         raise ValueError("Target angles must be finite.")

    #     if duration < 0 or steps < 1:
    #         raise ValueError("Invalid duration or number of steps.")

    #     target_angles = self.joint_to_servo_angles(q_target)

    #     start_angles = self.current_angles.copy()

    #     for i in range(1, steps + 1):

    #         alpha = i / steps

    #         angles = (
    #             start_angles
    #             + alpha * (target_angles - start_angles)
    #         )

    #         for joint, angle in enumerate(angles):
    #             self.set_servo_angle(joint, angle)

    #         self.current_angles = angles.copy()

    #         time.sleep(duration / steps)


    def move_joints(self, q_target, duration=4.0):
        """
        Synchronized quintic trajectory for all five servos.

        q_target: target joint angles in radians
        duration: total movement time in seconds
        """

        q_target = np.asarray(q_target, dtype=float)

        if q_target.shape != (self.num_joints,):
            raise ValueError("Expected five target joint angles.")

        if not np.all(np.isfinite(q_target)):
            raise ValueError("Target angles must be finite.")

        if duration <= 0:
            raise ValueError("Duration must be positive.")

        # Convert target joint angles to servo angles (degrees).
        target_angles = self.joint_to_servo_angles(q_target)

        # Assumes the robot physically starts at home.
        start_angles = self.current_angles.copy()

        # Update at the PCA9685 frequency.
        steps = max(2, int(round(duration * self.frequency)))

        start_time = time.perf_counter()

        for i in range(1, steps + 1):

            # Normalized time from 0 to 1.
            u = i / steps

            # Quintic smoothstep trajectory.
            s = 10 * u**3 - 15 * u**4 + 6 * u**5

            # Calculate all five joint positions.
            angles = start_angles + s * (
                target_angles - start_angles
            )

            # Send commands to all five servos.
            for joint, angle in enumerate(angles):
                self.set_servo_angle(joint, angle)

            self.current_angles = angles.copy()

            # Maintain consistent update timing.
            next_time = start_time + (i / steps) * duration
            sleep_time = next_time - time.perf_counter()

            if sleep_time > 0:
                time.sleep(sleep_time)


    def home(self, duration=1.0):
        """
        Move all servos to their desired home positions.

        Servo order (base to wrist):
            Joint 0: 120 degrees
            Joint 1: 0 degrees
            Joint 2: 60 degrees
            Joint 3: 0 degrees
            Joint 4: 0 degrees
        """

        home_angles_deg = [120, 0, 60, 0, 0]

        home_angles = np.deg2rad(home_angles_deg)

        self.move_joints(
            home_angles,
            duration=duration
        )

    def disable_all(self):
        """
        Disable PWM outputs to release servo holding torque.

        The arm may move or fall under gravity.
        """

        for channel in self.channels:
            self.pca.channels[channel].duty_cycle = 0

        self.current_angles = None

    def close(self):
        """Release PWM outputs and I2C resources."""

        self.disable_all()
        self.pca.deinit()
        self.i2c.deinit()

        print("Motor controller closed.")

if __name__ == "__main__":

    motor = MotorController()

    try:

        # Home the robot
        motor.home(duration=2.0)

        time.sleep(1)

        # Example desired joint configuration
        q_deg = [180, 60, 60, 50, 120]

        q = np.deg2rad(q_deg)

        # Move to desired configuration
        motor.move_joints(
            q,
            duration=1.0
        )

        time.sleep(1)

        # Example desired joint configuration
        q_deg2 = [0, 10, 120, 10, 10]

        q2 = np.deg2rad(q_deg2)

        # Move to desired configuration
        motor.move_joints(
            q2,
            duration=1.0
        )

        time.sleep(1)

        motor.home(duration=2.0)

    except KeyboardInterrupt:
        print("Motor control interrupted.")

    finally:
        motor.close()