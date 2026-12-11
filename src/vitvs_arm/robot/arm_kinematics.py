
import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3


class ArmKinematics:
    """
    ROT3U 5-DOF robotic arm kinematics using Robotics Toolbox.

    Joint order:
        q[0] = Base rotation
        q[1] = Shoulder pitch
        q[2] = Elbow pitch
        q[3] = Wrist pitch
        q[4] = Wrist roll

    All joint angles are in radians.

    Camera velocity ordering:
        [vx, vy, vz, wx, wy, wz]

    Linear velocity: meters/second
    Angular velocity: radians/second
    """

    def __init__(self, camera_offset=0.015):

        # -----------------------------------------
        # Robot dimensions (meters)
        # -----------------------------------------

        self.base_height = 0.115
        self.L1 = 0.105
        self.L2 = 0.100

        self.camera_offset = camera_offset

        # -----------------------------------------
        # Define robot using standard DH parameters
        # -----------------------------------------

        # self.robot = rtb.DHRobot(

        #     [

        #         # Joint 0: Base rotation
        #         rtb.RevoluteDH(
        #             d=0,
        #             a=0,
        #             alpha=0
        #         ),

        #         # Joint 1: Shoulder
        #         rtb.RevoluteDH(
        #             d=0,
        #             a=0,
        #             alpha=np.pi / 2
        #         ),

        #         # Joint 2: Elbow
        #         rtb.RevoluteDH(
        #             d=0,
        #             a=self.L1,
        #             alpha=np.pi
        #         ),

        #         # Joint 3: Wrist pitch
        #         rtb.RevoluteDH(
        #             d=0,
        #             a=self.L2,
        #             alpha=0
        #         ),

        #         # Joint 4: Wrist roll
        #         rtb.RevoluteDH(
        #             d=0,
        #             a=0,
        #             alpha=0
        #         ),

        #     ],

        #     name="ROT3U_5DOF"
        # )

        self.robot = rtb.DHRobot(
        [
            rtb.RevoluteDH(d=0, a=0,       alpha=np.pi / 2),               # base yaw
            rtb.RevoluteDH(d=0, a=self.L1, alpha=0),                       # shoulder pitch
            rtb.RevoluteDH(d=0, a=self.L2, alpha=0),                       # elbow pitch
            rtb.RevoluteDH(d=0, a=0,       alpha=np.pi / 2, offset=np.pi / 2),  # wrist pitch
            rtb.RevoluteDH(d=0, a=0,       alpha=0),                       # wrist roll
        ],
            name="ROT3U_5DOF",
        )

        # -----------------------------------------
        # Define base transformation
        # -----------------------------------------

        # Robot base is elevated above world origin.
        self.robot.base = SE3.Trans(
            0,
            0,
            self.base_height
        )

        # -----------------------------------------
        # Define camera/tool transformation
        # -----------------------------------------

        # Camera optical frame (x right, y down, z forward), so jacobe() is in
        # the frame the laptop's IBVS velocity uses. The optical axis is the
        # last DH frame's +z, offset along it. The camera is turned +90 deg
        # about that axis: image right = DH +y (from the +vy jog test, where
        # the base turned the camera right), image down = DH -x.
        self.robot.tool = SE3.Trans(
            0,
            0,
            self.camera_offset
        ) * SE3.Rz(np.pi / 2)

    def forward_kinematics(self, q):

        """
        Calculate base-to-camera transformation.

        Args:
            q: Joint angles [q0, q1, q2, q3, q4].

        Returns:
            T_0C: 4x4 homogeneous transformation matrix.
        """

        q = np.asarray(q, dtype=float)

        if q.shape != (5,):
            raise ValueError("Expected 5 joint angles.")

        # Robotics Toolbox forward kinematics
        T = self.robot.fkine(q)

        return T.A

    def get_camera_position(self, q):

        """
        Return camera position in the base frame.

        Returns:
            Position [x, y, z] in meters.
        """

        T = self.forward_kinematics(q)

        return T[:3, 3]

    def get_camera_orientation(self, q):

        """
        Return camera orientation relative to base.

        Returns:
            3x3 rotation matrix.
        """

        T = self.forward_kinematics(q)

        return T[:3, :3]

    def get_camera_pose(self, q):

        """
        Return complete camera pose.

        Returns:
            Position and orientation as a 4x4 matrix.
        """

        return self.forward_kinematics(q)

    def get_jacobian(self, q):

        """
        Calculate the 6x5 camera Jacobian.

        Maps joint velocities to camera velocity:

            V_camera = J_camera @ q_dot

        Jacobian is expressed in camera coordinates.

        Velocity ordering:
            [vx, vy, vz, wx, wy, wz]

        Returns:
            Jc: 6x5 Jacobian.
        """

        q = np.asarray(q, dtype=float)

        if q.shape != (5,):
            raise ValueError("Expected 5 joint angles.")

        # Jacobian expressed in end-effector coordinates.
        # The robot.tool transform includes the camera offset.
        Jc = self.robot.jacobe(q)

        return Jc

    @staticmethod
    def get_pseudo_inverse_jacobian(J, damping=0.01):

        """
        Calculate the damped pseudoinverse of the Jacobian.

        Args:
            J: 6x5 camera Jacobian.
            damping: Damping coefficient.

        Returns:
            J_pinv: 5x6 damped pseudoinverse.
        """

        J = np.asarray(J, dtype=float)

        if J.shape != (6, 5):
            raise ValueError("Expected a 6x5 Jacobian.")

        if damping < 0:
            raise ValueError("Damping must be nonnegative.")

        # Ordinary Moore-Penrose pseudoinverse
        if damping == 0:
            return np.linalg.pinv(J)

        # Damped least-squares pseudoinverse:
        #
        # J_pinv = J.T @ inv(J @ J.T + lambda^2 I)

        I = np.eye(6)

        J_pinv = (
            J.T
            @ np.linalg.solve(
                J @ J.T + damping**2 * I,
                I
            )
        )

        return J_pinv

    def camera_velocity_to_joint_velocity(
        self,
        camera_velocity,
        q,
        damping=0.01
    ):

        """
        Convert desired camera velocity into joint velocities.

        Args:
            camera_velocity:
                [vx, vy, vz, wx, wy, wz]

            q:
                Current joint angles in radians.

            damping:
                Damped least-squares coefficient.

        Returns:
            q_dot: Five joint velocities in rad/s.
        """

        camera_velocity = np.asarray(
            camera_velocity,
            dtype=float
        )

        if camera_velocity.shape != (6,):
            raise ValueError(
                "Camera velocity must contain 6 elements."
            )

        # Calculate camera Jacobian
        J = self.get_jacobian(q)

        # Calculate pseudoinverse
        J_pinv = self.get_pseudo_inverse_jacobian(
            J,
            damping
        )

        # Calculate joint velocities
        q_dot = J_pinv @ camera_velocity

        return q_dot

    @staticmethod
    def integrate_joint_positions(q, q_dot, dt):

        """
        Integrate joint velocities into new joint positions.

        q_next = q + q_dot * dt

        Args:
            q: Current joint positions (rad).
            q_dot: Joint velocities (rad/s).
            dt: Time step (seconds).

        Returns:
            q_next: Updated joint positions (rad).
        """

        q = np.asarray(q, dtype=float)
        q_dot = np.asarray(q_dot, dtype=float)

        return q + q_dot * dt

if __name__ == "__main__":

    robot = ArmKinematics(camera_offset=0.015)

    q_deg = [90, 90, 90, 90, 90]

    q = np.deg2rad(q_deg)

    T_0C = robot.forward_kinematics(q)

    print("\nBase-to-camera transformation:")
    print(T_0C)

    position = robot.get_camera_position(q)

    print("\nCamera position (meters):")
    print(position)

    orientation = robot.get_camera_orientation(q)

    print("\nCamera orientation:")
    print(orientation)

    Jc = robot.get_jacobian(q)

    print("\nCamera Jacobian:")
    print(Jc)

    print("Jacobian shape:", Jc.shape)

    J_pinv = robot.get_pseudo_inverse_jacobian(
        Jc,
        damping=0.01
    )

    print("\nJacobian pseudoinverse:")
    print(J_pinv)

    print("Pseudoinverse shape:", J_pinv.shape)

    V_camera = np.array([
        0.01,   # vx (m/s)
        0.00,   # vy (m/s)
        0.00,   # vz (m/s)
        0.00,   # wx (rad/s)
        0.00,   # wy (rad/s)
        0.00    # wz (rad/s)
    ])

    q_dot = robot.camera_velocity_to_joint_velocity(
        V_camera,
        q,
        damping=0.01
    )

    print("\nJoint velocity commands (rad/s):")
    print(q_dot)

    print("\nJoint velocity commands (deg/s):")
    print(np.rad2deg(q_dot))


    dt = 0.02  # 50 Hz control loop

    q_next = robot.integrate_joint_positions(
        q,
        q_dot,
        dt
    )

    print("\nUpdated joint positions (degrees):")
    print(np.rad2deg(q_next))