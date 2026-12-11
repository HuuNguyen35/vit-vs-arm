# Physical arm and Raspberry Pi handoff

The project started with a RealSense camera mounted on a five-joint ROT3U arm.
We implemented the path from the laptop's ViT-VS pipeline to the Raspberry Pi
and the servos. We're moving the demonstration to simulation because the
physical arm's motion was too inconsistent for the demo. This guide records
the setup and where to pick up the hardware work.

## Progress to date

| Milestone | What landed |
|---|---|
| Arm model and motor driver | `8dce27a` added five-joint kinematics and PCA9685 control. `2507465` records a motor-driver fix tested on the arm. |
| Laptop-to-Pi connection | `0904162` and `6c367e9` added the TCP client and server. Follow-up integration connected the vision loop to the Pi controller. `05903b3` added laptop teleop. |
| Camera-to-joint calibration | `90037b7` added the single-axis camera jog test. `a82ae61` corrected the modeled camera roll offset and calibrated the servo directions and zero offsets using jog observations and home-pose measurements. |
| Current runner | `2017e52` made TCP the sole live transport, preserved local dry-run logging, removed stop-and-settle from the main runner, and made the patch-based goal stop opt-in. |

The repo records the jog observation that motivated the camera-frame
correction. It does not contain a full set of post-calibration axis
measurements or a repeatable end-to-end physical convergence result.

## Hardware and network setup

- **Laptop** runs RealSense capture, DINOv2, and IBVS. Plug the D435i into the
  laptop and use the laptop Python environment from the project README.
  [Laptop setup](../README.md#setup-windows-python-311)
- **Raspberry Pi 5** runs the robot controller. The Pi talks to a PCA9685 over
  I²C at address `0x40` by default. Channels `0–4` drive the base, shoulder,
  elbow, wrist pitch, and wrist roll in that order. Confirm the channel mapping
  and servo power setup before starting the controller. Enable I²C through
  `sudo raspi-config` under **Interface Options → I2C** if needed.
  [Motor setup](../src/vitvs_arm/robot/motor_controller.py#L41) · [Raspberry Pi I²C setup](https://www.raspberrypi.com/documentation/computers/configuration.html#enable-or-disable-i2c)
- **Network** connects the two devices over Wi-Fi or Ethernet. The Pi listens
  on TCP port `5000` by default. The laptop connects to `tinpi.local` by default
  or to the Pi's LAN IP when that name does not resolve.
  [Pi listener](../src/vitvs_arm/robot/tcp_server.py#L10) · [Laptop flags](../src/vitvs_arm/run.py#L39)

On the Pi, create a Python 3.11+ virtual environment from the repo root and
install the controller dependencies. This is the Pi subset of the repo's
requirements. The camera and DINOv2 environment belongs on the laptop.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.4.6 roboticstoolbox-python==1.5.0 spatialmath-python==1.1.15 adafruit-blinka adafruit-circuitpython-pca9685
```

## Start the Pi, then the laptop

**Both Pi run modes command the arm to its home pose at startup.** Clear the
arm's range of motion before launching either one. Run one Pi controller
process at a time.

1. **On the Pi**, start the TCP controller from the repo root with the Pi
   virtual environment active. Wait for the listening message. The Pi's
   `--host 0.0.0.0` binds to its local interfaces.

   ```bash
   python src/vitvs_arm/robot/robot_controller.py --host 0.0.0.0 --tcp-port 5000
   ```

2. **On the laptop**, run from the repo root with the laptop virtual
   environment active. The laptop's `--host` names the Pi. Set the same TCP
   port on both devices.

   ```bash
   python -m vitvs_arm.run --host tinpi.local --tcp-port 5000 --no-rotation
   ```

3. In the laptop window, use `t` to jog joints and position the camera. Press
   `d` to capture the desired image, jog to a nearby starting pose, then
   press `s` to start servoing. A first run with `--no-rotation` tests the
   continuous servo loop without a separate wrist-roll request. Space requests
   a software stop and returns to idle. `q` quits and attempts a final
   `STOP`. To enable automatic stopping from image error, add
   `--forgiving-margin`. It checks for a median error within **1.5 patches
   for 5 consecutive valid measurements**.

### Other ways to test

| Run on | Command | What it tests |
|---|---|---|
| Pi | `python src/vitvs_arm/robot/robot_controller.py --teleop --step 2` | Standalone terminal control of the servos, without a laptop connection. |
| Laptop | `python -m vitvs_arm.run --dry-run --no-rotation` | RealSense and vision pipeline with print-only commands. Add `--quiet` to hide routine valid velocity messages. |
| Laptop, with Pi TCP controller running | `python tests/camera_velocity_jog_test.py --host tinpi.local --tcp-port 5000` | Sends one camera-axis command at a time and measures image shift, scale, and roll. The verdict checks the expected component's direction and minimum magnitude. Inspect the other measurements for coupled motion. |

In laptop teleop, positive joints are `1 2 3 4 5` and negative joints are
`w e r y u`. Use `[` and `]` to halve or double the jog step. Standalone Pi
teleop uses `1 2 3 4 5` and `q w e r t`. The camera-axis jog test uses
`1–6` for positive directions and `! @ # $ % ^` for negative directions.
[Laptop keys](../src/vitvs_arm/run.py#L31) · [Pi keys](../src/vitvs_arm/robot/robot_controller.py#L604) · [Jog test](../tests/camera_velocity_jog_test.py)

## Code path from camera image to servos

| Where | Functions to read | What they do |
|---|---|---|
| [Laptop runner](../src/vitvs_arm/run.py#L191) | `main()`, `start_servo()` | Opens the camera and TCP link, captures the desired image, sends velocity commands, and manages teleop and optional rotation. |
| [Vision pipeline](../src/vitvs_arm/pipeline.py#L251) | `set_desired()`, `step()`, `compute_velocity()` | Matches DINOv2 features, samples aligned depth, and computes the six-component camera velocity. |
| [TCP client](../src/vitvs_arm/comms/tcp_link.py#L81) | `send_velocity()`, `send_stop()`, `send_teleop()`, `send_rotate()`, `poll_rotate_done()` | Sends newline-delimited JSON and waits for the matching rotation acknowledgment when requested. |
| [TCP server](../src/vitvs_arm/robot/tcp_server.py#L78) | `read_messages()`, `send_rotate_done()` | Accepts a laptop client, parses incoming messages, and sends the Pi's reply. |
| [Pi controller](../src/vitvs_arm/robot/robot_controller.py#L144) | `handle_message()`, `_handle_velocity()`, `_handle_teleop()`, `_handle_rotation()`, `update_rotation()` | Validates and dispatches messages, jogs joints or starts a wrist-roll trajectory, and stops motion on `STOP` or `CONVERGED`. |
| [Joint control loop](../src/vitvs_arm/robot/robot_controller.py#L449) | `camera_velocity_to_joint_velocity()`, `update_robot()` | Uses damped least squares with a **6×5** camera Jacobian, limits joint speed, integrates joint targets, and clamps servo positions. The loop targets **50 Hz**. |
| [Arm model](../src/vitvs_arm/robot/arm_kinematics.py#L109) | `forward_kinematics()`, `get_jacobian()` | Models the five joints and the camera tool transform. The modeled mount uses a **15 mm** offset and a **+90°** rotation about the optical axis to align axes with the physical camera. |
| [Motor driver](../src/vitvs_arm/robot/motor_controller.py#L104) | `home()`, `servo_to_joint_angles()`, `joint_to_servo_angles()`, `set_joint_angles()`, `set_servo_angle()` | Applies direction and offset calibration, converts joint radians to servo degrees and PWM, and writes targets to the PCA9685. |

Velocity messages carry `[vx, vy, vz, wx, wy, wz]` in the optical frame
(right, down, forward), in m/s and rad/s. The Pi can approximate the requested
motion, but five joints cannot realize all six velocity components
independently. The Pi tracks commanded angles, so forward kinematics can
estimate the pose implied by the commands without measuring the actual pose.

## Where to pick up

1. **Recheck the arm from teleop.** Verify home, individual joint directions,
   and physical travel. If the mount or arm geometry changed, update the
   camera transform and calibration. Check the assumed home against the
   actual arm before applying the saved home targets.
2. **Repeat the camera-axis jogs.** Test both directions where reachable.
   Record the starting pose and the measured image shift, scale, and roll.
   Use the jog results to distinguish a sign error from expected coupled
   motion or a joint hitting its travel limit.
3. **Retest the TCP control loop.** Verify Space sends `STOP` and that stopping
   velocity commands causes the Pi to hold after **0.3 s**. A lost connection
   can prevent the laptop's final `STOP` from arriving. The velocity watchdog
   does not supervise an active wrist-roll trajectory. The Pi also retains
   its last accepted sequence number across connections, so a restarted
   laptop client can have new commands rejected. Check both cases before
   relying on reconnects or rotation for a demo.
4. **Try a short closed-loop run.** Use a textured target within the configured
   **0.3–1.0 m** depth range. Start near the desired pose with rotation
   disabled. Record patch error, accepted velocity, joint limits reached,
   and whether the motion repeats from the same start. Validate the separate
   roll handshake after the continuous loop behaves consistently.

[Pi sequence handling](../src/vitvs_arm/robot/robot_controller.py#L144) · [Velocity watchdog](../src/vitvs_arm/robot/robot_controller.py#L489) · [Pipeline defaults](../src/vitvs_arm/pipeline.py#L33)
