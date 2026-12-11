# ViT-VS System Architecture

The laptop vision pipeline, Raspberry Pi controller, and their TCP interface.
See [IBVS_MATH.md](IBVS_MATH.md) for the math and
[PHYSICAL_ARM.md](PHYSICAL_ARM.md) for hardware setup and commands.

## 1. Scope and integration boundary

The laptop vision pipeline produces one camera velocity per processed frame:

    v = [vx, vy, vz, wx, wy, wz]^T    (6, 1), m/s and rad/s

expressed in the camera optical frame (x right, y down, z forward) at the optical
center. The Raspberry Pi 5 receives that twist over TCP and drives a five-joint
arm through a PCA9685. Both sides are implemented in this repository. A dry run
uses the RealSense and prints commands locally.

| Laptop | Raspberry Pi |
|---|---|
| Image and depth acquisition | Camera-to-robot transform |
| DINOv2 features and matching | Forward kinematics and differential inverse kinematics |
| Coordinate transforms, depth association | Joint velocities and joint limits |
| Interaction matrix, IBVS control law | Motor commands, hardware safety |
| Velocity limits, EMA, optional deadband and goal check | Executing the initial rotation request and joint jogs |
| STOP / CONVERGED decisions | Holding position on STOP and timing out stale velocity commands |

Gazebo is the current demo target. The repository contains a world and a target
panel. Connecting a simulated RGB-D camera to the vision pipeline and applying
its velocity commands in Gazebo remain integration work.
[Gazebo world](../src/vitvs_arm/simulation/gazebo/worlds/ibvs_world.sdf)

## 2. Hardware and environment

- **Camera.** The RealSense D435i defaults to 640×480 BGR8 and z16 depth at
  30 fps. Depth is aligned to color. The wrapper reads the color intrinsics
  and depth scale from the active device. The pipeline uses the pinhole model
  without an undistortion step.
- **Laptop.** Python 3.11 or later. `select_device()` prefers CUDA, then MPS,
  then CPU.
- **Link.** The laptop defaults to `tinpi.local:5000`. The Pi defaults to
  listening on `0.0.0.0:5000`.

Main dependencies: PyTorch + torchvision (DINOv2 via `torch.hub`), OpenCV (display,
color conversion), pyrealsense2, and NumPy.

## 3. Modules

| Module | Contents |
|---|---|
| `camera/realsense.py` | `RealSenseCamera` (start/read/stop, context manager, 30-frame warm-up), `Frame` (color BGR, aligned `depth_frame`, `depth_m`, `frame_number`, `timestamp_ms`), `CameraIntrinsics`. `read()` raises `RuntimeError` on timeout. |
| `camera/depth.py` | `get_feature_depths`: depth in meters at the rounded feature pixels, 0 = invalid or out of bounds. |
| `vision/preprocessing.py` | `preprocess_image`: BGR -> RGB, 308x308 bicubic resize (aspect ratio not kept), ImageNet normalization -> (1, 3, 308, 308). |
| `vision/dinov2.py` | `load_model` (`dinov2_vits14`), `extract_features` (block 11, no final norm) -> (1, 484, 384), `apply_feature_binning` (beta = 1) -> (1, 484, 3456). |
| `vision/matching.py` | `match_features`: cosine similarity, exact mutual nearest neighbours, up to 24 random pairs; optional per-patch masks exclude patches (similarity -inf, non-finite pairs dropped). `match_orb_features` is a stub. |
| `vision/background_mask.py` | Classical HSV background mask: `HSVRange`, `PRESETS` (black, white, green, blue), `background_pixel_mask` (`cv2.inRange`), `patch_foreground_mask` (fraction of object pixels per patch on the squashed 22x22 grid > `fg_fraction`), `sample_hsv_range` (click sample: min/max per channel + margin H 10, S 40, V 40). Hue wrap (red) not handled. |
| `vision/geometry.py` | `patch2grid`, `grid2pixel` (+6.5 patch center), `resized2original` (half-pixel scaling, sizes as (W, H)), `pixel2normalized`. |
| `vision/init_rot_compensation.py` | `estimate_initial_rotation`: scores rot90 candidates; `ROTATION_ANGLES` = (0, 90, 180, -90), camera rotation about +z, positive = clockwise seen from behind. Optional masks: the current grid mask is rotated with each candidate. Still needs 24 mutual matches per candidate. |
| `vision/visualization.py` | Live view: `draw_matches`, `draw_panel` (velocity bars, status, object-patch counts), `shade_background_patches` (mask overlay), `JitterMeter` (velocity jitter for tuning alpha and gain). |
| `ibvs/interaction_matrix.py` | `compute_feature_error` (current - desired, interleaved), `interaction_matrix` (2N, 6), `filter_valid_depths` (0.3-1.0 m). |
| `ibvs/controller.py` | `validate_inputs`, `validate_interaction_matrix` (rank 6, condition <= 1000), `compute_camera_velocity` (v = -lambda L+ e), `limit_camera_velocity` (norm scaling), `velocity_stabilization` (EMA). All raise `ValueError` with a reason. |
| `pipeline.py` | `PipelineConfig`, `IBVSPipeline` (`set_desired`, `set_background`, `step`, `estimate_rotation`, `start_run`, `reset`), `StepResult`, `RotationEstimate`. |
| `comms/tcp_link.py` | TCP client and robot message builders. |
| `comms/dry_run_link.py` | Prints robot commands locally in dry-run mode. |
| `robot/tcp_server.py` | Raspberry Pi TCP server. |
| `robot/robot_controller.py` | Receives messages, runs the 50 Hz arm control loop, and handles joint jogs and wrist roll. |
| `robot/arm_kinematics.py` | Five-joint DH model, camera tool transform, and camera-frame Jacobian. |
| `robot/motor_controller.py` | Servo calibration, home pose, angle-to-PWM conversion, and PCA9685 output. |
| `simulation/gazebo/` | Gazebo world and target-panel assets. |
| `run.py` | Main program: camera, pipeline, link, window and keyboard state machine. |

## 4. Per-frame data flow (`IBVSPipeline.step`)

| Step | Function | Output |
|---|---|---|
| 0. Freshness | frame number must increase | else STOP "stale frame" (EMA kept) |
| 1. Features | `preprocess_image`, `extract_features`, `apply_feature_binning` | (1, 484, 3456) |
| 2. Matching | `match_features` against the cached desired features; with a background range, only object patches in both images (`patch_foreground_mask`) | M <= 24 index pairs |
| 3. Pixels | `patch2grid`, `grid2pixel`, `resized2original` | (M, 2) native px, both images |
| 4. Depth | `get_feature_depths` at the **current** pixels | (M,) m, float32 |
| 5. Normalize | `pixel2normalized` with the camera intrinsics | (M, 2) float64 |
| 6. Depth filter | `filter_valid_depths` (0.3-1.0 m, same mask on all three) | M' <= M features, need >= 3 |
| 7. Error and L | `compute_feature_error`, `interaction_matrix` | e (2M', 1), L (2M', 6) |
| 8. Control | `compute_camera_velocity` (rank and condition checks) | v_raw (6, 1) |
| 9. Limit | `limit_camera_velocity` (0.05 m/s, 0.2 rad/s, one common scale) | (6, 1) |
| 10. Patch error and optional goal check | Always compute median 2D match distance in patch units. With `--forgiving-margin`, require ≤ 1.5 patches for 5 valid measurements. | `patch_error` and optional CONVERGED with zero velocity |
| 11. EMA | `velocity_stabilization`, alpha 0.8 by default. The first valid velocity after reset initializes the smoother. | Smoothed velocity |
| 12. Optional deadband | Zero the outgoing twist when both smoothed speed norms are within their thresholds. Keep the EMA history. | `StepResult.v` |

Feature extraction and matching run on the selected model device. Native pixel
coordinates move to the CPU. Normalization and IBVS math run in float64.
`run.py` passes the result to the link as `OK`, `STOP`, or `CONVERGED`. A
deadbanded result remains `OK` with zero velocity.

The desired image goes through step 1 once in `set_desired`, which also stores its
size and resets the EMA and goal counter. It also keeps a copy of the image so that
`set_background` (a new HSV range, e.g. from a click sample) can recompute the
desired mask without recapturing. With no background range set (the default), no
masks are used and matching is unchanged.

## 5. Coordinate chain

    patch index i (0..483, row-major)
      -> grid (row, col) = (i // 22, i % 22)
      -> resized pixel (x, y) = (14 col + 6.5, 14 row + 6.5)       308x308
      -> native pixel  u = (x + 0.5) * W / 308 - 0.5 (same for v)   640x480
      -> normalized    x_n = (u - cx) / fx,  y_n = (v - cy) / fy
      -> with depth Z: camera point (x_n Z, y_n Z, Z)

Pixel centers sit at integer coordinates in every image, matching RealSense and
OpenCV. The resize is non-uniform (2.078 in x, 1.558 in y), so one patch covers
about 29.1 x 21.8 native pixels.

## 6. Program states (`run.py`)

    IDLE <----'t'----> TELEOP (joint jogs in TELEOP)
    IDLE/TELEOP --'d'--> capture desired image, stay in the current state
    IDLE/TELEOP --'s' with --no-rotation--> SERVO (requires a desired image)
    IDLE/TELEOP --'s'--> estimate rotation (requires a desired image)
                  angle 0          -> SERVO
                  angle != 0       -> send rotate request -> WAIT_ROTATE
                  estimate failed  -> STOP, stay in the current state
    WAIT_ROTATE --'c' (dry run) or rotate_done from the Pi (polled each frame)--> SERVO
    WAIT_ROTATE --no rotate_done within 30 s (TCP only)--> STOP, IDLE
    SERVO --CONVERGED (with --forgiving-margin)--> IDLE
    space on a normal frame --> send STOP, IDLE
    'q' or window closed on a normal frame --> close link, attempt final STOP
    IDLE/TELEOP --'b' then click (--bg-color only)--> new background range, same state
    any   --'m' (--bg-color only)--> toggle the mask overlay

In SERVO each processed frame produces one velocity message. Invalid vision
results send STOP and the loop resumes on the next valid frame. Camera read
errors take a separate recovery path in Section 8. The rotation margin
(best minus second-best candidate score) is shown with the rotate request.
[Keyboard controls](../README.md#running-with-the-realsense)

## 7. TCP message format

One JSON object per line, UTF-8, newline-terminated:

    laptop -> Pi  {"type": "vel", "seq": 812, "t": 1733.412, "status": "OK",
                   "v": [vx, vy, vz, wx, wy, wz], "reason": ""}
                  status: OK | STOP | CONVERGED; STOP and CONVERGED carry v = 0
    laptop -> Pi  {"type": "rotate", "seq": 813, "t": 1733.450, "angle_deg": 90}
    laptop -> Pi  {"type": "teleop", "seq": 814, "t": 1733.500, "joint": 0, "delta_deg": 2}
    Pi -> laptop  {"type": "rotate_done", "seq": 813}

`t` is the laptop wall-clock time. The Pi accepts increasing sequence numbers
and echoes the rotation request's sequence number in `rotate_done`. Joint
indices 0–4 refer to base, shoulder, elbow, wrist pitch, and wrist roll.
Teleop jogs are accepted while IBVS and rotation are inactive. `DryRunLink`
prints commands locally.

## 8. Failure handling

| Situation | Behavior |
|---|---|
| Too few matches or valid depths, rank < 6, condition > 1000, non-finite values | `step` returns valid=False, v = 0, a reason; EMA and goal counter reset; STOP sent; loop continues |
| Stale frame (frame number does not increase) | STOP for that frame; keep the EMA and goal counter |
| Camera read error | Send STOP if outside IDLE, return to IDLE, and retry. Only `q` is handled on that error iteration. |
| Rotation estimate fails (no candidate with at least 24 mutual matches) | Send STOP and keep the state from which the run was started |
| No rotate_done within 30 s (Pi link) | STOP, IDLE |
| Space | Send a software STOP when the normal keyboard handler runs |
| Active velocity control without a fresh accepted command for more than 0.3 s | Pi stops velocity updates and holds the last commanded position |
| q, window closed, Ctrl+C, or an error inside the protected camera session | Close the link and attempt a final STOP. A disconnected link can prevent delivery. |

STOP or CONVERGED received by the Pi clears active velocity control and cancels
any wrist-roll trajectory. The velocity watchdog does not cover that separate
roll trajectory. A roll request outside the servo limits is rejected without
`rotate_done`, so the laptop can time out waiting for it. The Pi retains its
last accepted sequence number across client connections, so a restarted laptop
can have commands rejected until the sequence advances past that value.

## 9. Tests

The scripts under `tests/` are hardware diagnostics run by hand.

| File | Checks |
|---|---|
| `tests/cam_test.py` | color and depth frames arrive |
| `tests/cam_intrinsic_test.py` | prints the color intrinsics |
| `tests/depth_test.py` | live depth overlay, distance at the image center |
| `tests/camera_velocity_jog_test.py` | Sends one camera-axis command at a time and measures image shift, scale, and roll. The verdict checks the expected component's sign and minimum magnitude. |

The jog diagnostic bypasses DINOv2 and IBVS. It uses ORB and RANSAC to compare
a frame before the jog with one after STOP and a settling delay. With image
shift measured rightward and downward and image roll positive clockwise,
these are the expected signs for positive commands:

| Positive jog | Expected image change |
|---|---|
| `vx` | Shift left |
| `vy` | Shift up |
| `vz` | Scale increases |
| `wx` | Shift down |
| `wy` | Shift left |
| `wz` | Roll counter-clockwise |

The five-joint arm can produce motion on other axes during a jog. Read the
full measured transform alongside the verdict.
[Jog setup and keys](PHYSICAL_ARM.md#other-ways-to-test)

`experiments/` includes hardware-free checks of feature error, depth filtering,
coordinate mapping, and velocity smoothing, plus CUDA and feature exploration.

## 10. Evaluation plan

For the simulation demo, compare image error and ground-truth camera pose error
once the simulation loop is connected. Per-frame CSV logging and an ORB servoing
baseline remain open. The separate jog diagnostic already uses ORB to measure
image motion. On the physical setup, forward kinematics from commanded joint
positions estimates the commanded camera pose. Measuring actual pose error
requires feedback or an external measurement.

## 11. Open issues and risks

- No outlier rejection: a wrong match enters L and e directly.
- Depth from a single pixel per feature; holes and depth edges drop or corrupt features.
- Patch-level matching limits precision to about one patch; the 1.5-patch goal margin
  is forgiving for hand tests and likely needs tightening on the arm.
- The rotation estimate rotates the squashed 308x308 image, so +-90 deg candidates
  are scored on stretched content.
- Frame freshness is checked by frame number only.
- Velocity limits (0.05 m/s, 0.2 rad/s) are placeholders.
- The 6×5 arm Jacobian can only approximate an arbitrary six-component camera
  twist. See [the robot Jacobian in the math reference](IBVS_MATH.md#robot-jacobian).

## 12. References

- ViT-VS paper: https://arxiv.org/abs/2503.04545
- ViT-VS reference code: https://github.com/AlessandroScherl/ViT-VS (submodule, pinned 9ff58d8)
- DINOv2: https://github.com/facebookresearch/dinov2
- Intel RealSense SDK: https://github.com/realsenseai/librealsense
- Chaumette and Hutchinson, Visual Servo Control Part I: Basic Approaches, IEEE RAM 2006
