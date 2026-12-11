# ViT-VS System Architecture

How the laptop side of the project is put together: modules, the per-frame data
flow, the program states, the message format to the robot, and failure handling.
The math behind each step is in [IBVS_MATH.md](IBVS_MATH.md).

## 1. Scope and integration boundary

The vision side (Tin, this repository) runs on a Windows laptop with an RTX 4060 and
produces one camera velocity per frame:

    v = [vx, vy, vz, wx, wy, wz]^T    (6, 1), m/s and rad/s

expressed in the camera optical frame (x right, y down, z forward) at the optical
center. The robot side (Alex) runs on a Raspberry Pi 5 driving a 5-DOF hobby-servo arm
through a PCA9685, and is not in this repository.

| Vision and IBVS (this repo) | Robot kinematics and actuation (Alex) |
|---|---|
| Image and depth acquisition | Camera-to-robot transform |
| DINOv2 features and matching | Forward/inverse kinematics, Jacobian |
| Coordinate transforms, depth association | Joint velocities and joint limits |
| Interaction matrix, IBVS control law | Motor commands, hardware safety |
| Velocity limits, EMA, convergence check | Executing the initial rotation request |
| STOP / CONVERGED decisions | Stopping when messages stop arriving |

## 2. Hardware and environment

- **Camera:** Intel RealSense D435i, eye-in-hand. Color 640x480 BGR8 and depth z16
  at 30 fps, depth aligned to the color image. Color intrinsics (read from the camera
  at start): fx 612.37, fy 612.63, cx 320.70, cy 248.30 px; distortion all zero, so
  there is no undistortion step. Depth scale 0.001 m per count.
- **Laptop:** Windows, Python 3.11 venv, PyTorch with CUDA. `select_device()` also
  supports Apple MPS and CPU.
- **Link:** USB serial cable to the Pi (transport and format still to finalize).

Main dependencies: PyTorch + torchvision (DINOv2 via `torch.hub`), OpenCV (display,
color conversion), pyrealsense2, NumPy. pyserial will be needed for the serial link.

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
| `comms/serial_link.py` | Draft message format, `DryRunLink` (prints messages), `SerialLink` (stub until agreed with Alex). |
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
| 10. Goal check | median match offset in patches per axis <= 1.5 for 5 frames | CONVERGED -> v = 0 |
| 11. EMA | `velocity_stabilization`, alpha 0.8; first valid velocity passes through | `StepResult.v` |

Features run on the GPU; from step 3 on, points go to the CPU and the IBVS math runs
in float64 (tiny matrices, avoids backend linear-algebra gaps). `run.py` then sends
`StepResult` to the link: `OK` with v, `STOP` with zero v and a reason, or `CONVERGED`.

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

    IDLE --'d'--> IDLE (desired image captured)
    IDLE --'s'--> estimate rotation
                  angle 0          -> SERVO
                  angle != 0       -> send rotate request -> WAIT_ROTATE
                  estimate failed  -> STOP, IDLE
    WAIT_ROTATE --'c' (dry run) or rotate_done from the Pi (polled each frame)--> SERVO
    WAIT_ROTATE --no rotate_done within 30 s--> STOP, IDLE
    SERVO --CONVERGED--> IDLE
    any   --space--> STOP (always), IDLE
    any   --'q' or window closed--> STOP, exit
    IDLE/TELEOP --'b' then click (--bg-color only)--> new background range, same state
    any   --'m' (--bg-color only)--> toggle the mask overlay

In SERVO every frame sends one velocity message. A bad frame sends STOP but the loop
keeps running and resumes on the next good frame. The rotation margin (best minus
second-best candidate score) is shown with the rotate request.

## 7. Message format (draft, to agree with Alex)

One JSON object per line, UTF-8, newline-terminated:

    laptop -> Pi  {"type": "vel", "seq": 812, "t": 1733.412, "status": "OK",
                   "v": [vx, vy, vz, wx, wy, wz], "reason": ""}
                  status: OK | STOP | CONVERGED; STOP and CONVERGED carry v = 0
    laptop -> Pi  {"type": "rotate", "seq": 3, "t": ..., "angle_deg": 90}
    Pi -> laptop  {"type": "rotate_done", "seq": 3}

`t` is the laptop wall-clock time. Proposed rules for the Pi: stop if no message for
0.3 s, stop on STOP or CONVERGED, ignore lines that do not parse. `DryRunLink` prints
these lines; `SerialLink` is not implemented yet (needs a USB-TTL adapter to the Pi
UART or Pi USB-C gadget mode, since both ends are USB hosts).

## 8. Failure handling

| Situation | Behavior |
|---|---|
| Too few matches or valid depths, rank < 6, condition > 1000, non-finite values | `step` returns valid=False, v = 0, a reason; EMA and goal counter reset; STOP sent; loop continues |
| Stale frame (same frame number) | STOP for that frame, EMA and goal counter kept |
| Camera read error | STOP if moving, back to IDLE, keep retrying |
| Rotation estimate fails (no candidate with >= 24 mutual matches) | STOP, IDLE |
| No rotate_done within 30 s (Pi link) | STOP, IDLE |
| Space | STOP in every state |
| q, window closed, Ctrl+C, any exception | `finally` sends STOP and closes the link |

A zero velocity from a failure is never reported as convergence.

## 9. Tests

All tests are run by hand; only the interaction-matrix check uses synthetic data.

| File | Checks |
|---|---|
| `tests/cam_test.py` | color and depth frames arrive |
| `tests/cam_intrinsic_test.py` | prints the color intrinsics |
| `tests/depth_test.py` | live depth overlay, distance at the image center |
| `tests/interaction_matrix_test.py` | L against finite differences, error and row interleaving (no camera) |
| `tests/pipeline_live_test.py` | full pipeline with the camera moved by hand: matches, velocity arrows, jitter, AT GOAL |

`experiments/` holds earlier exploration scripts; they are kept for reference.

## 10. Evaluation plan

Final positioning error comes from the arm's forward kinematics: Alex records the
pose at the desired view and at convergence. Planned per-frame log (not yet written):
convergence time, number of valid matches, velocity jitter (`JitterMeter`), and
latency (`StepResult.latency_ms`). The ORB baseline (ORB 1000, brute-force Hamming
with cross-check, top 24, same controller) is planned if time allows.

## 11. Open issues and risks

- No outlier rejection: a wrong match enters L and e directly.
- Depth from a single pixel per feature; holes and depth edges drop or corrupt features.
- Patch-level matching limits precision to about one patch; the 1.5-patch goal margin
  is forgiving for hand tests and likely needs tightening on the arm.
- The rotation estimate rotates the squashed 308x308 image, so +-90 deg candidates
  are scored on stretched content.
- Frame freshness is checked by frame number only.
- Velocity limits (0.05 m/s, 0.2 rad/s) are placeholders.
- Whether the 5-DOF arm can follow all 6 velocity components is for the robot side
  to handle.

## 12. References

- ViT-VS paper: https://arxiv.org/abs/2503.04545
- ViT-VS reference code: https://github.com/AlessandroScherl/ViT-VS (submodule, pinned 9ff58d8)
- DINOv2: https://github.com/facebookresearch/dinov2
- Intel RealSense SDK: https://github.com/realsenseai/librealsense
- Chaumette and Hutchinson, Visual Servo Control Part I: Basic Approaches, IEEE RAM 2006
