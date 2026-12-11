# vit-vs-arm

EE 5271 Robot Vision project reproducing **ViT-VS** (Scherl et al., IROS 2025).
Pretrained DINOv2 ViT-S/14 features are matched between a desired image and the live camera
image, and classical image-based visual servoing (IBVS) turns the matches into a
camera velocity that drives the camera back to the desired view.

**Team:** Tin (vision and IBVS, this repository), Alex (robot side: 5-DOF hobby-servo
arm driven through a PCA9685 on a Raspberry Pi 5). [ViT-VS paper](https://arxiv.org/abs/2503.04545)

## Current direction — simulation

We originally built this for a physical five-joint arm. The arm's motion was
too inconsistent for the live demonstration we wanted, so we're moving the
ViT-VS demonstration to Gazebo. The goal is to show that visual servoing reduces
image error and brings a simulated camera back to the desired view.

The Gazebo scene includes a ground plane and target panel. A closed-loop demo
still needs a simulated RGB-D camera feeding the vision pipeline and a controller
that applies the pipeline's velocity commands in Gazebo. The target material
references `data/chill_guy.png`, which is ignored by Git and must be supplied
locally or replaced. [Gazebo world](src/vitvs_arm/simulation/gazebo/worlds/ibvs_world.sdf)

The physical-arm integration is available for anyone who wants to continue it.
The handoff covers the TCP connection, the commands to run on each device, the
camera-to-joint mapping, and what to verify before trying closed-loop motion.
[Physical arm and Raspberry Pi handoff](docs/PHYSICAL_ARM.md)

## How the pipeline works

1. A RealSense D435i (640x480 color + depth aligned to color, 30 fps) is read by the
   laptop (RTX 4060, CUDA).
2. The desired image is captured once and encoded with DINOv2 (block-11 patch tokens,
   22x22 grid at 308x308 input, 3x3 feature binning -> 3456-d per patch).
3. Each frame, the current image is encoded the same way. Patches are matched by
   mutual nearest neighbours (cosine similarity) and up to 24 pairs are drawn at random.
4. Before servoing, an initial rotation estimate scores four digital rotations
   (0, 90, 180, -90 deg) of the current image and asks the arm to roll the camera.
5. Patch centers are mapped back to 640x480 pixels, normalized with the camera
   intrinsics, and paired with the depth at each current point (0.3-1.0 m kept).
6. IBVS: v = -lambda L+ e, with rank and condition checks, a norm-based velocity
   limit and an exponential moving average (EMA).
7. The pipeline outputs the camera velocity `[vx, vy, vz, wx, wy, wz]` in m/s
   and rad/s. With the physical setup, the laptop sends it over TCP to the Pi,
   which maps it to five joint velocities.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (modules, data flow, program
states, message format) and [docs/IBVS_MATH.md](docs/IBVS_MATH.md) (the math).

## Repository layout

```
vit-vs-arm/
├── src/vitvs_arm/
│   ├── camera/          realsense.py (camera wrapper), depth.py (depth at feature pixels)
│   ├── vision/          preprocessing, dinov2, matching, geometry,
│   │                    init_rot_compensation, background_mask, visualization
│   ├── ibvs/            interaction_matrix.py, controller.py
│   ├── comms/           TCP client and dry-run logging
│   ├── robot/           Pi TCP server, arm kinematics, and servo control
│   ├── simulation/      Gazebo scene and target assets
│   ├── pipeline.py      IBVSPipeline: desired image + frame -> camera velocity
│   └── run.py           main program (keyboard-driven)
├── tests/               camera checks and a camera-velocity jog diagnostic
├── experiments/         older exploration scripts (learning_test.py is a scratchpad)
├── docs/                architecture, IBVS math, and physical-arm handoff
├── data/                ignored, except the sample desired.png / current.png
├── third_party/ViT-VS   reference code submodule (pinned 9ff58d8)
└── configs/ scripts/ notebooks/   empty placeholders
```

## Setup (Windows, Python 3.11)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe experiments\cuda_smoke_test.py
```

`requirements.txt` pulls the CUDA build of PyTorch on Windows (and the MPS build on
macOS). The live camera commands below require a RealSense, including dry run.
DINOv2 is downloaded by `torch.hub` on first use.

## Running with the RealSense

Use `--dry-run` to print robot commands locally while running the camera and
vision pipeline. For a live TCP run, start the controller on the Pi first.
[Pi setup and startup commands](docs/PHYSICAL_ARM.md#start-the-pi-then-the-laptop)

```powershell
.venv\Scripts\python.exe -m vitvs_arm.run --host tinpi.local --tcp-port 5000
.venv\Scripts\python.exe -m vitvs_arm.run --dry-run
```

By default, continuous visual servoing runs with the patch-based goal check
disabled. Add `--forgiving-margin` to stop automatically when median
matched-feature error is at most 1.5 patches for 5 consecutive valid
measurements.

```powershell
.venv\Scripts\python.exe -m vitvs_arm.run --dry-run --forgiving-margin
```

Background mask (`--bg-color black|white|green|blue`, off by default) is for a plain,
single-color background. A classical HSV threshold marks background pixels. A DINOv2
patch may be matched only if more than `--fg-fraction` (0.5) of its pixels are not
background. Background patches are excluded before mutual nearest-neighbour matching
in both the main loop and the rotation estimate, so all matches come from the object.
The color tag sets a starting HSV range. Press `b` and click the background in the
right image to replace it with a sampled range, and press `m` to see which patches are
excluded. The servo panel shows the object-patch counts (desired/current).

```powershell
.venv\Scripts\python.exe -m vitvs_arm.run --dry-run --bg-color black --fg-fraction 0.5
```

| Key | Action |
|---|---|
| `d` | capture the desired image (idle or teleop) |
| `s` | start: rotation estimate, rotate request, then the IBVS loop |
| `c` | dry run: confirm the rotation was done by hand |
| `t` | enter or exit manual joint control |
| `b`, then left-click | with `--bg-color`: sample the background color in the right image (idle/teleop) |
| `m` | with `--bg-color`: toggle the tint on patches excluded from matching |
| space | request a software stop and return to idle |
| `q` or closing the window | quit and attempt a final STOP |

Each frame while servoing sends one message: `OK` (velocity to execute), `STOP` (bad
frame: zero velocity, the loop keeps running) or `CONVERGED` (with `--forgiving-margin`, zero velocity and back to idle).

Camera checks you can run without the arm:

```powershell
.venv\Scripts\python.exe tests\cam_test.py
.venv\Scripts\python.exe tests\cam_intrinsic_test.py
.venv\Scripts\python.exe tests\depth_test.py
```

## Parameters

Set in `PipelineConfig` (`src/vitvs_arm/pipeline.py`).

| Parameter | Value | Note |
|---|---|---|
| DINOv2 | ViT-S/14, 308x308, block 11, binning beta = 1 | paper defaults |
| Gain lambda | 0.03 | paper value, `--gain` |
| EMA alpha | 0.8 (weight of the newest velocity) | paper value, `--alpha` |
| Velocity limits | 0.05 m/s, 0.2 rad/s (norms) | placeholders, to tune on the arm |
| Valid depth | 0.3-1.0 m | |
| Matches | up to 24, at least 3 with valid depth | `seed` makes the choice repeatable |
| Interaction matrix | rank 6, condition <= 1000 | else STOP |
| Optional goal check | median 2D match distance <= 1.5 patches for 5 valid measurements | `--forgiving-margin`; 1 patch = 29.1 x 21.8 px |

## Deviations from the reference code

The reference implementation (AlessandroScherl/ViT-VS @ 9ff58d8) runs in simulation.
Differences, also listed at the top of `pipeline.py`:

- Patch centers mapped with exact half-pixel scaling (ref: `idx*14+7`).
- Normalized coordinates use the calibrated intrinsics (ref: image center).
- Features with missing or out-of-range depth are dropped (ref: depth set to 100 m).
- Velocity limited by linear and angular norm with one common scale (ref: per-component clip).
- Rank and condition checks on L; any failure gives zero velocity and resets the EMA.
- The optional goal check uses image error in patch units. The reference uses
  ground-truth pose error in simulation.
- Initial rotation scored on digitally rotated images with all mutual matches
  (ref: moves the simulated camera to each candidate, 48 pairs).

## Evaluation work remaining

- Connect simulated RGB-D frames and camera motion to the existing vision pipeline.
- Per-frame CSV log for evaluation (convergence time, velocity stability, latency).
- Compare image error and camera pose error in simulation. If physical-arm work
  resumes, the handoff describes which checks to repeat before tuning on hardware.
- ORB baseline (`match_orb_features` is a stub).

Known limitations:
- No outlier rejection of wrong matches.
- Depth is read at a single pixel per feature, so a depth hole drops the feature.
- The rotation estimate rotates the already-squashed 308x308 image, so the +-90 deg
  candidates are scored on stretched content.
- Frame freshness is checked by frame number only.

## References

- Scherl et al., ViT-VS (IROS 2025): https://arxiv.org/abs/2503.04545
- Reference code: https://github.com/AlessandroScherl/ViT-VS
- DINOv2: https://github.com/facebookresearch/dinov2
- Chaumette and Hutchinson, Visual Servo Control Part I, IEEE RAM 2006.
