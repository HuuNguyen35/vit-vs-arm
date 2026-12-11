# vit-vs-arm

EE 5271 Robot Vision project: a reproduction of **ViT-VS** (Scherl et al., IROS 2025,
[arXiv 2503.04545](https://arxiv.org/abs/2503.04545)) on a physical arm. Pretrained
DINOv2 ViT-S/14 features are matched between a desired image and the live camera
image, and classical image-based visual servoing (IBVS) turns the matches into a
camera velocity that drives the camera back to the desired view.

**Team:** Tin (vision and IBVS, this repository), Alex (robot side: 5-DOF hobby-servo
arm driven through a PCA9685 on a Raspberry Pi 5).

## How it works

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
7. The laptop sends the camera velocity `[vx, vy, vz, wx, wy, wz]` (m/s, rad/s, camera
   optical frame: x right, y down, z forward) to the Pi. The vision side always
   outputs the full 6D velocity; mapping it to joint commands is Alex's side.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (modules, data flow, program
states, message format) and [docs/IBVS_MATH.md](docs/IBVS_MATH.md) (the math).

## Repository layout

```
vit-vs-arm/
├── src/vitvs_arm/
│   ├── camera/          realsense.py (camera wrapper), depth.py (depth at feature pixels)
│   ├── vision/          preprocessing, dinov2, matching, geometry,
│   │                    init_rot_compensation, visualization
│   ├── ibvs/            interaction_matrix.py, controller.py
│   ├── comms/           serial_link.py (message format, dry-run link, serial stub)
│   ├── pipeline.py      IBVSPipeline: desired image + frame -> camera velocity
│   └── run.py           main program (keyboard-driven)
├── tests/               hand-held camera tests + numeric interaction-matrix check
├── experiments/         older exploration scripts (learning_test.py is a scratchpad)
├── docs/                ARCHITECTURE.md, IBVS_MATH.md
├── data/                ignored, except the sample desired.png / current.png
├── third_party/ViT-VS   reference code submodule (pinned 9ff58d8, not initialized,
│                        not imported; `git submodule update --init` to read it)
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
macOS). The RealSense camera must be plugged in for everything except the
interaction-matrix test. DINOv2 is downloaded by `torch.hub` on first use.

## Running

Main program. `--dry-run` prints the messages instead of sending them; the serial
link to the Pi is not implemented yet.

```powershell
.venv\Scripts\python.exe -m vitvs_arm.run --dry-run [--no-rotation] [--quiet] [--alpha 0.8] [--gain 0.03] [--goal-patches 1.5] [--goal-frames 5]
```

Stop-and-settle mode (`--settle`) measures only while the arm is still. Each cycle
takes one image, holds its velocity for `--move-time` s, sends STOP, then waits until
consecutive frames stop changing (`--settle-min`, `--still-thresh`, `--still-frames`,
`--settle-timeout`). The gain becomes `--step-fraction / --move-time`, and
`--goal-frames` counts cycles. The panel shows the live frame difference for tuning
the threshold. It needs a static scene; see `--help` for all units and defaults.

```powershell
.venv\Scripts\python.exe -m vitvs_arm.run --dry-run --settle [--move-time 0.5] [--step-fraction 0.3] [--still-thresh 2.0]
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
.venv\Scripts\python.exe -m vitvs_arm.run --dry-run --bg-color black [--fg-fraction 0.5]
```

| Key | Action |
|---|---|
| `d` | capture the desired image (idle only) |
| `s` | start: rotation estimate, rotate request, then the IBVS loop |
| `c` | dry run: confirm the rotation was done by hand |
| `b`, then left-click | with `--bg-color`: sample the background color in the right image (idle/teleop) |
| `m` | with `--bg-color`: toggle the tint on patches excluded from matching |
| space | emergency stop: always sends STOP, back to idle |
| `q` or closing the window | quit (sends STOP) |

Each frame while servoing sends one message: `OK` (velocity to execute), `STOP` (bad
frame: zero velocity, the loop keeps running) or `CONVERGED` (zero velocity, back to idle).

Tests (no robot involved; you move the camera by hand):

```powershell
.venv\Scripts\python.exe tests\pipeline_live_test.py      # live view: matches, velocity, jitter
.venv\Scripts\python.exe tests\interaction_matrix_test.py # numeric check, no camera needed
.venv\Scripts\python.exe tests\cam_test.py                # camera smoke test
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
| Converged | median match offset <= 1.5 patches per axis for 5 frames | 1 patch = 29.1 x 21.8 px |

## Deviations from the reference code

The reference implementation (AlessandroScherl/ViT-VS @ 9ff58d8) runs in simulation.
Differences, also listed at the top of `pipeline.py`:

- Patch centers mapped with exact half-pixel scaling (ref: `idx*14+7`).
- Normalized coordinates use the calibrated intrinsics (ref: image center).
- Features with missing or out-of-range depth are dropped (ref: depth set to 100 m).
- Velocity limited by linear and angular norm with one common scale (ref: per-component clip).
- Rank and condition checks on L; any failure gives zero velocity and resets the EMA.
- Convergence judged from the image (median match offset in patches), since there is
  no ground-truth pose (ref: pose error in simulation).
- Initial rotation scored on digitally rotated images with all mutual matches
  (ref: moves the simulated camera to each candidate, 48 pairs).

## Status (2026-12-07)

Done and hand-tested with the camera: camera module, DINOv2 features, matching,
rotation estimate, IBVS controller with limits and EMA, pipeline, dry-run program.

Not done yet:
- Serial link to the Pi (`SerialLink` raises `NotImplementedError`; format is a draft
  to agree with Alex).
- Per-frame CSV log for evaluation (convergence time, velocity stability, latency).
- Gain, limit and goal-margin tuning on the arm. Final positioning error will come from
  the arm's forward kinematics (pose at the desired view vs. at convergence).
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
