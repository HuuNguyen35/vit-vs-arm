
# ViT-VS System Architecture

## 1. Project Overview

This project aims to reproduce the core functionality of
ViT-VS (Vision Transformer Visual Servoing) using pretrained
DINOv2 features and Image-Based Visual Servoing (IBVS).

The system uses an Intel RealSense D435i mounted on a robotic
arm to observe a target and generate camera velocity commands
that reduce the visual difference between the current image
and a desired reference image.

The system does not require task-specific neural network
training or fine-tuning.

### Primary Objectives

- Establish a functional physical visual servoing system.
- Implement a classical ORB-based IBVS baseline.
- Implement DINOv2-based feature correspondence matching.
- Compare ORB and DINOv2 under consistent experimental
  conditions.
- Evaluate convergence, robustness, accuracy, and runtime.

### Initial Experimental Scope

- Fixed planar target.
- Controlled lighting conditions.
- Limited initial camera displacement.
- Reliable per-feature depth measurements.
- Conservative robot velocity limits.

Different-object generalization and significant environmental
perturbations are optional extensions.

---

## 2. Hardware Configuration

### Vision Hardware

- Intel RealSense D435i RGB-D camera.
- Eye-in-hand camera configuration.
- RGB image acquisition.
- Depth image acquisition.
- Factory camera calibration.

### Robot Hardware

- Servo-based robotic arm.
- Raspberry Pi 5.
- PCA9685 PWM servo controller.

The number of independently controllable motion joints must
be verified. The gripper does not count as an independent
camera-motion degree of freedom.

### Development Platforms

#### macOS

- Primary development environment.
- Apple Silicon.
- PyTorch MPS acceleration.
- Offline image processing.
- Mathematical validation and synthetic testing.

#### Windows

- NVIDIA RTX 4060.
- PyTorch CUDA acceleration.
- RealSense camera acquisition.
- Hardware-oriented testing.
- Runtime performance evaluation.

---

## 3. Software Dependencies

| Library | Purpose |
|---|---|
| PyTorch | Tensor operations, DINOv2 inference, linear algebra |
| Torchvision | Image preprocessing |
| OpenCV | Image processing, ORB, visualization |
| NumPy | Image arrays and CPU numerical operations |
| DINOv2 | Pretrained visual feature extraction |
| pyrealsense2 | RealSense RGB-D acquisition and calibration |
| Matplotlib | Diagnostic visualization |
| pytest | Automated unit testing |

Dependency versions should be recorded for reproducibility.

---

## 4. Repository Structure

    vit-vs-arm/
    ├── src/
    │   └── vitvs_arm/
    │       ├── __init__.py
    │       ├── camera/
    │       │   ├── __init__.py
    │       │   ├── realsense.py
    │       │   └── depth.py
    │       │
    │       ├── vision/
    │       │   ├── __init__.py
    │       │   ├── preprocessing.py
    │       │   ├── dinov2.py
    │       │   ├── matching.py
    │       │   ├── geometry.py
    │       │   └── visualization.py
    │       │
    │       ├── ibvs/
    │       │   ├── __init__.py
    │       │   ├── interaction_matrix.py
    │       │   └── controller.py
    │       │
    │       └── pipeline.py
    │
    ├── tests/
    ├── scripts/
    ├── data/
    ├── docs/
    │   ├── ARCHITECTURE.md
    │   ├── FUNCTION_REFERENCE.md
    │   ├── IBVS_MATH.md
    │   ├── PROJECT_STATUS.md
    │   └── TEST_RESULTS.md
    │
    ├── third_party/
    │   └── ViT-VS/
    ├── requirements.txt
    ├── pyproject.toml
    └── README.md

This structure describes the proposed organization.
It does not establish that every module has been implemented.

---

## 5. System Responsibilities

### Computer Vision and IBVS Subsystem (Tin)

Responsible for:

- RGB and depth image acquisition.
- Image preprocessing.
- Camera calibration retrieval.
- DINOv2 feature extraction.
- ORB feature extraction and matching.
- Cosine similarity.
- Forward and reverse correspondence matching.
- Correspondence filtering.
- Cyclical distance calculation.
- Spatially distributed feature selection.
- Initial rotation estimation.
- Patch-to-pixel coordinate transformations.
- Camera coordinate normalization.
- Per-feature depth association.
- Normalized spatial feature error.
- Interaction matrix construction.
- IBVS control law.
- Camera velocity calculation.
- Camera velocity stabilization.
- Camera command validation.
- Vision subsystem testing.

Final output:

    camera_velocity = [vx, vy, vz, wx, wy, wz]^T

### Robot Kinematics and Actuation Subsystem (Alex)

Responsible for:

- Robot forward kinematics.
- Robot inverse kinematics.
- Camera-to-robot coordinate transformations.
- Hand-eye calibration.
- Robot Jacobian construction.
- Joint velocity calculation.
- Joint position constraints.
- Joint velocity constraints.
- Physical initial rotation compensation.
- Servo motor commands.
- Hardware actuation.
- Robot safety and emergency stopping.

The integration boundary is the camera velocity vector,
not the image feature error.

---

## 6. Module Responsibilities

### camera/realsense.py

Manages communication with the RealSense D435i.

Responsibilities:

- Camera initialization.
- RGB stream configuration.
- Depth stream configuration.
- Frame acquisition.
- Camera intrinsics retrieval.
- Camera distortion information.
- RGB-depth alignment.
- Frame timestamps.
- Camera shutdown.

Output:

- Native RGB image.
- Aligned depth frame.
- Camera calibration.
- Frame metadata.

### camera/depth.py

Associates visual features with physical depth measurements.

Responsibilities:

- Per-feature depth lookup.
- Depth unit conversion where necessary.
- Invalid depth detection.
- Neighborhood depth estimation.
- Depth validity masks.

Output:

- Feature depths in meters.
- Boolean validity mask.

### vision/preprocessing.py

Prepares images for DINOv2 inference.

Responsibilities:

- BGR-to-RGB conversion.
- Image resizing.
- Tensor conversion.
- Floating-point conversion.
- ImageNet normalization.
- Batch dimension creation.
- Device transfer.
- Preservation of image geometry metadata.

### vision/dinov2.py

Manages pretrained vision transformer inference.

Responsibilities:

- DINOv2 model initialization.
- Feature extraction.
- Patch token retrieval.
- Intermediate layer extraction.
- Feature binning.

### vision/matching.py

Establishes feature correspondences between images.

Responsibilities:

- Cosine similarity.
- Forward matching.
- Reverse matching.
- Mutual consistency checking.
- Cyclical distance calculation.
- Correspondence filtering.
- Spatial feature selection.
- Initial rotation estimation.
- ORB baseline matching.

### vision/geometry.py

Manages image coordinate transformations.

Responsibilities:

- Flattened patch index conversion.
- Patch-grid coordinate conversion.
- Patch-center pixel calculation.
- Inverse image resizing.
- Lens distortion correction.
- Camera coordinate normalization.

### vision/visualization.py

Provides diagnostic visualization.

Responsibilities:

- PCA feature visualization.
- Patch-grid overlays.
- Correspondence visualization.
- Feature displacement visualization.

Visualization functions are not required in the real-time
control loop.

### ibvs/interaction_matrix.py

Constructs the mathematical relationship between image
feature motion and camera motion.

Responsibilities:

- Per-feature interaction matrix construction.
- Complete interaction matrix construction.
- Matrix rank evaluation.
- Numerical conditioning evaluation.
- Matrix validation.

### ibvs/controller.py

Converts visual feature measurements into camera velocities.

Responsibilities:

- Normalized spatial feature error.
- Moore-Penrose pseudoinverse.
- IBVS control law.
- Velocity stabilization.
- Velocity limiting.
- Command validity checking.
- Convergence evaluation.

### pipeline.py

Coordinates all subsystem modules.

Responsibilities:

- System initialization.
- Desired image preparation.
- Feature caching.
- Current image processing.
- Initial rotation estimation.
- IBVS iteration execution.
- Camera velocity generation.
- Convergence monitoring.
- Failure handling.
- Safe shutdown.

Pipeline orchestration should remain separate from the
underlying mathematical implementations.

---

## 7. DINOv2 Configuration

| Parameter | Initial Configuration |
|---|---|
| Model | DINOv2 ViT-S/14 |
| Model input resolution | 308 x 308 |
| Patch size | 14 x 14 |
| Patch grid | 22 x 22 |
| Number of patches | 484 |
| Raw embedding dimension | 384 |
| Batch size | 1 |
| Data type | float32 |
| Initial target match count | Up to 24 |

Alternative configuration:

| Parameter | Value |
|---|---|
| Model input resolution | 224 x 224 |
| Patch size | 14 x 14 |
| Patch grid | 16 x 16 |
| Number of patches | 256 |

Higher image resolutions provide finer patch localization
but increase computational cost.

Changing model resolution requires updating the patch grid
and image resize transformation.

It does not require changing the original camera intrinsics
unless the native camera stream configuration also changes.

---

## 8. System Initialization

The following operations are performed before the main
visual servoing loop:

    Select computing device
            |
            v
    Initialize RealSense camera
            |
            v
    Retrieve active camera calibration
            |
            v
    Load pretrained DINOv2 model
            |
            v
    Capture or load desired reference image
            |
            v
    Preserve desired image geometry
            |
            v
    Preprocess desired image
            |
            v
    Extract desired feature descriptors
            |
            v
    Cache desired descriptors
            |
            v
    Initialize controller and filter state

The DINOv2 model must not be reloaded during every iteration.

Desired feature descriptors should not be recomputed unless
the desired image, preprocessing, or model configuration
changes.

A desired image must have known camera geometry before it
can be used for calibrated physical IBVS.

---

## 9. Initial Rotation Compensation

Initial rotation compensation is performed before the
main IBVS control loop when enabled.

Candidate rotations from the ViT-VS paper:

- 0 degrees.
- 90 degrees.
- 180 degrees.
- -90 degrees.

Process:

1. Capture the current image.
2. Generate candidate rotated images.
3. Extract DINOv2 features for each candidate.
4. Match candidate features against desired features.
5. Evaluate mean correspondence similarity.
6. Identify the preferred rotation.
7. Check match support and rotation ambiguity.
8. Send the rotation request to Alex.
9. Alex verifies feasibility and executes the rotation.
10. Confirm motion completion.
11. Acquire a new current image.

Digital image rotation and physical camera rotation may
require different sign conventions.

The physical sign and reachable rotation range must be
verified before hardware execution.

---

## 10. Main Visual Servoing Pipeline

    Desired Image                  Current RGB Image
          |                               |
          v                               v
    Preprocessing                   Preprocessing
          |                               |
          v                               v
    Cached DINOv2                    DINOv2
    Descriptors                      Descriptors
          |                               |
          +---------------+---------------+
                          |
                          v
                  Cosine Similarity
                          |
                          v
                Forward-Reverse Matching
                          |
                          v
                 Correspondence Filtering
                          |
                          v
                  Spatial Feature Selection
                          |
                          v
                    Patch Coordinates
                          |
                          v
                  Resized Pixel Coordinates
                          |
                          v
                   Native Pixel Coordinates
                          |
                 +--------+--------+
                 |                 |
                 v                 v
           Normalized         Current Aligned
           Coordinates        Depth Association
                 |                 |
                 +--------+--------+
                          |
                          v
                    Validity Filtering
                          |
                +---------+---------+
                |                   |
                v                   v
           Feature Error       Interaction Matrix
                e                     L
                |                     |
                +---------+-----------+
                          |
                          v
                    IBVS Control Law
                          |
                          v
                 Raw Camera Velocity
                          |
                          v
                 Velocity Stabilization
                          |
                          v
                 Velocity Limiting
                          |
                          v
                 Command Validation
                          |
                          v
                 Camera Velocity (6, 1)
                          |
               =========================
                  Integration Boundary
               =========================
                          |
                          v
                 Robot Coordinate Transform
                          |
                          v
                    Robot Jacobian
                          |
                          v
                    Joint Velocities
                          |
                          v
                    Robot Actuation
                          |
                          v
                   Capture New Frame

The loop repeats until convergence, a stop request, or
an invalid operating condition occurs.

---

## 11. Coordinate Systems

The pipeline uses several different coordinate systems.

### Patch Index

    i

A flattened integer index into the DINOv2 patch grid.

### Patch Grid Coordinates

    (row, col)

Discrete spatial coordinates within the patch grid.

### Resized Pixel Coordinates

    (u', v')

Pixel coordinates in the DINOv2 input image.

### Native Pixel Coordinates

    (u, v)

Pixel coordinates in the original camera image.

### Normalized Image Coordinates

    (x, y)

Dimensionless coordinates describing the camera viewing ray.

### Camera Coordinates

    (Xc, Yc, Zc)

Physical 3D coordinates expressed in meters relative to
the camera optical center.

### Robot Coordinates

Physical coordinates expressed in the relevant robot frame.

Robot coordinate transformations are handled by Alex.

### Coordinate Transformation Chain

    Patch index
        |
        v
    Patch grid (row, col)
        |
        v
    Resized pixel coordinates (u', v')
        |
        v
    Native pixel coordinates (u, v)
        |
        +---------------------+
        |                     |
        v                     v
    Normalized coordinates   Aligned depth lookup
        (x, y)                     Z

The implementation uses the original camera intrinsics
after mapping model-space coordinates to native pixels.

Only selected feature points need to be transformed.

Desired and current images must retain their own original
dimensions and calibration metadata.

Floating-point coordinates must be preserved for geometry.
Integer conversion should only occur when required for
image or depth-array indexing.

---

## 12. RGB and Depth Alignment

The RGB and depth streams originate from different optical
systems within the RealSense D435i.

Identical image resolutions do not guarantee alignment.

Depth measurements must be registered to the RGB image
before using RGB feature coordinates for depth lookup.

The implementation must verify:

- Correct RGB-depth registration.
- Matching frame acquisition times.
- Actual depth units.
- Positive and finite depth measurements.
- Correct optical depth geometry.
- Depth consistency near object boundaries.

The depth required by the interaction matrix is axial depth
Z in meters, not Euclidean distance along the viewing ray.

Only current feature depths are required for the selected
current-depth interaction matrix approximation.

---

## 13. Tensor Interface

| Variable | Shape | Data Type / Units |
|---|---|---|
| Native RGB image | (H, W, 3) | uint8 |
| Model input | (1, 3, 308, 308) | float32 |
| Raw patch descriptors | (484, 384) | float |
| Similarity matrix | (484, 484) | float |
| Desired patch indices | (N,) | int64 |
| Current patch indices | (N,) | int64 |
| Correspondence scores | (N,) | float |
| Resized desired points | (N, 2) | pixels |
| Resized current points | (N, 2) | pixels |
| Native desired points | (N, 2) | pixels |
| Native current points | (N, 2) | pixels |
| Normalized desired points | (N, 2) | dimensionless |
| Normalized current points | (N, 2) | dimensionless |
| Current feature depths | (N,) | meters |
| Validity mask | (N,) | bool |
| Normalized feature error | (2N, 1) | dimensionless |
| Interaction matrix | (2N, 6) | mixed units |
| Camera velocity | (6, 1) | m/s, rad/s |

N represents the number of feature pairs surviving the
applicable filtering stage.

Every desired feature, current feature, depth measurement,
and correspondence index must remain consistently ordered.

A validity mask must be applied to all associated data.

---

## 14. Device Management

Supported development devices:

- CPU.
- CUDA.
- MPS.

General rules:

- Model and input tensors must use the same device.
- Tensor operations should remain on the selected device.
- Feature indices and Boolean masks should reside on the
  appropriate tensor device.
- Avoid unnecessary CPU-GPU transfers.
- Preserve floating-point data types during geometry.
- RealSense and OpenCV image buffers initially reside
  in CPU memory.
- Transfer data across the device boundary deliberately.
- Verify backend support for linear algebra operations.

Diagnostic visualization and hardware interfaces may require
CPU arrays.

Runtime performance must be measured rather than assumed.

---

## 15. Camera Velocity Integration Contract

Camera velocity ordering:

    [vx, vy, vz, wx, wy, wz]^T

Shape:

    (6, 1)

Units:

- vx, vy, vz: meters per second.
- wx, wy, wz: radians per second.

Camera optical coordinate convention:

- Positive x: right.
- Positive y: down.
- Positive z: forward.

Reference point:

- Camera optical center.

The transmitted command should include:

- Camera velocity.
- Timestamp or agreed freshness information.
- Sequence number.
- Validity status.
- Stop or failure reason when applicable.

The team must agree on:

- Serialization format.
- Communication mechanism.
- Update frequency.
- Command expiration.
- Maximum permitted velocities.
- Timeout behavior.
- Explicit stop behavior.
- Hardware acknowledgement.
- Achievable robot motion subspace.

A six-dimensional camera velocity request does not imply
that the robotic arm can independently realize all six
components.

Alex must account for the actual robot Jacobian, joint
limits, singularities, and achievable motion directions.

---

## 16. ORB Baseline Architecture

ORB and DINOv2 should share the same downstream IBVS
implementation wherever possible.

    ORB Matcher             DINOv2 Matcher
         |                        |
         v                        v
    Native Pixels          Native Pixels
         |                        |
         +-----------+------------+
                     |
                     v
             Common Camera Geometry
                     |
                     v
               Depth Association
                     |
                     v
             Common IBVS Controller
                     |
                     v
               Camera Velocity

ORB produces keypoint locations directly in image space.

DINOv2 produces patch-based feature locations that require
patch indexing and coordinate recovery.

Both approaches must provide consistently ordered,
calibrated feature correspondences.

The experimental comparison should keep controller
parameters and testing conditions consistent.

---

## 17. Safety and Failure Handling

The system must not generate an actionable camera command
when required measurements are invalid.

Invalid conditions include:

- Missing RGB frames.
- Missing depth frames.
- Stale measurements.
- Empty feature correspondences.
- Insufficient valid depth measurements.
- Unreliable feature geometry.
- Invalid interaction matrix.
- Unacceptable numerical conditioning.
- NaN or infinite velocity.
- Communication failure.
- Robot controller rejection.

When an invalid condition occurs:

1. Reject the computed velocity.
2. Issue the agreed stop request.
3. Reset velocity smoothing state.
4. Record the failure reason.
5. Require the agreed recovery procedure.

Velocity stabilization must never delay an emergency stop.

The robot controller must independently enforce hardware
and joint safety constraints.

---

## 18. Testing Strategy

### Stage 1: Mathematical Unit Testing

- Patch indexing.
- Patch-center coordinates.
- Inverse resize mapping.
- Pixel coordinate normalization.
- Correspondence ordering.
- Error vector stacking.
- Interaction matrix construction.
- Control law sign.
- Pseudoinverse behavior.
- Velocity stabilization.

### Stage 2: Offline Image Testing

- DINOv2 feature extraction.
- Feature correspondence visualization.
- ORB matching.
- Different image resolutions.
- Known image displacements.
- Repeated or ambiguous features.
- Empty correspondence sets.

### Stage 3: Stationary Camera Testing

- RealSense RGB acquisition.
- Depth acquisition.
- Intrinsic parameter retrieval.
- RGB-depth registration.
- Per-feature depth lookup.
- Known-distance measurements.
- Invalid depth filtering.

### Stage 4: Controller Validation

- Synthetic camera motion.
- Finite-difference interaction matrix testing.
- Zero error behavior.
- Error reduction direction.
- Rank-deficient configurations.
- Velocity limits.
- Stale-frame rejection.
- Stop and reset behavior.

### Stage 5: Physical Robot Testing

- Verify actual motion axes.
- Verify coordinate transformation signs.
- Verify independent robot safety limits.
- Perform supervised low-speed motion tests.
- Establish ORB baseline convergence.
- Evaluate DINOv2 convergence.
- Compare performance under controlled conditions.

---

## 19. Evaluation Metrics

Potential evaluation metrics:

- Convergence success rate.
- Final normalized feature error.
- Independent target landmark error.
- Final position and orientation error, when measurable.
- Convergence time.
- Number of iterations.
- Number of valid correspondences.
- Valid depth fraction.
- Camera velocity stability.
- End-to-end processing latency.
- Frame processing rate.
- Achieved versus requested robot motion.

Zero camera velocity alone does not demonstrate convergence.

A zero velocity command may also indicate measurement
failure, insufficient rank, or an unreachable motion request.

Use an independent convergence criterion whenever possible.

---

## 20. Learning Roadmap

| Lab | Topic | Learning Status |
|---|---|---|
| 1 | Image preprocessing | UNDERSTOOD |
| 2 | DINOv2 feature extraction | UNDERSTOOD |
| 3 | PCA visualization | UNDERSTOOD |
| 4 | Cosine similarity | UNDERSTOOD |
| 5 | Correspondence filtering | UNDERSTOOD |
| 6 | Camera intrinsics and normalization | UNDERSTOOD |
| 7 | RealSense depth association | NEXT |
| 8 | Interaction matrix | NOT STARTED |
| 9 | IBVS control law | NOT STARTED |
| 10 | Velocity stabilization | NOT STARTED |
| 11 | Initial rotation compensation | NOT STARTED |
| 12 | Complete pipeline testing | NOT STARTED |

Learning completion is separate from implementation,
unit testing, hardware testing, and integration.

---

## 21. Research Reproduction Limitations

The initial implementation is a simplified ViT-VS pipeline.

The following paper-specific components require additional
verification before claiming methodological reproduction:

- Intermediate transformer layer extraction.
- Hierarchical feature binning.
- Cyclical distance normalization.
- Correspondence thresholding.
- Spatial feature selection.
- Initial rotation compensation.
- Velocity stabilization parameters.
- Experimental evaluation procedures.

Any reused upstream implementation must be documented with
its source, revision, license or permission, modifications,
and verification evidence.

---

## 22. References

### ViT-VS Paper

ViT-VS: On the Applicability of Pretrained Vision Transformer
Features for Generalizable Visual Servoing.

https://arxiv.org/abs/2503.04545

### ViT-VS Source Code

https://github.com/AlessandroScherl/ViT-VS

### DINOv2

https://github.com/facebookresearch/dinov2

### PyTorch

https://docs.pytorch.org/docs/stable/

### Torchvision

https://docs.pytorch.org/vision/stable/

### OpenCV

https://docs.opencv.org/4.x/

### RealSense SDK

https://github.com/realsenseai/librealsense
