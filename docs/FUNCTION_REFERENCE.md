
# ViT-VS Function Reference

## Project Objective

Implement a DINOv2-based Image-Based Visual Servoing (IBVS)
pipeline using the Intel RealSense D435i.

The pipeline produces a six-dimensional camera velocity vector
expressed in the camera coordinate frame.

- Linear velocity: m/s
- Angular velocity: rad/s
- Camera velocity shape: (6, 1)

All functions below are proposed implementation interfaces.
Completing a learning lab does not imply that its functions
have been implemented or tested.

---

## 1. vision/preprocessing.py

### preprocess_image()
- Lab: 1
- Description: Preprocess an input image for DINOv2 inference.
- Responsibilities:
  - Convert BGR to RGB.
  - Resize the image to the configured model resolution.
  - Convert the image into a PyTorch tensor.
  - Convert pixel values to floating point.
  - Scale pixel values to [0, 1].
  - Apply ImageNet channel normalization.
  - Add a batch dimension.
  - Transfer the tensor to the appropriate device.
  - Preserve original image dimensions and resize metadata.
- Input: Image array (H, W, 3).
- Output: Image tensor (1, 3, 308, 308) and geometry metadata.

---

## 2. vision/dinov2.py

### load_model()
- Lab: 2
- Description: Load the pretrained DINOv2 model.
- Responsibilities:
  - Load DINOv2 ViT-S/14.
  - Transfer the model to CPU, CUDA, or MPS.
  - Set the model to evaluation mode.
- Input: Device and model configuration.
- Output: Pretrained PyTorch model.
- Note: Load the model only once during initialization.

### extract_features()
- Lab: 2
- Description: Extract patch embeddings from a preprocessed image.
- Responsibilities:
  - Perform model inference without gradient tracking.
  - Retrieve patch tokens.
  - Remove the batch dimension.
  - Preserve patch ordering.
- Input: Image tensor (1, 3, 308, 308).
- Output: Patch embeddings (484, 384).

### extract_intermediate_features()
- Lab: 2, supplementary
- Description: Extract patch embeddings from a specified
  intermediate transformer layer.
- Responsibilities:
  - Retrieve intermediate transformer representations.
  - Exclude non-patch tokens where appropriate.
  - Preserve spatial patch ordering.
- Input: Model, image tensor, and layer index.
- Output: Intermediate patch embeddings.
- Note: Required for closer reproduction of the ViT-VS paper.
  Layer conventions must be verified.

### apply_feature_binning()
- Lab: 2, supplementary
- Description: Incorporate neighboring patch information
  into feature descriptors.
- Responsibilities:
  - Identify neighboring patches.
  - Aggregate contextual feature information.
  - Preserve spatial indexing.
- Input: Patch embeddings, grid dimensions, binning hierarchy.
- Output: Context-enriched patch descriptors.
- Note: The descriptor dimension may change.
  Paper-specific implementation requires further review.

---

## 3. vision/matching.py

### compute_similarity()
- Lab: 4
- Description: Calculate pairwise cosine similarity between
  desired and current patch embeddings.
- Responsibilities:
  - L2-normalize feature descriptors.
  - Compute pairwise similarities using matrix multiplication.
- Input:
  - Desired features (P, D).
  - Current features (Q, D).
- Output: Similarity matrix (P, Q).
- Default output shape: (484, 484).

### match_features()
- Lab: 5
- Description: Find forward and reverse nearest-neighbor
  feature correspondences.
- Responsibilities:
  - Find the best current match for each desired patch.
  - Find the best desired match for each current patch.
  - Preserve similarity scores and patch indices.
- Input: Similarity matrix (P, Q).
- Output:
  - Forward match indices (P,).
  - Forward match scores (P,).
  - Reverse match indices (Q,).
  - Reverse match scores (Q,).

### filter_correspondences()
- Lab: 5
- Description: Reject unreliable feature correspondences.
- Responsibilities:
  - Apply a cosine similarity threshold.
  - Perform forward-reverse consistency checking.
  - Preserve correspondence ordering.
  - Reject invalid matches.
- Input: Match indices, similarity scores, and thresholds.
- Output:
  - Valid desired indices (N,).
  - Valid current indices (N,).
  - Valid similarity scores (N,).
- Note: Exact mutual matching is the initial simplified method.

### compute_cyclical_distance()
- Lab: 5, supplementary
- Description: Calculate the spatial distance between an
  original desired patch and its round-trip correspondence.
- Responsibilities:
  - Perform forward and reverse correspondence lookup.
  - Convert patch indices into grid coordinates.
  - Calculate Euclidean distance in patch-grid space.
  - Construct the paper's negative cyclical-distance score.
- Input: Forward matches, reverse matches, grid dimensions.
- Output: Cyclical-distance scores (P,).
- Note: Paper-specific score normalization and thresholding
  require further verification.

### select_correspondences()
- Lab: 5, supplementary
- Description: Select a limited number of reliable and
  spatially distributed feature correspondences.
- Responsibilities:
  - Identify reliable candidate matches.
  - Avoid excessive concentration in one image region.
  - Select up to the configured number of correspondences.
- Input: Valid correspondences and selection parameters.
- Output: Selected correspondence pairs.
- Default target: 24 feature pairs.
- Note: Random selection alone does not guarantee spatial
  coverage.

### estimate_initial_rotation()
- Lab: 11
- Description: Determine the preferred initial in-plane
  camera orientation before starting IBVS.
- Responsibilities:
  - Evaluate rotated versions of the current image.
  - Extract features for each candidate rotation.
  - Calculate correspondence similarity scores.
  - Compare candidate orientations.
  - Reject ambiguous or unsupported rotation estimates.
- Input: Desired features and current image.
- Output: Estimated rotation angle and confidence information.
- Default candidate angles: 0, 90, 180, and -90 degrees.
- Note: Physical rotation execution is handled by Alex.

### match_orb_features()
- Supplementary: ORB baseline
- Description: Establish feature correspondences using ORB
  instead of DINOv2.
- Responsibilities:
  - Detect ORB keypoints.
  - Extract binary feature descriptors.
  - Match descriptors using Hamming distance.
  - Filter unreliable correspondences.
- Input: Desired and current images.
- Output:
  - Desired pixel coordinates (N, 2).
  - Current pixel coordinates (N, 2).
  - Match distances (N,).
- Note: ORB and DINOv2 should share the same downstream
  depth and IBVS controller.

---

## 4. vision/geometry.py

### patch2grid()
- Lab: 2
- Description: Convert flattened patch indices into
  two-dimensional patch-grid coordinates.
- Input: Patch indices and patch-grid dimensions.
- Output:
  - Row indices (N,).
  - Column indices (N,).
- Equations:
  - row = index // grid_width
  - col = index % grid_width

### grid2pixel()
- Lab: 2
- Description: Convert patch-grid coordinates into patch-center
  pixel coordinates in the resized image.
- Input: Row indices, column indices, and patch size.
- Output:
  - Horizontal pixel coordinates (N,).
  - Vertical pixel coordinates (N,).
- Equations:
  - u = col * patch_size + (patch_size - 1) / 2
  - v = row * patch_size + (patch_size - 1) / 2
- Default patch size: 14.

### resized2original()
- Lab: 6
- Description: Map selected feature coordinates from the
  resized model image back to the original image resolution.
- Input:
  - Resized pixel coordinates (N, 2).
  - Original image size (H, W).
  - Resized image size (H_new, W_new).
- Output: Original pixel coordinates (N, 2).
- Equations:
  - u = (u_resized + 0.5) * W / W_new - 0.5
  - v = (v_resized + 0.5) * H / H_new - 0.5
- Requirements:
  - Preserve floating-point coordinates.
  - Preserve tensor device.
  - Do not modify the input tensor.
  - Do not remap unnecessary image pixels.
- Note: These equations assume a direct full-frame resize
  using the half-pixel convention.

### pixel2normalized()
- Lab: 6
- Description: Convert native pixel coordinates into
  normalized image coordinates using camera intrinsics.
- Input:
  - Original pixel coordinates (N, 2).
  - Focal lengths fx and fy.
  - Principal point cx and cy.
- Output: Normalized coordinates (N, 2).
- Equations:
  - x = (u - cx) / fx
  - y = (v - cy) / fy
- Requirements:
  - Preserve correspondence ordering.
  - Preserve tensor device.
  - Do not modify the input tensor.
- Note: Assumes undistorted, zero-skew pinhole geometry.

### patches2normalized()
- Lab: 6
- Description: Combine patch-index conversion, inverse
  resizing, and coordinate normalization.
- Responsibilities:
  - Call patch2grid().
  - Call grid2pixel().
  - Call resized2original().
  - Handle lens distortion when necessary.
  - Recover normalized viewing rays.
- Input:
  - Selected patch indices.
  - Patch-grid configuration.
  - Original and resized image dimensions.
  - Camera calibration.
- Output:
  - Original pixel coordinates (N, 2).
  - Normalized coordinates (N, 2).
- Note: Original pixel coordinates must be retained for
  depth association.

### undistort_points()
- Lab: 6–7, supplementary
- Description: Correct feature coordinates for camera
  lens distortion.
- Input: Native pixel coordinates and camera calibration.
- Output: Undistorted pixel coordinates or normalized rays,
  according to the explicitly defined interface.
- Note: The implementation must support the actual RealSense
  distortion model. Avoid applying normalization twice.

---

## 5. vision/visualization.py

All functions in this module are diagnostic utilities.
They are not required in the real-time IBVS control loop.

### compute_pca()
- Lab: 3
- Description: Reduce high-dimensional patch embeddings
  into three principal components for visualization.
- Input: Patch embeddings (484, 384).
- Output: PCA features (484, 3).

### visualize_features()
- Lab: 3
- Description: Convert PCA features into a visual RGB
  feature map.
- Responsibilities:
  - Normalize PCA channels.
  - Reshape features into the spatial patch grid.
  - Display the feature map.
- Input: PCA features and patch-grid dimensions.
- Output: RGB feature visualization.

### visualize_correspondences()
- Description: Draw matched feature pairs between the
  desired and current images.
- Input: Images and matched pixel coordinates.
- Output: Correspondence visualization.

### visualize_patch_grid()
- Description: Overlay patch boundaries and selected
  patch centers onto an image.
- Input: Image, patch-grid configuration, selected points.
- Output: Patch-grid visualization.

### visualize_feature_error()
- Description: Display feature displacement vectors
  between desired and current feature locations.
- Input: Matched feature coordinates in a common
  visualization coordinate system.
- Output: Feature error visualization.

---

## 6. camera/realsense.py

### initialize_camera()
- Lab: 7
- Description: Configure the Intel RealSense D435i.
- Responsibilities:
  - Create the RealSense pipeline.
  - Configure the RGB stream.
  - Configure the depth stream.
  - Configure resolution, format, and frame rate.
- Input: Camera configuration.
- Output: Configured camera pipeline.

### start_camera()
- Lab: 7
- Description: Start the configured RealSense pipeline.
- Input: Camera pipeline and configuration.
- Output: Active camera stream profile.

### capture_frames()
- Lab: 7
- Description: Retrieve synchronized RGB and depth frames.
- Responsibilities:
  - Wait for available frames.
  - Verify frame validity.
  - Preserve timestamps and frame metadata.
- Input: Active camera pipeline.
- Output: RGB and depth frames.

### get_intrinsics()
- Lab: 7
- Description: Retrieve the actual calibration parameters
  of the active camera stream.
- Output:
  - fx and fy.
  - cx and cy (ppx and ppy in RealSense).
  - Image width and height.
  - Distortion model.
  - Distortion coefficients.
- Note: Intrinsics are specific to the active stream profile.

### align_frames()
- Lab: 7
- Description: Register depth measurements to the RGB
  image coordinate system.
- Input: RealSense frameset.
- Output: RGB frame and aligned depth frame.
- Note: Identical RGB and depth resolutions do not
  necessarily imply spatial alignment.

### stop_camera()
- Lab: 7
- Description: Stop camera streaming and release resources.
- Input: Active camera pipeline.
- Output: None.

---

## 7. camera/depth.py

### get_feature_depths()
- Lab: 7
- Description: Retrieve the metric depth corresponding
  to each selected current feature.
- Responsibilities:
  - Use native RGB pixel coordinates.
  - Access the corresponding aligned depth measurements.
  - Check image boundaries.
  - Verify depth units and geometry.
- Input:
  - Current native pixel coordinates (N, 2).
  - Aligned depth frame.
- Output: Depth values (N,) in meters.
- Note: Preserve floating-point feature coordinates for
  geometry. Use appropriate integer coordinates for sampling.

### filter_invalid_depth()
- Lab: 7
- Description: Identify and reject invalid depth measurements.
- Responsibilities:
  - Reject zero depth.
  - Reject negative depth.
  - Reject NaN and infinite values.
  - Reject measurements outside configured operating limits.
- Input: Depth values (N,).
- Output: Boolean validity mask (N,).
- Note: Apply the same validity mask to desired points,
  current points, correspondence indices, and depth values.

### estimate_neighborhood_depth()
- Lab: 7
- Description: Estimate robust depth using a local
  neighborhood surrounding a feature point.
- Responsibilities:
  - Retrieve nearby depth measurements.
  - Remove invalid measurements.
  - Avoid mixing foreground and background surfaces.
  - Calculate a robust representative depth.
- Input: Aligned depth frame, feature coordinates,
  neighborhood configuration.
- Output: Estimated depth and validity information.

---

## 8. ibvs/interaction_matrix.py

### compute_interaction_matrix()
- Lab: 8
- Description: Construct the interaction matrix that relates
  camera velocity to normalized image feature velocity.
- Input:
  - Current normalized feature coordinates (N, 2).
  - Current feature depths (N,) in meters.
- Output: Interaction matrix L (2N, 6).
- Responsibilities:
  - Construct a 2 x 6 interaction matrix for each feature.
  - Stack all per-feature matrices.
  - Preserve feature ordering.
  - Preserve tensor dtype and device.
- Note: Only valid positive depths should be used.

### validate_interaction_matrix()
- Lab: 8–9
- Description: Check whether the interaction matrix is
  numerically suitable for IBVS control.
- Responsibilities:
  - Verify matrix dimensions.
  - Check for NaN and infinite values.
  - Evaluate matrix rank.
  - Evaluate singular values and numerical conditioning.
- Input: Interaction matrix (2N, 6).
- Output: Validation result and diagnostic information.
- Note: Numerical conditioning depends on column scaling
  and the chosen controllable motion subspace.

---

## 9. ibvs/controller.py

### compute_feature_error()
- Lab: 5–6
- Description: Calculate the normalized spatial feature error.
- Input:
  - Desired normalized coordinates (N, 2).
  - Current normalized coordinates (N, 2).
- Output: Error vector e (2N, 1).
- Equation:
  - e = current_features - desired_features
- Requirements:
  - Preserve correspondence ordering.
  - Stack errors as [dx1, dy1, dx2, dy2, ...].
  - Reject inconsistent or empty correspondence sets.
- Note: Compute the final error after depth validity filtering.

### compute_camera_velocity()
- Lab: 9
- Description: Calculate the camera velocity required to
  reduce the normalized spatial feature error.
- Input:
  - Interaction matrix L (2N, 6).
  - Error vector e (2N, 1).
  - Controller gain lambda.
- Output: Camera velocity (6, 1).
- Equation:
  - v = -lambda * pinv(L) * e
- Responsibilities:
  - Calculate the Moore-Penrose pseudoinverse.
  - Apply the IBVS control law.
  - Handle numerically unreliable configurations.
- Note: The requested camera velocity may not be fully
  achievable by an underactuated robotic arm.

### smooth_velocity()
- Lab: 10
- Description: Reduce camera velocity fluctuations using
  an exponential moving average filter.
- Input:
  - Current camera velocity (6, 1).
  - Previous smoothed velocity (6, 1).
  - Smoothing factor alpha.
- Output: Smoothed camera velocity (6, 1).
- Equation:
  - v_smooth = alpha * v_new
               + (1 - alpha) * v_previous
- Note: Invalid-input and emergency-stop conditions must
  bypass smoothing and reset the previous velocity.

### limit_velocity()
- Lab: 10
- Description: Limit requested camera velocities to
  configured operating bounds.
- Input: Camera velocity and velocity limits.
- Output: Bounded camera velocity (6, 1).
- Note: Alex must independently enforce robot joint and
  hardware safety limits.

### validate_velocity()
- Lab: 10
- Description: Verify that a camera velocity command
  is suitable for transmission to the robot controller.
- Responsibilities:
  - Verify output dimensions.
  - Check for NaN and infinite values.
  - Verify velocity bounds.
  - Check input measurement freshness.
  - Reject invalid or unsupported controller results.
- Input: Camera velocity and pipeline validity metadata.
- Output: Validity result and stop reason if applicable.

### check_convergence()
- Lab: 12
- Description: Determine whether the visual servoing
  objective has been achieved.
- Responsibilities:
  - Evaluate normalized feature error.
  - Evaluate measurement validity.
  - Evaluate convergence over multiple iterations.
  - Use an independent validation criterion where possible.
- Input: Feature error, velocity, and convergence metadata.
- Output: Convergence status.
- Note: Zero velocity alone does not establish convergence.

---

## 10. pipeline.py

### initialize_pipeline()
- Lab: 12
- Description: Initialize all required components of
  the visual servoing pipeline.
- Responsibilities:
  - Select the computing device.
  - Load DINOv2.
  - Initialize the RealSense camera.
  - Retrieve camera calibration.
  - Initialize controller parameters.
  - Initialize velocity filter state.
- Output: Initialized pipeline components and state.

### prepare_desired_image()
- Labs: 1–6, 12
- Description: Prepare and cache the desired reference image.
- Responsibilities:
  - Preserve original image geometry and calibration.
  - Preprocess the desired image.
  - Extract desired feature descriptors.
  - Cache desired feature information.
- Input: Desired image and its camera calibration.
- Output: Cached desired image representation.
- Note: Perform this operation once unless the target
  reference or model configuration changes.

### process_current_frame()
- Lab: 12
- Description: Execute one complete iteration of the
  vision and IBVS pipeline.
- Responsibilities:
  1. Capture synchronized RGB and depth frames.
  2. Align depth to RGB.
  3. Preprocess the current image.
  4. Extract current feature descriptors.
  5. Calculate feature similarities.
  6. Establish and filter correspondences.
  7. Select reliable feature pairs.
  8. Recover native pixel coordinates.
  9. Recover normalized image coordinates.
  10. Associate current feature depths.
  11. Filter invalid depth measurements.
  12. Calculate normalized feature error.
  13. Construct the interaction matrix.
  14. Validate the interaction matrix.
  15. Calculate camera velocity.
  16. Smooth the camera velocity.
  17. Limit and validate the final velocity.
- Input: Desired image cache and current pipeline state.
- Output:
  - Camera velocity (6, 1).
  - Validity status.
  - Timestamp.
  - Diagnostic information.

### run_visual_servoing()
- Lab: 12
- Description: Manage the complete closed-loop visual
  servoing process.
- Responsibilities:
  - Initialize the pipeline.
  - Prepare the desired reference image.
  - Estimate initial rotation if enabled.
  - Request and confirm rotation compensation.
  - Repeatedly process fresh current frames.
  - Transmit validated camera velocity commands.
  - Monitor convergence.
  - Handle invalid measurements and communication failures.
  - Stop when convergence or a safety condition is reached.
- Output: Visual servoing results and execution logs.

### shutdown_pipeline()
- Lab: 12
- Description: Safely terminate the visual servoing pipeline.
- Responsibilities:
  - Issue an explicit stop request.
  - Reset velocity filter state.
  - Stop camera streaming.
  - Release allocated resources.
  - Save diagnostic information.
- Output: None.

---

## 11. Tensor Shape Reference

Default configuration:

- Model: DINOv2 ViT-S/14
- Input resolution: 308 x 308
- Patch size: 14 x 14
- Patch grid: 22 x 22
- Number of patches: 484
- Raw embedding dimension: 384

| Variable | Shape | Units |
|---|---|---|
| Native RGB image | (H, W, 3) | Pixel intensity |
| Preprocessed image | (1, 3, 308, 308) | Dimensionless |
| Raw patch embeddings | (484, 384) | Dimensionless |
| Similarity matrix | (484, 484) | Dimensionless |
| Selected patch indices | (N,) | Index |
| Resized feature points | (N, 2) | Pixels |
| Native feature points | (N, 2) | Pixels |
| Normalized feature points | (N, 2) | Dimensionless |
| Feature depths | (N,) | Meters |
| Validity mask | (N,) | Boolean |
| Feature error | (2N, 1) | Dimensionless |
| Interaction matrix | (2N, 6) | Mixed |
| Camera velocity | (6, 1) | m/s, rad/s |

N represents the number of surviving valid feature pairs
at the applicable processing stage.

---

## 12. Integration Boundary

The computer vision and IBVS subsystem produces:

    camera_velocity = [vx, vy, vz, wx, wy, wz]^T

Coordinate convention:

- Positive x: Right.
- Positive y: Down.
- Positive z: Forward.
- Linear velocity: Meters per second.
- Angular velocity: Radians per second.
- Reference point: Camera optical center.

Computer vision and IBVS responsibilities:

- Image acquisition.
- Feature extraction.
- Correspondence matching.
- Coordinate transformations.
- Depth association.
- Interaction matrix.
- IBVS control law.
- Camera velocity stabilization and validation.

Robot kinematics and actuation responsibilities (Alex):

- Camera-to-robot coordinate transformation.
- Forward and inverse kinematics.
- Robot Jacobian.
- Achievable motion subspace.
- Joint velocity calculation.
- Joint constraints.
- Motor commands.
- Hardware safety.
- Physical rotation compensation.

---

## 13. Implementation Priorities

### Phase 1: Vision fundamentals (Labs 1–6)

- [ ] preprocess_image()
- [ ] load_model()
- [ ] extract_features()
- [ ] patch2grid()
- [ ] grid2pixel()
- [ ] compute_similarity()
- [ ] match_features()
- [ ] filter_correspondences()
- [ ] resized2original()
- [ ] pixel2normalized()
- [ ] patches2normalized()
- [ ] compute_feature_error()

### Phase 2: Camera and depth (Lab 7)

- [ ] initialize_camera()
- [ ] start_camera()
- [ ] capture_frames()
- [ ] get_intrinsics()
- [ ] align_frames()
- [ ] get_feature_depths()
- [ ] filter_invalid_depth()
- [ ] estimate_neighborhood_depth()
- [ ] stop_camera()

### Phase 3: IBVS controller (Labs 8–10)

- [ ] compute_interaction_matrix()
- [ ] validate_interaction_matrix()
- [ ] compute_camera_velocity()
- [ ] smooth_velocity()
- [ ] limit_velocity()
- [ ] validate_velocity()

### Phase 4: Baseline and integration

- [ ] match_orb_features()
- [ ] initialize_pipeline()
- [ ] prepare_desired_image()
- [ ] process_current_frame()
- [ ] check_convergence()
- [ ] run_visual_servoing()
- [ ] shutdown_pipeline()

Establish a stable ORB-based IBVS baseline before performing
comparative DINOv2 hardware experiments.

### Phase 5: Paper-specific refinement

- [ ] extract_intermediate_features()
- [ ] apply_feature_binning()
- [ ] compute_cyclical_distance()
- [ ] select_correspondences()
- [ ] estimate_initial_rotation()

### Diagnostic utilities

- [ ] compute_pca()
- [ ] visualize_features()
- [ ] visualize_correspondences()
- [ ] visualize_patch_grid()
- [ ] visualize_feature_error()

---

## 14. Outstanding Technical Risks

- Actual RealSense calibration has not been verified.
- Exact inverse resize implementation requires testing.
- Camera distortion handling requires verification.
- RGB and depth registration must be validated.
- Feature correspondences may be incorrect or clustered.
- Patch-center localization limits spatial precision.
- Invalid depth measurements may corrupt the controller.
- The interaction matrix may be poorly conditioned.
- The robotic arm may not support all six motion components.
- Camera velocity limits and timeout behavior require testing.
- Paper-specific feature extraction and filtering remain
  unverified.
- A completed learning exercise is not evidence of a
  validated production implementation.

---

## 15. References

- ViT-VS: On the Applicability of Pretrained Vision
  Transformer Features for Generalizable Visual Servoing.
  https://arxiv.org/abs/2503.04545

- DINOv2:
  https://github.com/facebookresearch/dinov2

- PyTorch:
  https://docs.pytorch.org/docs/stable/

- Torchvision:
  https://docs.pytorch.org/vision/stable/

- OpenCV:
  https://docs.opencv.org/4.x/

- Intel RealSense SDK:
  https://github.com/realsenseai/librealsense
