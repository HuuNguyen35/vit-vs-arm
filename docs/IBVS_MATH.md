
# ViT-VS Mathematical Reference

Mathematical reference for what the code in `src/vitvs_arm/` does: DINOv2
ViT-S/14 patch features, mutual nearest-neighbour matching, and classical
image-based visual servoing (IBVS) producing a 6-DoF camera velocity.
Paper: ViT-VS (arXiv 2503.04545). Reference code: AlessandroScherl/ViT-VS
@ 9ff58d8.

## 1. Conventions

### Image Coordinates

- u: horizontal pixel coordinate, increasing to the right.
- v: vertical pixel coordinate, increasing downward.
- Indexing starts at zero; integer coordinates are pixel centers.

### Camera Optical Frame

- X right, Y down, Z forward (along the optical axis), origin at the optical center.
- Lengths in meters, angles in radians.

### Symbols

| Symbol | Description | Value in this project |
|---|---|---|
| W, H | Native image width, height | 640, 480 |
| W', H' | Model input width, height | 308, 308 |
| p | Patch size | 14 |
| G | Patch-grid side, W'/p | 22 |
| P | Number of patches, G^2 | 484 |
| D | Descriptor dimension after binning | 3456 (raw token: 384) |
| M | Number of selected matches | M <= 24 |
| N | Matches with valid depth (M' in the shape tables) | 3 <= N <= M |
| K | Camera intrinsic matrix | see Section 8 |
| Z | Axial depth (along the optical axis) | 0.3 to 1.0 m accepted |
| e | Feature error | (2N, 1) |
| L | Interaction matrix | (2N, 6) |
| v_c | Camera velocity [v_x, v_y, v_z, w_x, w_y, w_z] | (6, 1) |
| lambda | IBVS gain | 0.03 |
| alpha | EMA weight of the newest velocity | 0.8 |

---

## 2. Image Preprocessing

Code: `vision/preprocessing.py`, `preprocess_image`.

1. BGR to RGB.
2. Resize (bicubic, antialiased) from W x H = 640 x 480 to 308 x 308. The
   aspect ratio is not kept: the image is squashed, with per-axis scale
   factors 308/640 horizontally and 308/480 vertically.
3. Scale 8-bit values to [0, 1]:

$$
I_f = \frac{I}{255}
$$

4. ImageNet channel normalization, per RGB channel c:

$$
I_{\mathrm{norm},c}=\frac{I_{f,c}-\mu_c}{\sigma_c},
\qquad
\mu=[0.485,\ 0.456,\ 0.406],
\qquad
\sigma=[0.229,\ 0.224,\ 0.225]
$$

This is unrelated to descriptor L2 normalization (Section 5) and to
normalized camera coordinates (Section 9).

    OpenCV image:    (480, 640, 3) uint8 BGR
    Model input:     (1, 3, 308, 308) float32

---

## 3. DINOv2 Patch Features and Patch Geometry

Code: `vision/dinov2.py` (`extract_features`), `vision/geometry.py`
(`patch2grid`, `grid2pixel`).

### Patch Tokens

`extract_features` takes the patch tokens of transformer block 11 (the last
block of ViT-S/14) with `norm=False` (no final LayerNorm) and no class token:

$$
F\in\mathbb{R}^{1\times P\times 384},
\qquad
G=\frac{308}{14}=22,
\qquad
P=G^2=484
$$

Tokens are row-major over the 22 x 22 grid.

### Flattened Patch Index

For index i (`patch2grid`):

$$
r=\left\lfloor\frac{i}{G}\right\rfloor,
\qquad
c=i\bmod G,
\qquad
i=rG+c
$$

### Patch Center in the 308 x 308 Image

Patch (r, c) covers pixels 14c ... 14c+13 horizontally. With pixel centers at
integer coordinates its center is (p-1)/2 = 6.5 px from its first pixel
(`grid2pixel`):

$$
u'=pc+\frac{p-1}{2}=14c+6.5,
\qquad
v'=pr+\frac{p-1}{2}=14r+6.5
$$

First patch (0, 0) -> (6.5, 6.5); last patch (21, 21) -> (300.5, 300.5).

The patch center is the feature location used for IBVS. The surface point
that actually matched may lie anywhere inside the patch, so a single feature
location is uncertain by up to half a patch (Section 10 gives the size in
native pixels).

---

## 4. Feature Binning

Code: `vision/dinov2.py`, `apply_feature_binning` with beta = 1.

Each patch descriptor is extended with its spatial context. With beta = 1
only level k = 0 is used: the pooling window is 3^0 = 1 (identity), and the
descriptor of patch (r, c) is the concatenation of the 384-d tokens of its
3 x 3 neighbourhood, center included:

$$
f_{r,c}=
\left[\,F_{r-1,c-1},\ F_{r-1,c},\ F_{r-1,c+1},\ F_{r,c-1},\ F_{r,c},\ \ldots,\ F_{r+1,c+1}\,\right]
\in\mathbb{R}^{9\cdot384}=\mathbb{R}^{3456}
$$

At the grid border, missing neighbours are filled by replicate padding (the
nearest border token is repeated).

    Raw tokens:       (1, 484, 384)
    Binned:           (1, 484, 3456)

Higher beta adds pooled rings at dilation 3^k (beta = 2: 17 x 384,
beta = 3: 25 x 384), but the project uses beta = 1, as in the paper.

Binned descriptors are used everywhere: main-loop matching and the rotation
search (Section 21). The desired image's descriptors are computed once in
`IBVSPipeline.set_desired` and cached.

---

## 5. Cosine Similarity

Code: `vision/matching.py`, `compute_similarity`.

ViT-VS paper: Section III-A, Equation 1.

Desired and current binned descriptors:

$$
F_d\in\mathbb{R}^{P\times D},
\qquad
F_c\in\mathbb{R}^{P\times D},
\qquad
D=3456
$$

### Descriptor Normalization

Each row is L2-normalized (`torch.nn.functional.normalize`, which divides by
max(||f||, 1e-12), so a zero descriptor does not cause a division by zero):

$$
\hat f=\frac{f}{\|f\|_2},
\qquad
\|f\|_2=\sqrt{\sum_{k=1}^{D}f_k^2}
$$

### Cosine Similarity

$$
\operatorname{CoSim}(a,b)=\frac{a^Tb}{\|a\|_2\|b\|_2}=\hat a^T\hat b,
\qquad
-1\le\operatorname{CoSim}(a,b)\le1
$$

### Pairwise Similarity Matrix

$$
S=\hat F_d\hat F_c^T,
\qquad
(484,3456)(3456,484)=(484,484)
$$

S_ij is the similarity between desired patch i and current patch j.

---

## 6. Mutual Nearest-Neighbour Matching

Code: `vision/matching.py`, `compute_bidirectional_matches`, `match_features`.

ViT-VS paper: Section III-A, Equations 1 and 2.

### Forward and Reverse Matches

For desired patch i, its best current patch and score:

$$
j(i)=\arg\max_j S_{ij},
\qquad
a_i=\max_j S_{ij}
$$

For current patch j, its best desired patch:

$$
k(j)=\arg\max_i S_{ij}
$$

    best_scores, best_indices = S.max(dim=1)   # (484,), (484,)
    _, reverse_indices        = S.max(dim=0)   # (484,)
    matched_back = reverse_indices[best_indices]

The round-trip index of desired patch i is

$$
i'=k(j(i))
$$

### Validity Condition

There is no similarity threshold. A correspondence (i, j(i)) is kept if and
only if it is an exact mutual nearest neighbour:

$$
\operatorname{valid}(i)\iff k(j(i))=i
$$

In the code this is tested as D_i = 0 with the cyclical distance of Section 7.
When HSV background masking is enabled, both patches in a pair must have a
foreground pixel fraction above the threshold, which defaults to 0.5.
The matcher sets excluded
rows and columns of the similarity matrix to minus infinity before taking
the maxima and discards pairs with non-finite scores. In the rest of this
section, the mutual set contains only eligible pairs when masking is enabled.

### Random Selection of M <= 24 Pairs

Let the set of mutual matches be

$$
\mathcal{M}=\{\,i : k(j(i))=i\,\}
$$

`match_features` draws a random permutation of the indices of the mutual set
(`torch.randperm`) and keeps the first 24:

$$
M=\min(24,\ |\mathcal{M}|)
$$

If there are fewer than 24 mutual matches, all of them are kept (possibly
none). The output is M desired indices, the M current indices j(i), and their
scores a_i, row k of each belonging to the same pair. A new random subset is
drawn every frame, which is one source of frame-to-frame velocity fluctuation
(Section 20). `PipelineConfig.seed` seeds a `torch.Generator` to make the
selection repeatable; the default `None` gives a different selection on every
run.

---

## 7. Cyclical Distance

Code: `vision/matching.py`, `compute_cyclical_distance`.

ViT-VS paper: Section III-A, Equation 3.

With the grid position g(i) = (r_i, c_i) of patch i and the round-trip index
i' = k(j(i)):

$$
D_i=-\|g(i)-g(i')\|_2=-\sqrt{(r_i-r_{i'})^2+(c_i-c_{i'})^2}
$$

- D_i = 0: the round trip returns to the same patch.
- More negative D_i: the round trip lands farther away on the grid.

The distance is measured on (row, column) grid positions, not on flattened
indices, whose differences have no spatial meaning.

The code computes D for all 484 desired patches but only uses the test
D_i = 0. Because g is one-to-one, D_i = 0 is exactly k(j(i)) = i, so the
selection is plain exact mutual matching; non-zero values of D are not used
to rank or accept matches.

---

## 8. Camera Projection

Pinhole model, no skew.

### Extrinsics

$$
P_c=RP_w+t,
\qquad
R\in SO(3),\ t\in\mathbb{R}^{3}
$$

### Perspective Division

$$
x=\frac{X_c}{Z_c},
\qquad
y=\frac{Y_c}{Z_c}
$$

(x, y) are normalized image coordinates (dimensionless). They fix the viewing
ray through the optical center but lose depth; Z_c > 0 for a visible point.

### Intrinsics

$$
K=
\begin{bmatrix}
f_x&0&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix},
\qquad
u=f_xx+c_x,
\qquad
v=f_yy+c_y
$$

### Complete Projection

$$
Z_c
\begin{bmatrix}u\\v\\1\end{bmatrix}
=
K[R\mid t]
\begin{bmatrix}X_w\\Y_w\\Z_w\\1\end{bmatrix}
$$

### Camera Used

The RealSense D435i color stream defaults to 640 x 480. The pipeline uses
the intrinsics reported by the active stream. Example values from the
project camera, also used as defaults by `pixel2normalized`, are

$$
f_x=612.37,\quad f_y=612.63,\quad c_x=320.70,\quad c_y=248.30\quad\text{(pixels)}
$$

The pipeline uses a pinhole model without an undistortion step. Depth is
aligned to the color stream and shares its pixel geometry.

---

## 9. Pixel Coordinate Normalization

Code: `vision/geometry.py`, `pixel2normalized`.

ViT-VS paper: Section III-C, Equations 5 and 7.

Inverse intrinsics for native pixels (u, v):

$$
\begin{bmatrix}x\\y\\1\end{bmatrix}=K^{-1}\begin{bmatrix}u\\v\\1\end{bmatrix}
\quad\Longrightarrow\quad
x=\frac{u-c_x}{f_x},
\qquad
y=\frac{v-c_y}{f_y}
$$

The scalar form needs no matrix inverse. Every point P_c = Z [x, y, 1]^T with
Z > 0 lies on the same viewing ray; depth comes from the depth camera
(Section 11).

Both desired and current points are normalized with the same K, because both
images come from the same camera at 640 x 480.

---

## 10. From Patch Index to Native Pixels

Code: `IBVSPipeline.patches_to_native` = `patch2grid` -> `grid2pixel` ->
`resized2original`.

DINOv2 sees the squashed 308 x 308 image, so patch centers must be mapped
back to the 640 x 480 camera image before using the camera intrinsics.

### Inverse Resize (half-pixel convention)

A resize that maps the full image onto the full output image maps pixel
centers as u' = (u + 0.5) W'/W - 0.5. Its inverse, applied per axis
(`resized2original`, which takes sizes as (W, H)):

$$
u=(u'+0.5)\frac{W}{W'}-0.5,
\qquad
v=(v'+0.5)\frac{H}{H'}-0.5
$$

With W/W' = 640/308 = 2.078 and H/H' = 480/308 = 1.558 the scale is not
uniform. Substituting the patch center of Section 3:

$$
u=(14c+7)\frac{640}{308}-0.5,
\qquad
v=(14r+7)\frac{480}{308}-0.5
$$

The reference code uses idx * 14 + 7 scaled without the -0.5 (and rounded),
so its feature locations differ from ours by about 0.5 px.

### Patch Size in Native Pixels

One patch spans

$$
\frac{14\,W}{308}=29.1\ \text{px}
\quad\text{by}\quad
\frac{14\,H}{308}=21.8\ \text{px}
$$

at 640 x 480 (`PipelineConfig.patch_size_px`). This is the unit of the
convergence criterion (Section 19).

### Why Map Pixels, Not Intrinsics

The alternative is to rescale K to the 308 x 308 image (K' = A K, with A the
resize map m' = A m). Then K'^{-1} m' = K^{-1} A^{-1} A m = K^{-1} m, so both
give the same normalized coordinates. Mapping pixels is used because native
pixels are also needed for the depth lookup and the convergence check, and
the calibrated K stays untouched.

---

## 11. Depth Association and Filtering

Code: `camera/depth.py` (`get_feature_depths`),
`ibvs/interaction_matrix.py` (`filter_valid_depths`).

ViT-VS paper: Section III-C, Equations 6 and 7.

### Depth Lookup

Depth is read only for the current image, at each current matched pixel:

1. Round the native patch center (u, v) to the nearest integer pixel.
2. If it lies inside the image, read `depth_frame.get_distance(u, v)` from
   the depth frame aligned to the color image. This already returns meters
   (raw z16 value times the device's depth scale), so the scale is not
   applied again.
3. A non-finite or non-positive reading, or a pixel outside the image, gives
   Z = 0, which marks the depth as invalid.

The RealSense value is axial depth Z (along the optical axis), which is what
the interaction matrix needs. It differs from the Euclidean range
r = Z sqrt(x^2 + y^2 + 1).

With depth, the current feature is the 3D point

$$
P_c=Z\begin{bmatrix}x\\y\\1\end{bmatrix}
$$

Known limitation: a single pixel at the patch center is used. A depth hole
or an edge between foreground and background at that pixel gives a wrong or
missing depth for the whole patch; there is no neighbourhood averaging.

### Depth Filter

`filter_valid_depths` keeps correspondence k only if

$$
\operatorname{isfinite}(Z_k)
\ \land\
0.3\ \text{m}\le Z_k\le1.0\ \text{m}
\ \land\
(x_k,y_k),\ (x_k^*,y_k^*)\ \text{finite}
$$

Invalid readings (Z = 0) fail the range test. The same boolean mask is
applied to the desired points, the current points and the depths, so pairs
stay aligned and in their original order. This leaves N <= M features.

The reference code instead sets invalid depths to 100 m and keeps the
features.

If fewer than 3 matches (before the filter) or fewer than 3 valid features
(after it) remain, the step fails (Section 20).

---

## 12. Feature Error

Code: `ibvs/interaction_matrix.py`, `compute_feature_error`.

ViT-VS paper: Section III-C, Equation 5.

For the N valid features, interleaved per feature:

$$
s=\begin{bmatrix}x_1\\y_1\\\vdots\\x_N\\y_N\end{bmatrix},
\qquad
s^*=\begin{bmatrix}x_1^*\\y_1^*\\\vdots\\x_N^*\\y_N^*\end{bmatrix},
\qquad
e=s-s^*\in\mathbb{R}^{2N\times1}
$$

e is current minus desired, in normalized (dimensionless) coordinates:

    e = (current_normalized - desired_normalized).reshape(-1, 1)
      = [x1 - x1*, y1 - y1*, x2 - x2*, y2 - y2*, ...]^T

The interleaved order matches the row order of L (Section 14). Since both
images use the same K,

$$
x-x^*=\frac{u-u^*}{f_x},
\qquad
y-y^*=\frac{v-v^*}{f_y}
$$

---

## 13. Camera Velocity and Rigid-Body Motion

The camera velocity (twist) in the camera optical frame, at the optical
center:

$$
v_c=
\begin{bmatrix}v\\\omega\end{bmatrix}
=
\begin{bmatrix}v_x&v_y&v_z&\omega_x&\omega_y&\omega_z\end{bmatrix}^T
\in\mathbb{R}^{6\times1}
$$

in m/s and rad/s. A world point that is stationary, seen from the moving
camera, moves in camera coordinates as

$$
\dot P_c=-v-\omega\times P_c
$$

Component-wise:

$$
\begin{aligned}
\dot X&=-v_x-\omega_yZ+\omega_zY\\
\dot Y&=-v_y-\omega_zX+\omega_xZ\\
\dot Z&=-v_z-\omega_xY+\omega_yX
\end{aligned}
$$

---

## 14. Interaction Matrix

Code: `ibvs/interaction_matrix.py`, `interaction_matrix`.

ViT-VS paper: Section III-C, Equations 7 and 8.

The interaction matrix relates the camera velocity to the rate of change of
the normalized features:

$$
\dot s=L\,v_c
$$

### Derivation

From x = X/Z and y = Y/Z, the quotient rule gives

$$
\dot x=\frac{\dot X-x\dot Z}{Z},
\qquad
\dot y=\frac{\dot Y-y\dot Z}{Z}
$$

Substituting Section 13 and X = xZ, Y = yZ:

$$
\begin{aligned}
\dot x&=-\frac{v_x}{Z}+\frac{x\,v_z}{Z}+xy\,\omega_x-(1+x^2)\,\omega_y+y\,\omega_z\\
\dot y&=-\frac{v_y}{Z}+\frac{y\,v_z}{Z}+(1+y^2)\,\omega_x-xy\,\omega_y-x\,\omega_z
\end{aligned}
$$

### Per-Feature Matrix

$$
L_i=
\begin{bmatrix}
-\frac{1}{Z_i}&0&\frac{x_i}{Z_i}&x_iy_i&-(1+x_i^2)&y_i\\
0&-\frac{1}{Z_i}&\frac{y_i}{Z_i}&1+y_i^2&-x_iy_i&-x_i
\end{bmatrix}
\in\mathbb{R}^{2\times6}
$$

Columns follow [v_x, v_y, v_z, w_x, w_y, w_z]. The translational columns
depend on depth; the rotational columns depend only on (x, y).

### Stacked Matrix

$$
L=\begin{bmatrix}L_1\\L_2\\\vdots\\L_N\end{bmatrix}\in\mathbb{R}^{2N\times6}
$$

Rows are interleaved [x_1, y_1, x_2, y_2, ...], the same order as e. For 24
valid features, L is 48 x 6.

### Which (s, Z) Is Used

The code uses the current-feature form

$$
L=L_e(s,Z)
$$

with the current normalized coordinates s and the current depths Z from
Section 11. The desired-feature form L_e(s*, Z*) and the average of the two
are not used; no desired depth is measured.

`interaction_matrix` rejects empty input, non-finite coordinates, and depths
that are non-finite or <= 0, and checks the result is finite.

### Sign Check

At the principal point (x = y = 0), pure translation v_x gives

$$
\dot x=-\frac{v_x}{Z}
$$

so moving the camera to the right moves a stationary feature to the left in
the image.

---

## 15. Rank and Conditioning

Code: `ibvs/controller.py`, `validate_interaction_matrix`.

All six velocity components are determined only if L has full column rank:

$$
\operatorname{rank}(L)=6
$$

Each feature gives two rows, so at least 3 features are needed (the code
requires N >= 3); 3 or more features can still be degenerate (for example,
nearly collinear points).

### Singular Values

$$
L=U\Sigma V^T,
\qquad
\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_6\ge0
$$

### Checks Applied

Numerical rank: singular values above a relative tolerance,

$$
\operatorname{rank}(L)=\#\{\,k:\sigma_k>10^{-6}\,\sigma_1\,\}=6
$$

Condition number:

$$
\kappa(L)=\frac{\sigma_{\max}}{\sigma_{\min}}\le1000
$$

Non-finite singular values, rank < 6, or kappa > 1000 make
`compute_camera_velocity` raise; the step then outputs zero velocity with
valid = False and resets the EMA (Section 20).

The condition number is computed on L as is. Its translational columns
(units 1/m) and rotational columns (dimensionless) are not rescaled, so the
1000 threshold depends on the working depth range; it is a safety check, not
a unit-independent measure.

---

## 16. Moore-Penrose Pseudoinverse

L is 2N x 6. For N > 3 it is rectangular. For N = 3 and full rank it
is square and its pseudoinverse equals its ordinary inverse. In both cases,
the code uses the pseudoinverse:

$$
L^+=V\Sigma^+U^T\in\mathbb{R}^{6\times2N},
\qquad
\sigma_k^+=
\begin{cases}
1/\sigma_k & \sigma_k>10^{-6}\sigma_1\\
0 & \text{otherwise}
\end{cases}
$$

computed with `torch.linalg.pinv(L, rtol=1e-6)`. After the rank check all six
singular values pass the tolerance.

For L v = b, v = L^+ b minimizes ||L v - b||_2 (and has minimum norm among
minimizers when L is rank-deficient). With full column rank

$$
L^+=(L^TL)^{-1}L^T
$$

but the code uses the SVD form, which avoids forming L^T L (that would square
the condition number).

---

## 17. IBVS Control Law

Code: `ibvs/controller.py`, `compute_camera_velocity`.

ViT-VS paper: Section III-C, Equation 6.

The desired features are fixed, so

$$
\dot e=\dot s=L\,v_c
$$

Imposing an exponential decrease of the error,

$$
\dot e=-\lambda e,
\qquad
\lambda>0
$$

gives L v_c = -lambda e, solved in the least-squares sense:

$$
\boxed{v_c=-\lambda\,L^+e},
\qquad
\lambda=0.03
$$

Dimensions:

$$
(6,1)=(6,2N)(2N,1),
\qquad
\text{e.g. }(6,48)(48,1)\text{ for }N=24
$$

With the exact L, the closed loop is

$$
\dot e=-\lambda LL^+e
$$

LL^+ projects onto the column space of L. For a fixed projector, as in a
local linearization, the component of e in that space decays as
e^{-lambda t} and the orthogonal component is unchanged. With more than
three features, only the component in the current column space is acted
on instantaneously. The projector can change with the image and depth, so
the fixed-projector result alone does not establish convergence.

In practice convergence also depends on correct matches, depth accuracy,
calibration, the control rate, and how well the arm follows the command. The
result is checked for finiteness before it is returned.

IBVS math (normalized points, depths, e, L, pseudoinverse, v_c) runs in
float64 on the CPU.

---

## 18. Velocity Limits

Code: `ibvs/controller.py`, `limit_camera_velocity`.

The raw velocity is scaled by one common factor so that the linear and
angular norms stay within limits:

$$
s_{\mathrm{lim}}=\min\left(1,\ \frac{v_{\max}}{\|v\|_2},\ \frac{\omega_{\max}}{\|\omega\|_2}\right),
\qquad
v_c^{\mathrm{lim}}=s_{\mathrm{lim}}\,v_c
$$

with v_max = 0.05 m/s and w_max = 0.2 rad/s (placeholders, to be set with the
robot side). A ratio is only taken when the corresponding norm exceeds its
limit.

Because all six components are multiplied by the same factor, the direction
of the twist is kept. The reference code clips each component separately,
which can change the direction.

The limit is applied before the EMA (Section 20). The EMA output is a convex
combination of limited vectors (the first EMA output is itself a limited
vector), and by the triangle inequality

$$
\|\alpha a+(1-\alpha)b\|\le\alpha\|a\|+(1-\alpha)\|b\|\le\max(\|a\|,\|b\|)
$$

so the smoothed command also respects both limits.

---

## 19. Convergence Criterion

Code: `IBVSPipeline._apply_goal_and_ema`, `IBVSPipeline.median_patch_error`.

Convergence is judged in the image, after the velocity limit and before the
EMA. For each matched feature k with valid depth, the pixel offset between
its current and desired native positions is expressed in patches per axis:

$$
\delta_k=
\left(
\frac{u_k-u_k^*}{14\,W/308},\ 
\frac{v_k-v_k^*}{14\,H/308}
\right),
\qquad
d_k=\|\delta_k\|_2
$$

One patch is 29.1 x 21.8 px at 640 x 480. The frame's error is

$$
d_{\mathrm{med}}=\operatorname{median}_k\,d_k
$$

In the main program, `--forgiving-margin` enables this check. If d_med is at
most 1.5 patches, a counter increases. An above-threshold measurement resets
the counter to zero. At 5 consecutive valid frames within the margin, the step
reports convergence, outputs zero velocity, and clears the EMA state. The
default run still displays the patch error and leaves this stop disabled.

The threshold of 1.5 patches (43.6 px horizontally, 32.7 px vertically)
also accepts a one-patch diagonal offset; it is forgiving for hand tests and
is expected to be tightened on the arm. The median makes the test robust to
a few wrong matches.

The reference code judges convergence from ground-truth pose error in
simulation. The physical runner has no ground-truth pose input.

---

## 20. Velocity Stabilization and Stop Behaviour

Code: `ibvs/controller.py` (`velocity_stabilization`), `IBVSPipeline.step`.

ViT-VS paper: Section III-D, Equation 9.

The random match selection (Section 6) and depth noise change the computed
velocity from frame to frame. An exponential moving average smooths it:

$$
v_t=\alpha\,v_t^{\mathrm{new}}+(1-\alpha)\,v_{t-1},
\qquad
0<\alpha\le1,
\qquad
\alpha=0.8
$$

where v_t^new is the limited velocity of this frame and v_{t-1} the previous
smoothed output. alpha is the weight of the newest sample: alpha = 1 means no
smoothing; smaller alpha smooths more and responds more slowly. The EMA has
no time constant, so its physical response time depends on the loop rate.

### State Handling

- The first valid velocity after a reset passes through unsmoothed
  (v_t = v_t^new), as in the reference code.
- A failed calculation on a fresh frame or a new desired image resets the
  EMA and goal counter. Convergence clears the EMA. Starting a new run
  resets both as well as the freshness check.
- Failure means any of: fewer than 3 matches, fewer than 3 features with
  valid depth, invalid L (rank, condition, non-finite values) or a
  non-finite velocity. The output is then zero velocity with valid = False
  and a reason; the zero bypasses the EMA. A zero velocity from a failure is
  never reported as convergence.
- Stale frame: if the frame number is not newer than the last processed
  one, the step outputs zero velocity with valid = False but keeps the EMA
  state and the convergence counter, since nothing new was measured.

### Optional Velocity Deadband

After EMA, the code compares the smoothed linear and angular speed norms
with their thresholds in m/s and rad/s. If either threshold is enabled and
both norms are at or below their respective thresholds, the outgoing
six-component command is zero. That result stays valid and the EMA
retains the smoothed value as history. Both thresholds default to zero,
which disables this check.

---

## 21. Initial Rotation Compensation

Code: `vision/init_rot_compensation.py` (`estimate_initial_rotation`),
`IBVSPipeline.estimate_rotation`.

ViT-VS paper: Section III-B, Equation 4.

DINOv2 features are not rotation invariant, so a large initial roll about the
optical axis can produce wrong matches. Before servoing, the runner tests
four digital rotations of the current image unless started with
`--no-rotation`.

### Candidates

The current image is preprocessed to 308 x 308 (Section 2) and rotated with
`torch.rot90` on the image axes, k in (0, 1, 2, -1) (k = -1 is the same as
k = 3). Positive k rotates the displayed image counter-clockwise. Each k
corresponds to a camera rotation about +z:

$$
\theta\in\{0^\circ,\ 90^\circ,\ 180^\circ,\ -90^\circ\}
$$

with positive theta = clockwise when seen from behind the camera
(right-hand rule about +z), which turns the image content counter-clockwise.
The sign was checked by hand: rolling the camera counter-clockwise from the
desired view gives +90, i.e. the arm should roll it back clockwise.

### Score

For each candidate, binned descriptors (same features as the main loop) are
matched to the cached desired descriptors with exact mutual nearest
neighbours (Section 6), with no similarity threshold or random sampling in
the main runner. With background masking enabled, the current patch mask
rotates with its candidate and both masks restrict the eligible pairs.
With mutual set M_theta and forward scores a_i:

$$
J(\theta)=
\begin{cases}
\dfrac{1}{|\mathcal M_\theta|}\displaystyle\sum_{i\in\mathcal M_\theta}a_i^{\theta} & |\mathcal M_\theta|\ge24\\[2ex]
-\infty & \text{otherwise}
\end{cases}
$$

$$
\theta^*=\arg\max_{\theta}J(\theta)
$$

If every candidate is -inf, the estimate fails. The margin J(theta*) minus
the second-best finite score is shown to the user (infinite if only one
candidate is finite) as a measure of how clear the choice is. The arm is then
asked to rotate the camera by theta* about its optical axis when theta* is
nonzero. The live runner waits for the Pi's acknowledgment. Dry run waits
for manual confirmation.

### Known Limitation

The image is squashed to a square before rot90. For the +-90 deg candidates
the horizontal and vertical squash factors (308/640 and 308/480) swap axes,
so the rotated content is stretched by 640/480 = 4/3 along one axis compared
with what a real 90 deg camera roll would produce, so the four candidates are
not compared on equal terms.

---

## 22. Camera-to-Robot Integration

The laptop sends v_c at the optical center over TCP. The Pi uses
`ArmKinematics.get_jacobian()` to compute a camera-frame Jacobian at the
current commanded joint configuration. The robot tool transform accounts
for the 15 mm camera offset along the final DH frame's +Z and the +90°
mount rotation about that axis. The frame-change formulas below describe
the geometry. The Pi controller uses the resulting camera-frame Jacobian
directly. [Physical-arm handoff](PHYSICAL_ARM.md)

### Rotating the Twist

For the same reference point, with R_bc rotating camera-frame vectors into
the base frame:

$$
v_b=R_{bc}\,v,
\qquad
\omega_b=R_{bc}\,\omega
$$

### Change of Reference Point

For points C and E on the same rigid body, in a common frame:

$$
v_E=v_C+\omega\times(p_E-p_C)
$$

Changing axes and changing the reference point are different operations.

### Robot Jacobian

For m joints,

$$
v=J(q)\,\dot q,
\qquad
J(q)\in\mathbb{R}^{6\times m}
$$

With five joints, J has shape 6×5 and rank at most five. The arm can only
approximate an arbitrary six-component twist. The Pi uses damped least squares:

$$
\dot q=J^T(JJ^T+\mu^2 I_6)^{-1}v_c,
\qquad
\mu=0.05
$$

`RobotController.camera_velocity_to_joint_velocity()` solves the
linear system directly. The controller limits joint velocity, blocks steps
farther into a servo limit, integrates the joint targets over the loop time,
and clamps the resulting targets in calibrated servo coordinates. The
commanded joint state provides no measurement of the actual arm pose.

---

## 23. Tensor Shape Summary

In code order for one step. M <= 24 selected matches; M' <= M after the
depth filter.

| Stage | Quantity | Shape, dtype, device |
|---|---|---|
| Preprocess | Model input | (1, 3, 308, 308) float32, model device |
| Extract | Block-11 patch tokens | (1, 484, 384) |
| Bin | Binned descriptors (beta = 1) | (1, 484, 3456) |
| Match | Similarity matrix | (484, 484) |
| Mask | Optional desired and current patch eligibility | (484,) bool each |
| Match | Forward / reverse / round-trip indices | (484,) each |
| Match | Cyclical distance D | (484,) |
| Match | Selected desired / current indices, scores | (M,) each |
| patch2grid | Patch rows, columns | (M,) each |
| grid2pixel | Centers in the 308 x 308 image | (M, 2) |
| resized2original | Native pixels, 640 x 480 | (M, 2) float32, moved to CPU |
| Depth | Current depths, meters (0 = invalid) | (M,) float32, CPU |
| Normalize | Desired / current normalized points | (M, 2) float64, CPU |
| Depth filter | Valid mask | (M,) bool |
| Depth filter | Valid points, depths | (M', 2), (M',) float64 |
| Error | e | (2M', 1) float64 |
| Interaction matrix | L | (2M', 6) float64 |
| Controller | L^+ | (6, 2M') |
| Controller | v_c | (6, 1) float64 |
| Limit | v_c^lim | (6, 1) |
| Goal check | Median patch error | scalar |
| EMA | Smoothed velocity | (6, 1) float64, CPU |
| Deadband | Outgoing command | (6, 1) float64, CPU |

---

## 24. Pipeline Summary

One call to `IBVSPipeline.step`, in code order.

Freshness: if the frame number is not newer than the last one, output zero
(stale frame) and stop here.

### 1. Extract and Bin

$$
F_d=B(\Phi(I_d))\ \text{(cached)},
\qquad
F_c=B(\Phi(I_c)),
\qquad
F\in\mathbb{R}^{484\times3456}
$$

### 2. Match

$$
S=\hat F_d\hat F_c^T,
\qquad
j(i)=\arg\max_jS_{ij},
\qquad
k(j)=\arg\max_iS_{ij}
$$

$$
\mathcal M=\{i:k(j(i))=i\},
\qquad
\text{random }M=\min(24,|\mathcal M|)\text{ pairs}
$$

### 3. Patch to Native Pixel

$$
r=\left\lfloor i/22\right\rfloor,\ c=i\bmod22,
\qquad
u'=14c+6.5,\ v'=14r+6.5
$$

$$
u=(u'+0.5)\frac{640}{308}-0.5,
\qquad
v=(v'+0.5)\frac{480}{308}-0.5
$$

### 4. Depth (current image)

$$
Z_k=\texttt{get\_distance}(\operatorname{round}(u_k),\operatorname{round}(v_k))
$$

### 5. Normalize

$$
x=\frac{u-c_x}{f_x},
\qquad
y=\frac{v-c_y}{f_y}
$$

### 6. Depth Filter

$$
\text{keep }k\text{ if }0.3\le Z_k\le1.0\text{ m};\quad\text{fail if fewer than 3 remain}
$$

### 7. Error and Interaction Matrix

$$
e=s-s^*,
\qquad
L=L_e(s,Z)
$$

### 8. Control Law (with rank 6 and kappa <= 1000 checks)

$$
v_c=-\lambda L^+e,
\qquad
\lambda=0.03
$$

### 9. Limit

$$
v_c\leftarrow\min\left(1,\frac{0.05}{\|v\|},\frac{0.2}{\|\omega\|}\right)v_c
$$

### 10. Patch Error and Optional Goal Check

The pipeline records the median patch error for diagnostics. The following
stop condition applies in the main runner only with `--forgiving-margin`.

$$
\operatorname{median}_k d_k\le1.5\text{ patches for 5 frames}
\ \Rightarrow\
\text{converged},\ v=0,\ \text{EMA cleared}
$$

### 11. EMA

$$
v_t=\alpha v_c+(1-\alpha)v_{t-1},
\qquad
\alpha=0.8\quad(v_t=v_c\text{ on the first valid frame})
$$

### 12. Optional Deadband

The outgoing command is zero when the deadband is enabled and both
smoothed speed norms are within their thresholds. See Section 20.

### Output

$$
v_t=\begin{bmatrix}v_x&v_y&v_z&\omega_x&\omega_y&\omega_z\end{bmatrix}^T
$$

in m/s and rad/s, camera optical frame, at the optical center. The outgoing
command uses the smoothed twist or zero on convergence, an invalid result,
or a deadband hit. A calculation failure on a fresh frame clears the EMA.

---

## 25. ViT-VS Paper Equation Reference

| Paper equation | Description | Section here | Used in the code |
|---|---|---|---|
| Equation 1 | Forward feature matching | 6 | Yes |
| Equation 2 | Reverse feature matching | 6 | Yes |
| Equation 3 | Cyclical distance | 7 | Computed; only D = 0 used |
| Equation 4 | Initial rotation compensation | 21 | Yes, digital rotations |
| Equation 5 | Feature error | 12 | Yes |
| Equation 6 | IBVS control law | 17 | Yes |
| Equation 7 | Per-feature interaction matrix | 14 | Yes |
| Equation 8 | Stacked interaction matrix | 14 | Yes |
| Equation 9 | Exponential moving average | 20 | Yes |

---

## 26. Deviations from the Reference Implementation

Compared with AlessandroScherl/ViT-VS @ 9ff58d8:

- Patch centers are mapped with exact half-pixel scaling (Section 10); the
  reference uses idx * 14 + 7, rounded (about 0.5 px difference).
- Normalized coordinates use the camera's calibrated intrinsics (Section 8);
  the reference uses c_x = W/2, c_y = H/2.
- Features with missing or out-of-range depth are dropped (Section 11); the
  reference sets their depth to 100 m. The accepted range here is
  0.3 to 1.0 m.
- The velocity is limited by its linear and angular norms with one common
  scale (Section 18); the reference clips each component at 1.0.
- L must have rank 6 and condition number <= 1000 (Section 15); any failure
  gives zero velocity and resets the EMA.
- The optional goal check uses median matched-feature distance within 1.5
  patches for 5 valid frames (Section 19). The reference judges convergence
  from ground-truth pose error in simulation.
- The initial rotation is scored on digitally rotated images using all
  mutual matches (Section 21), and a candidate needs at least 24 mutual
  matches; the reference moves its simulated camera to each candidate and
  uses 48 pairs.
- A stale frame (frame number not newer than the last) gives zero velocity
  but keeps the EMA and convergence counter (Section 20).
- Optional HSV masking restricts patch matching (Sections 6 and 21), and
  the optional velocity deadband zeroes small smoothed commands (Section 20).

---

## 27. References

### ViT-VS

Scherl et al. ViT-VS: On the Applicability of Pretrained Vision Transformer
Features for Generalizable Visual Servoing.

https://arxiv.org/abs/2503.04545

Reference code: https://github.com/AlessandroScherl/ViT-VS (commit 9ff58d8).

### Visual Servo Control

Chaumette and Hutchinson. Visual Servo Control, Part I: Basic Approaches.
IEEE Robotics and Automation Magazine, 2006.

### DINOv2

https://github.com/facebookresearch/dinov2

### OpenCV Camera Calibration

https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html

### RealSense Projection Geometry

https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0

### PyTorch Linear Algebra

https://docs.pytorch.org/docs/stable/linalg.html
