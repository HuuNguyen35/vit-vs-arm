
# ViT-VS Mathematical Reference

## 1. Mathematical Conventions

### Image Coordinates

- u: Horizontal pixel coordinate.
- v: Vertical pixel coordinate.
- u increases toward the right.
- v increases downward.
- Image indexing begins at zero.

### Camera Optical Coordinate Frame

- X: Right.
- Y: Down.
- Z: Forward.

Physical camera coordinates are expressed in meters.

### Symbols

| Symbol | Description |
|---|---|
| H | Original image height |
| W | Original image width |
| H' | Resized image height |
| W' | Resized image width |
| p | Patch size |
| G_h | Patch-grid height |
| G_w | Patch-grid width |
| P | Number of desired patches |
| Q | Number of current patches |
| D | Feature descriptor dimension |
| N | Number of valid feature correspondences |
| K | Camera intrinsic matrix |
| Z | Axial camera depth |
| e | Spatial feature error |
| L | Interaction matrix |
| v_c | Camera velocity |
| lambda | IBVS controller gain |
| alpha | Velocity smoothing factor |

---

## 2. Image Preprocessing

Lab 1.

### Pixel Intensity Scaling

An unsigned 8-bit image has pixel values in:

$$
I \in [0,255]
$$

Convert to floating point and scale:

$$
I_f = \frac{I}{255}
$$

Result:

$$
I_f \in [0,1]
$$

### ImageNet Channel Normalization

For each RGB channel:

$$
I_{\mathrm{norm},c}
=
\frac{I_{f,c}-\mu_c}{\sigma_c}
$$

ImageNet mean:

$$
\mu =
\begin{bmatrix}
0.485 & 0.456 & 0.406
\end{bmatrix}
$$

ImageNet standard deviation:

$$
\sigma =
\begin{bmatrix}
0.229 & 0.224 & 0.225
\end{bmatrix}
$$

This operation normalizes image intensity distributions.

It is different from:

- Descriptor L2 normalization.
- Camera coordinate normalization.

### Tensor Shape Transformation

    OpenCV image:       (H, W, 3)
    Tensor image:       (3, H, W)
    Resized tensor:     (3, 308, 308)
    Batched input:      (1, 3, 308, 308)

---

## 3. DINOv2 Patch Geometry

Lab 2.

### Patch Grid Dimensions

For a model image with height H' and width W',
and patch size p:

$$
G_h = \frac{H'}{p}
$$

$$
G_w = \frac{W'}{p}
$$

The number of patches is:

$$
P = G_hG_w
$$

For the initial configuration:

$$
H'=W'=308
$$

$$
p=14
$$

Therefore:

$$
G_h=G_w=\frac{308}{14}=22
$$

$$
P=22\times22=484
$$

DINOv2 ViT-S/14 produces raw patch embeddings with:

$$
D=384
$$

Raw descriptor tensor:

$$
F\in\mathbb{R}^{484\times384}
$$

### Flattened Patch Index

Given a zero-based flattened patch index i:

$$
r=\left\lfloor\frac{i}{G_w}\right\rfloor
$$

$$
c=i\bmod G_w
$$

Where:

- r is the patch row.
- c is the patch column.

Reverse conversion:

$$
i=rG_w+c
$$

### Patch Center Coordinates

For zero-based pixel-center coordinates:

$$
u'=cp+\frac{p-1}{2}
$$

$$
v'=rp+\frac{p-1}{2}
$$

For patch size 14:

$$
\frac{14-1}{2}=6.5
$$

Example:

First patch:

$$
(r,c)=(0,0)
$$

$$
(u',v')=(6.5,6.5)
$$

Last patch in a 22 x 22 grid:

$$
(r,c)=(21,21)
$$

$$
(u',v')=(300.5,300.5)
$$

Patch centers are representative feature locations.

The true corresponding physical surface point may lie
elsewhere within the patch.

### Related Functions

- patch2grid()
- grid2pixel()

---

## 4. Principal Component Analysis

Lab 3.

PCA is used for feature visualization and diagnostics.

It is not required for the core IBVS pipeline.

Let the descriptor matrix be:

$$
F\in\mathbb{R}^{P\times D}
$$

### Feature Mean

$$
\mu_F=\frac{1}{P}\sum_{i=1}^{P}F_i
$$

### Centered Feature Matrix

$$
F_c=F-\mu_F
$$

### Singular Value Decomposition

$$
F_c=U\Sigma V^T
$$

Where:

- U contains left singular vectors.
- Sigma contains singular values.
- V contains right singular vectors.

### PCA Projection

Using the first k principal components:

$$
Y=F_cV_k
$$

For RGB visualization:

$$
k=3
$$

Therefore:

$$
Y\in\mathbb{R}^{484\times3}
$$

### Explained Variance

For singular value sigma_i:

$$
\lambda_i=\frac{\sigma_i^2}{P-1}
$$

Explained variance ratio:

$$
R_i=
\frac{\lambda_i}
{\sum_j\lambda_j}
$$

The denominator should represent total feature variance,
not just the retained three principal components.

### Min-Max Normalization

For visualization:

$$
Y_{\mathrm{norm}}=
\frac{Y-Y_{\min}}
{Y_{\max}-Y_{\min}}
$$

A small positive denominator floor should be used to
avoid division by zero.

### Visualization Shape

    PCA features:       (484, 3)
    Spatial PCA grid:   (22, 22, 3)
    Display image:      RGB feature map

Different PCA bases may produce different colors for
similar features.

Use a shared PCA basis when directly comparing feature
maps across images.

### Related Functions

- torch.pca_lowrank()
- Tensor.mean()
- Tensor.min()
- Tensor.max()
- Tensor.clamp_min()
- Tensor.reshape()

---

## 5. Cosine Similarity

Lab 4.

ViT-VS paper: Section III-A, Equation 1.

Let the desired feature descriptors be:

$$
F_d\in\mathbb{R}^{P\times D}
$$

Let the current feature descriptors be:

$$
F_c\in\mathbb{R}^{Q\times D}
$$

### L2 Norm

For a descriptor f:

$$
\|f\|_2=
\sqrt{\sum_{k=1}^{D}f_k^2}
$$

### Descriptor Normalization

$$
\hat{f}=\frac{f}{\|f\|_2}
$$

After normalization:

$$
\|\hat{f}\|_2=1
$$

Zero or nearly zero descriptors require validity handling.

### Cosine Similarity

For two feature descriptors:

$$
\operatorname{CoSim}(a,b)
=
\frac{a^Tb}{\|a\|_2\|b\|_2}
$$

Using normalized descriptors:

$$
\operatorname{CoSim}(a,b)=\hat{a}^T\hat{b}
$$

Range:

$$
-1\leq\operatorname{CoSim}(a,b)\leq1
$$

Interpretation:

- 1: Identical direction.
- 0: Orthogonal directions.
- -1: Opposite directions.

### Pairwise Similarity Matrix

$$
S=\hat{F}_d\hat{F}_c^T
$$

Tensor dimensions:

$$
(P,D)(D,Q)=(P,Q)
$$

For the initial configuration:

$$
(484,384)(384,484)=(484,484)
$$

Element S_ij represents the similarity between desired
patch i and current patch j.

### Related Functions

- torch.nn.functional.normalize()
- Matrix multiplication using @
- Tensor.T

---

## 6. Forward and Reverse Correspondence Matching

Lab 5.

ViT-VS paper: Section III-A, Equations 1 and 2.

### Forward Correspondence

For desired patch i, find the current patch with the
largest cosine similarity:

$$
j(i)=\arg\max_j S_{ij}
$$

Forward similarity score:

$$
a_i=\max_j S_{ij}
$$

PyTorch operation:

    best_scores, best_indices = S.max(dim=1)

Output shapes:

    best_scores:   (P,)
    best_indices:  (P,)

### Reverse Correspondence

For current patch j, find the desired patch with the
largest cosine similarity:

$$
k(j)=\arg\max_i S_{ij}
$$

PyTorch operation:

    reverse_scores, reverse_indices = S.max(dim=0)

Output shapes:

    reverse_scores:   (Q,)
    reverse_indices:  (Q,)

### Exact Mutual Consistency

A forward correspondence is mutually consistent if:

$$
k(j(i))=i
$$

The round-trip correspondence must return to the
original desired patch.

### Similarity Threshold

For a threshold tau:

$$
a_i\geq\tau
$$

The value 0.8 may be used for an illustrative exercise.

It is not a validated production threshold and should not
be confused with the paper's cyclical-distance threshold.

### Validity Condition

A simplified valid correspondence satisfies:

$$
\operatorname{valid}(i)=
(a_i\geq\tau)
\land
(k(j(i))=i)
$$

Boolean masks must preserve the association between
desired indices, current indices, and scores.

### Related Functions

- Tensor.max()
- torch.arange()
- Integer tensor indexing.
- Boolean tensor indexing.
- Element-wise logical AND.

---

## 7. Cyclical Distance

Lab 5, supplementary.

ViT-VS paper: Section III-A, Equation 3.

Exact mutual matching requires the round-trip patch to
return to the original index.

The paper additionally uses a spatial cyclical-distance
metric.

Let the desired patch-grid coordinate function be:

$$
g(i)=(r_i,c_i)
$$

Let the round-trip desired patch be:

$$
i'=k(j(i))
$$

The Euclidean cyclical distance is:

$$
d_i=\|g(i)-g(i')\|_2
$$

Expanded:

$$
d_i=
\sqrt{(r_i-r_{i'})^2+(c_i-c_{i'})^2}
$$

The paper defines a negative distance score:

$$
D_i=-d_i
$$

Interpretation:

- D_i = 0: Perfect round-trip consistency.
- More negative D_i: Greater spatial inconsistency.

Do not calculate cyclical distance using only differences
between flattened patch indices.

The paper implementation additionally uses score
normalization and selection procedures that must be
verified against the upstream code.

The initial exact mutual matching implementation is a
simplification of the paper.

---

## 8. Camera Projection

Lab 6.

### Coordinate Systems

World coordinates:

$$
P_w=
\begin{bmatrix}
X_w\\
Y_w\\
Z_w
\end{bmatrix}
$$

Camera coordinates:

$$
P_c=
\begin{bmatrix}
X_c\\
Y_c\\
Z_c
\end{bmatrix}
$$

Normalized image coordinates:

$$
s=
\begin{bmatrix}
x\\
y
\end{bmatrix}
$$

Pixel coordinates:

$$
m=
\begin{bmatrix}
u\\
v
\end{bmatrix}
$$

### Extrinsic Transformation

The transformation from the world frame to the camera
frame is:

$$
P_c=RP_w+t
$$

Where:

$$
R\in\mathbb{R}^{3\times3}
$$

$$
t\in\mathbb{R}^{3\times1}
$$

Using homogeneous world coordinates:

$$
\begin{bmatrix}
X_c\\
Y_c\\
Z_c
\end{bmatrix}
=
[R\mid t]
\begin{bmatrix}
X_w\\
Y_w\\
Z_w\\
1
\end{bmatrix}
$$

The extrinsic transformation preserves the physical 3D
nature of the point.

### Perspective Division

$$
x=\frac{X_c}{Z_c}
$$

$$
y=\frac{Y_c}{Z_c}
$$

In homogeneous normalized image coordinates:

$$
\begin{bmatrix}
x\\
y\\
1
\end{bmatrix}
=
\frac{1}{Z_c}
\begin{bmatrix}
X_c\\
Y_c\\
Z_c
\end{bmatrix}
$$

Perspective division requires positive nonzero depth for
a visible point in front of the camera.

Normalized coordinates are dimensionless.

Perspective division preserves the viewing ray but loses
absolute depth information.

### Camera Intrinsic Matrix

Assuming zero skew:

$$
K=
\begin{bmatrix}
f_x&0&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix}
$$

Where:

- fx: Horizontal focal length in pixels.
- fy: Vertical focal length in pixels.
- cx: Horizontal principal point in pixels.
- cy: Vertical principal point in pixels.

### Intrinsic Transformation

$$
\begin{bmatrix}
u\\
v\\
1
\end{bmatrix}
=
K
\begin{bmatrix}
x\\
y\\
1
\end{bmatrix}
$$

Expanding:

$$
u=f_xx+c_x
$$

$$
v=f_yy+c_y
$$

### Complete Camera Projection

$$
Z_c
\begin{bmatrix}
u\\
v\\
1
\end{bmatrix}
=
K[R\mid t]
\begin{bmatrix}
X_w\\
Y_w\\
Z_w\\
1
\end{bmatrix}
$$

The full transformation chain is:

    World coordinates
          |
          v
    Extrinsic transformation
          |
          v
    3D camera coordinates
          |
          v
    Perspective division
          |
          v
    Normalized image coordinates
          |
          v
    Intrinsic transformation
          |
          v
    Pixel coordinates

These equations assume an undistorted pinhole camera.

---

## 9. Pixel Coordinate Normalization

Lab 6.

ViT-VS paper: Section III-C, Equations 5 and 7.

Given native pixel coordinates:

$$
m=
\begin{bmatrix}
u\\
v
\end{bmatrix}
$$

Apply the inverse intrinsic transformation:

$$
\begin{bmatrix}
x\\
y\\
1
\end{bmatrix}
=
K^{-1}
\begin{bmatrix}
u\\
v\\
1
\end{bmatrix}
$$

For an undistorted zero-skew pinhole camera:

$$
x=\frac{u-c_x}{f_x}
$$

$$
y=\frac{v-c_y}{f_y}
$$

These equations are equivalent to explicitly multiplying
by the inverse intrinsic matrix.

No matrix inversion is necessary when using the expanded
scalar equations.

### Physical Interpretation

The normalized coordinate represents a viewing ray:

$$
r=
\begin{bmatrix}
x\\
y\\
1
\end{bmatrix}
$$

It does not provide a unique physical 3D point.

Every point of the form:

$$
P_c=Zr
$$

for positive Z lies along the same viewing ray.

### Example

Hypothetical intrinsics:

$$
K=
\begin{bmatrix}
600&0&320\\
0&600&240\\
0&0&1
\end{bmatrix}
$$

Pixel point:

$$
(u,v)=(440,180)
$$

Normalized coordinates:

$$
x=\frac{440-320}{600}=0.2
$$

$$
y=\frac{180-240}{600}=-0.1
$$

Result:

$$
(x,y)=(0.2,-0.1)
$$

Actual camera intrinsics must be retrieved from the active
RealSense stream rather than hardcoded from this example.

### Related Function

- pixel2normalized()

---

## 10. Image Resize Geometry

Lab 6.

DINOv2 features are extracted from resized images.

Their patch-center coordinates are not automatically
expressed in the original camera pixel geometry.

Let:

- W and H be original image dimensions.
- W' and H' be resized image dimensions.

### Forward Scaling Factors

$$
s_x=\frac{W'}{W}
$$

$$
s_y=\frac{H'}{H}
$$

### Forward Resize Mapping

Using the half-pixel center convention:

$$
u'=s_x(u+0.5)-0.5
$$

$$
v'=s_y(v+0.5)-0.5
$$

### Inverse Resize Mapping

$$
u=(u'+0.5)\frac{W}{W'}-0.5
$$

$$
v=(v'+0.5)\frac{H}{H'}-0.5
$$

### Simplified Approximation

The initial learning exercise used:

$$
u\approx u'\frac{W}{W'}
$$

$$
v\approx v'\frac{H}{H'}
$$

The half-pixel form is preferred for the selected
full-frame resize convention.

Cropping, padding, rectification, or a different resize
sampling convention requires a corresponding transform.

### Method A: Transform Pixel Coordinates

Map model coordinates to native camera coordinates:

$$
(u',v')\rightarrow(u,v)
$$

Then use the original camera intrinsics:

$$
x=\frac{u-c_x}{f_x}
$$

$$
y=\frac{v-c_y}{f_y}
$$

This is the selected approach for our project.

Advantages:

- Original camera calibration is preserved.
- Native coordinates are available for depth lookup.
- Only selected feature points need transformation.
- No image reconstruction is necessary.

### Method B: Transform Camera Intrinsics

Instead of transforming pixel coordinates, adjust the
intrinsic matrix to the resized image geometry.

$$
f'_x=s_xf_x
$$

$$
f'_y=s_yf_y
$$

$$
c'_x=s_x(c_x+0.5)-0.5
$$

$$
c'_y=s_y(c_y+0.5)-0.5
$$

The resized intrinsic matrix becomes:

$$
K'=
\begin{bmatrix}
f'_x&0&c'_x\\
0&f'_y&c'_y\\
0&0&1
\end{bmatrix}
$$

Normalized coordinates:

$$
x=\frac{u'-c'_x}{f'_x}
$$

$$
y=\frac{v'-c'_y}{f'_y}
$$

### Equivalence of Both Methods

Define the resize transformation:

$$
A=
\begin{bmatrix}
s_x&0&\frac{s_x-1}{2}\\
0&s_y&\frac{s_y-1}{2}\\
0&0&1
\end{bmatrix}
$$

The resized pixel coordinates satisfy:

$$
m'=Am
$$

The resized intrinsic matrix is:

$$
K'=AK
$$

Therefore:

$$
K'^{-1}m'
=
(AK)^{-1}Am
$$

$$
=K^{-1}A^{-1}Am
$$

$$
=K^{-1}m
$$

Both methods recover the same normalized viewing ray
when the transformations are consistent.

Changing DINOv2 resolution does not change the original
camera intrinsic matrix.

However, changing model resolution may change which
patch centers and correspondences are selected.

### Related Functions

- resized2original()
- pixel2normalized()
- patches2normalized()

---

## 11. Spatial Feature Error

Labs 5 and 6.

ViT-VS paper: Section III-C, Equation 5.

For N matched features:

### Desired Feature Vector

$$
s^*=
\begin{bmatrix}
x_1^*\\
y_1^*\\
x_2^*\\
y_2^*\\
\vdots\\
x_N^*\\
y_N^*
\end{bmatrix}
$$

### Current Feature Vector

$$
s=
\begin{bmatrix}
x_1\\
y_1\\
x_2\\
y_2\\
\vdots\\
x_N\\
y_N
\end{bmatrix}
$$

### Feature Error

$$
e=s-s^*
$$

Expanded:

$$
e=
\begin{bmatrix}
x_1-x_1^*\\
y_1-y_1^*\\
x_2-x_2^*\\
y_2-y_2^*\\
\vdots\\
x_N-x_N^*\\
y_N-y_N^*
\end{bmatrix}
$$

Dimensions:

$$
e\in\mathbb{R}^{2N\times1}
$$

The normalized feature error is dimensionless.

### PyTorch Implementation

    error = (
        current_normalized - desired_normalized
    ).reshape(-1, 1)

### Pixel Error Versus Normalized Error

Pixel error:

$$
e_{\mathrm{pixel}}=
\begin{bmatrix}
u-u^*\\
v-v^*
\end{bmatrix}
$$

Normalized error:

$$
e_{\mathrm{normalized}}=
\begin{bmatrix}
x-x^*\\
y-y^*
\end{bmatrix}
$$

When both images share the same calibrated geometry:

$$
x-x^*=\frac{u-u^*}{f_x}
$$

$$
y-y^*=\frac{v-v^*}{f_y}
$$

When their geometries differ, normalize each endpoint
independently before calculating the error.

The normalized-coordinate interaction matrix must be used
with normalized-coordinate error.

### Error Ordering

The required ordering is:

    [dx1, dy1, dx2, dy2, ..., dxN, dyN]^T

This ordering must match the interaction matrix rows.

### Related Function

- compute_feature_error()

---

## 12. Depth Association

Lab 7.

ViT-VS paper: Section III-C, Equations 6 and 7.

### Axial Depth

The required depth Z is the physical coordinate along
the camera optical axis.

Units:

$$
Z\text{ in meters}
$$

### Raw Depth Conversion

For a raw integer depth measurement d and depth scale s_z:

$$
Z=d\,s_z
$$

Where s_z is measured in meters per raw depth count.

The RealSense get_distance() API already returns a
metric depth value.

Do not apply the depth scale twice.

### Recovering 3D Camera Coordinates

Given normalized image coordinates:

$$
x=\frac{X_c}{Z}
$$

$$
y=\frac{Y_c}{Z}
$$

Then:

$$
X_c=xZ
$$

$$
Y_c=yZ
$$

The complete camera point is:

$$
P_c=
Z
\begin{bmatrix}
x\\
y\\
1
\end{bmatrix}
$$

### Axial Depth Versus Euclidean Range

Euclidean distance from the optical center:

$$
r=\sqrt{X_c^2+Y_c^2+Z^2}
$$

Substituting normalized coordinates:

$$
r=Z\sqrt{x^2+y^2+1}
$$

Therefore, axial depth and Euclidean range are generally
not equal.

The interaction matrix requires axial depth Z.

### Per-Feature Geometry

Every current feature must provide:

$$
(x_i,y_i,Z_i)
$$

Tensor dimensions:

    Normalized features: (N, 2)
    Feature depths:      (N,)

### Validity Conditions

Each depth must satisfy:

$$
Z_i>0
$$

Additionally, it must be:

- Finite.
- Within the operating depth range.
- Associated with the correct physical surface.
- Registered to the current RGB feature.
- Acquired at the appropriate frame time.

The same validity mask must be applied to all paired
desired and current features.

### Related Functions

- get_feature_depths()
- filter_invalid_depth()
- estimate_neighborhood_depth()

---

## 13. Camera Velocity and Rigid-Body Motion

Lab 8.

The camera velocity vector is:

$$
v_c=
\begin{bmatrix}
v_x\\
v_y\\
v_z\\
\omega_x\\
\omega_y\\
\omega_z
\end{bmatrix}
$$

Dimensions:

$$
v_c\in\mathbb{R}^{6\times1}
$$

Linear velocity:

$$
v=
\begin{bmatrix}
v_x\\
v_y\\
v_z
\end{bmatrix}
$$

Angular velocity:

$$
\omega=
\begin{bmatrix}
\omega_x\\
\omega_y\\
\omega_z
\end{bmatrix}
$$

Linear units: meters per second.

Angular units: radians per second.

For a stationary world point observed by a moving camera:

$$
\dot{P}_c=-v-\omega\times P_c
$$

The negative sign appears because a positive camera
translation produces an opposite apparent motion of a
stationary point in camera coordinates.

---

## 14. Interaction Matrix

Lab 8.

ViT-VS paper: Section III-C, Equations 7 and 8.

The interaction matrix relates camera velocity to the
time derivative of normalized image features.

$$
\dot{s}=Lv_c
$$

### Derivation Starting Point

Normalized image coordinates:

$$
x=\frac{X}{Z}
$$

$$
y=\frac{Y}{Z}
$$

Differentiate using the quotient rule:

$$
\dot{x}
=
\frac{\dot{X}Z-X\dot{Z}}{Z^2}
$$

$$
\dot{y}
=
\frac{\dot{Y}Z-Y\dot{Z}}{Z^2}
$$

Equivalent expressions:

$$
\dot{x}
=
\frac{\dot{X}-x\dot{Z}}{Z}
$$

$$
\dot{y}
=
\frac{\dot{Y}-y\dot{Z}}{Z}
$$

Substitute the stationary-point camera motion equation:

$$
\dot{P}_c=-v-\omega\times P_c
$$

### Per-Feature Interaction Matrix

For feature i:

$$
L_i=
\begin{bmatrix}
-\frac{1}{Z_i}
&0
&\frac{x_i}{Z_i}
&x_iy_i
&-(1+x_i^2)
&y_i
\\
0
&-\frac{1}{Z_i}
&\frac{y_i}{Z_i}
&1+y_i^2
&-x_iy_i
&-x_i
\end{bmatrix}
$$

Dimensions:

$$
L_i\in\mathbb{R}^{2\times6}
$$

The feature velocity is:

$$
\begin{bmatrix}
\dot{x}_i\\
\dot{y}_i
\end{bmatrix}
=
L_iv_c
$$

### Translational Components

The first three columns correspond to:

- Translation along camera x.
- Translation along camera y.
- Translation along camera z.

These columns depend on depth.

### Rotational Components

The last three columns correspond to:

- Rotation around camera x.
- Rotation around camera y.
- Rotation around camera z.

These columns depend on normalized image coordinates,
but not on feature depth.

### Complete Interaction Matrix

Stack all per-feature matrices vertically:

$$
L=
\begin{bmatrix}
L_1\\
L_2\\
\vdots\\
L_N
\end{bmatrix}
$$

Dimensions:

$$
L\in\mathbb{R}^{2N\times6}
$$

For 24 valid features:

$$
L\in\mathbb{R}^{48\times6}
$$

### Sign Verification

At the principal point:

$$
x=0,\quad y=0
$$

For pure horizontal camera translation:

$$
\dot{x}=-\frac{v_x}{Z}
$$

A positive camera x translation causes the stationary
feature to move toward the left in the image.

This provides an important implementation sign test.

### Related Function

- compute_interaction_matrix()

---

## 15. Matrix Rank and Observability

Labs 8 and 9.

The interaction matrix has six columns:

$$
L\in\mathbb{R}^{2N\times6}
$$

For all six camera velocity components to be independently
observable, the matrix must have full column rank:

$$
\operatorname{rank}(L)=6
$$

Since each feature contributes two scalar equations,
at least three features are necessary for rank six.

However, three features alone do not guarantee full rank.

Feature arrangement, depth, and geometric degeneracy
also influence rank.

### Singular Values

Let:

$$
L=U\Sigma V^T
$$

Singular values:

$$
\sigma_1\geq\sigma_2\geq\cdots\geq\sigma_6
$$

assuming there are at least six rows.

Small singular values indicate weakly observable
motion directions.

### Condition Number

For a full-column-rank matrix:

$$
\kappa_2(L)=\frac{\sigma_{\max}}{\sigma_{\min}}
$$

A large condition number indicates increased sensitivity
to measurement noise and numerical errors.

The translational and rotational columns have different
physical units.

Meaningful conditioning comparisons require a documented
column scaling or motion weighting convention.

### Related Functions

- torch.linalg.svdvals()
- torch.linalg.matrix_rank()
- validate_interaction_matrix()

---

## 16. Moore-Penrose Pseudoinverse

Lab 9.

The interaction matrix is generally rectangular.

$$
L\in\mathbb{R}^{2N\times6}
$$

Therefore, an ordinary matrix inverse is not generally
defined.

Instead, use the Moore-Penrose pseudoinverse:

$$
L^+\in\mathbb{R}^{6\times2N}
$$

### SVD Representation

$$
L=U\Sigma V^T
$$

The pseudoinverse is:

$$
L^+=V\Sigma^+U^T
$$

The nonzero singular values are inverted:

$$
\sigma_i^+=\frac{1}{\sigma_i}
$$

Singular values below a selected numerical tolerance are
treated as zero rather than inverted.

### Least-Squares Interpretation

For the equation:

$$
Lv=b
$$

The pseudoinverse solution is:

$$
v=L^+b
$$

It minimizes the least-squares residual:

$$
\|Lv-b\|_2
$$

Among equivalent least-squares solutions, it selects the
minimum Euclidean norm solution under the chosen component
scaling.

### Full Column Rank Expression

If L has full column rank:

$$
L^+=(L^TL)^{-1}L^T
$$

This expression should not be implemented using an explicit
matrix inverse without a numerical justification.

SVD-based pseudoinverse or suitable least-squares solvers
are generally preferred.

### Related Functions

- torch.linalg.pinv()
- torch.linalg.lstsq()
- torch.linalg.svdvals()

---

## 17. IBVS Control Law

Lab 9.

ViT-VS paper: Section III-C, Equation 6.

The objective is to reduce the feature error:

$$
e=s-s^*
$$

The desired image features remain constant:

$$
\dot{s}^*=0
$$

Therefore:

$$
\dot{e}=\dot{s}
$$

Using the interaction matrix:

$$
\dot{e}=Lv_c
$$

### Desired Error Dynamics

Choose exponential error reduction:

$$
\dot{e}=-\lambda e
$$

Where:

$$
\lambda>0
$$

The gain lambda has units of inverse seconds.

Combining:

$$
Lv_c=-\lambda e
$$

Applying the pseudoinverse:

$$
v_c=-\lambda L^+e
$$

### Final Control Law

$$
\boxed{
v_c=-\lambda L^+e
}
$$

### Tensor Dimensions

$$
(6,1)=(6,2N)(2N,1)
$$

For 24 valid features:

$$
(6,1)=(6,48)(48,1)
$$

### Expected Local Error Dynamics

With the exact interaction matrix:

$$
\dot{e}=-\lambda LL^+e
$$

The matrix LL^+ projects the error onto the column
space of L.

If the error lies within that space:

$$
\dot{e}=-\lambda e
$$

Under ideal conditions:

$$
e(t)=e(0)e^{-\lambda t}
$$

Actual convergence also depends on:

- Correspondence correctness.
- Depth accuracy.
- Camera calibration.
- Interaction matrix approximation.
- Numerical conditioning.
- Controller update rate.
- Achievable robot motion.
- Initial camera pose.

IBVS does not guarantee global convergence for arbitrary
starting conditions.

### Related Function

- compute_camera_velocity()

---

## 18. Velocity Stabilization

Lab 10.

ViT-VS paper: Section III-D, Equation 9.

Feature selection and depth measurements may change
between successive control iterations.

This can cause fluctuations in the calculated camera
velocity.

### Exponential Moving Average

$$
v_t^{\mathrm{smooth}}
=
\alpha v_t^{\mathrm{new}}
+
(1-\alpha)v_{t-1}^{\mathrm{smooth}}
$$

Where:

- alpha is the weight applied to the new command.
- v_new is the newly calculated velocity.
- v_previous is the previous smoothed velocity.

Valid smoothing range:

$$
0<\alpha\leq1
$$

Interpretation:

- alpha = 1: No smoothing.
- Large alpha: Faster response, weaker smoothing.
- Small alpha: Slower response, stronger smoothing.

The ViT-VS paper uses alpha = 0.8 as its standard
experimental configuration.

This value must be validated for our own control rate,
robot dynamics, and safety limits.

### Timing Consideration

A fixed alpha produces different physical response times
when the control-loop frequency changes.

For an optional time-aware EMA:

$$
\alpha=1-e^{-\Delta t/\tau}
$$

Where:

- Delta t is the elapsed time between iterations.
- Tau is the desired filter time constant.

This is an engineering extension, not a claim that the
paper uses a time-varying alpha.

### Stop Behavior

When invalid measurements or a stop condition occurs,
the smoothing filter must be bypassed.

The previous velocity state must be reset.

### Related Functions

- smooth_velocity()
- limit_velocity()
- validate_velocity()

---

## 19. Initial Rotation Compensation

Lab 11.

ViT-VS paper: Section III-B, Equation 4.

Pretrained vision transformer descriptors may exhibit
rotational ambiguities.

Incorrect initial orientation can cause incorrect
visual servoing convergence.

Candidate rotations:

$$
\Theta=\{0^\circ,90^\circ,180^\circ,-90^\circ\}
$$

For each candidate angle theta:

1. Rotate the current image.
2. Extract feature descriptors.
3. Establish feature correspondences.
4. Evaluate correspondence similarity.

### Mean Similarity Score

For N_theta selected correspondences:

$$
J(\theta)
=
\frac{1}{N_\theta}
\sum_{i=1}^{N_\theta}
\operatorname{CoSim}
(f_{d,i},f_{c,i}^{\theta})
$$

### Optimal Rotation

$$
\theta^*
=
\arg\max_{\theta\in\Theta}J(\theta)
$$

The selected angle is the preferred rotation candidate.

Match count and score ambiguity should be considered
when comparing candidate orientations.

An empty correspondence set does not define a valid
mean similarity score.

Digital image rotation sign must be verified against
the physical camera rotation convention.

### Related Function

- estimate_initial_rotation()

---

## 20. Camera-to-Robot Integration

Robot kinematics responsibility: Alex.

The vision subsystem produces a camera twist:

$$
v_c\in\mathbb{R}^{6\times1}
$$

The robot controller must transform the twist into the
appropriate robot coordinate frame.

### Rotation of Velocity Components

For the same physical reference point:

$$
v_b=R_{bc}v_c^{\mathrm{linear}}
$$

$$
\omega_b=R_{bc}\omega_c
$$

Where R_bc rotates camera-frame vectors into base-frame
vectors.

### Change of Reference Point

For two points C and E on the same rigid body:

$$
v_E=v_C+\omega\times(p_E-p_C)
$$

All vectors must be expressed in a common coordinate
frame.

Changing the coordinate axes and changing the reference
point are different operations.

### Robot Jacobian

For m independently controllable robot joints:

$$
J(q)\in\mathbb{R}^{6\times m}
$$

Joint velocity vector:

$$
\dot{q}\in\mathbb{R}^{m\times1}
$$

Relationship:

$$
v=J(q)\dot{q}
$$

The Jacobian must use the correct coordinate frame and
physical reference point.

An unconstrained pseudoinverse candidate is:

$$
\dot{q}=J^+v
$$

Actual joint commands must account for:

- Joint limits.
- Velocity limits.
- Singularities.
- Mechanical constraints.
- Achievable motion directions.
- Hardware safety.

### Underactuation

If:

$$
m<6
$$

then:

$$
\operatorname{rank}(J)\leq m<6
$$

The robot cannot generally realize an arbitrary
six-dimensional camera velocity.

Achieved camera velocity:

$$
v_{\mathrm{achieved}}=J\dot{q}
$$

Unachievable residual:

$$
r_v=v_{\mathrm{requested}}-v_{\mathrm{achieved}}
$$

The handling of this residual must be agreed upon before
physical closed-loop experiments.

---

## 21. Tensor Shape Summary

| Quantity | Shape |
|---|---|
| Model input | (1, 3, 308, 308) |
| Raw DINOv2 patch tokens | (1, 484, 384) |
| Squeezed descriptors | (484, 384) |
| Spatial descriptor grid | (22, 22, 384) |
| PCA descriptors | (484, 3) |
| Similarity matrix | (484, 484) |
| Forward match indices | (484,) |
| Reverse match indices | (484,) |
| Valid desired indices | (N,) |
| Valid current indices | (N,) |
| Patch rows | (N,) |
| Patch columns | (N,) |
| Resized pixel coordinates | (N, 2) |
| Native pixel coordinates | (N, 2) |
| Normalized coordinates | (N, 2) |
| Feature depths | (N,) |
| Validity mask | (N,) |
| Feature error | (2N, 1) |
| Interaction matrix | (2N, 6) |
| Interaction matrix pseudoinverse | (6, 2N) |
| Raw camera velocity | (6, 1) |
| Smoothed camera velocity | (6, 1) |

N is the number of surviving feature correspondences at
the applicable processing stage.

---

## 22. Mathematical Pipeline Summary

### Feature Extraction

$$
F_d=\Phi(I_d)
$$

$$
F_c=\Phi(I_c)
$$

### Descriptor Normalization

$$
\hat{F}_d=\operatorname{L2Normalize}(F_d)
$$

$$
\hat{F}_c=\operatorname{L2Normalize}(F_c)
$$

### Similarity

$$
S=\hat{F}_d\hat{F}_c^T
$$

### Forward Matching

$$
j(i)=\arg\max_j S_{ij}
$$

### Reverse Matching

$$
k(j)=\arg\max_i S_{ij}
$$

### Patch Index Conversion

$$
r=\left\lfloor\frac{i}{G_w}\right\rfloor
$$

$$
c=i\bmod G_w
$$

### Patch Center

$$
u'=cp+\frac{p-1}{2}
$$

$$
v'=rp+\frac{p-1}{2}
$$

### Inverse Resize

$$
u=(u'+0.5)\frac{W}{W'}-0.5
$$

$$
v=(v'+0.5)\frac{H}{H'}-0.5
$$

### Normalized Coordinates

$$
x=\frac{u-c_x}{f_x}
$$

$$
y=\frac{v-c_y}{f_y}
$$

### Current Feature Geometry

$$
(x_i,y_i,Z_i)
$$

### Spatial Feature Error

$$
e=s-s^*
$$

### Interaction Matrix

$$
\dot{s}=Lv_c
$$

### Camera Velocity

$$
v_c=-\lambda L^+e
$$

### Smoothed Camera Velocity

$$
v_t=
\alpha v_t^{\mathrm{new}}
+
(1-\alpha)v_{t-1}
$$

### Final Output

$$
v_c=
\begin{bmatrix}
v_x\\
v_y\\
v_z\\
\omega_x\\
\omega_y\\
\omega_z
\end{bmatrix}
$$

The final command must pass measurement, numerical,
velocity, and freshness validation before transmission.

---

## 23. ViT-VS Paper Equation Reference

| Paper Equation | Description | Project Lab |
|---|---|---|
| Equation 1 | Forward feature matching | Lab 4–5 |
| Equation 2 | Reverse feature matching | Lab 5 |
| Equation 3 | Cyclical distance | Lab 5 |
| Equation 4 | Initial rotation compensation | Lab 11 |
| Equation 5 | Spatial feature error | Lab 5–6 |
| Equation 6 | IBVS control law | Lab 9 |
| Equation 7 | Per-feature interaction matrix | Lab 8 |
| Equation 8 | Complete interaction matrix | Lab 8 |
| Equation 9 | Exponential moving average | Lab 10 |

---

## 24. Mathematical Validation Checklist

### Feature Geometry

- [ ] Verify flattened patch indexing.
- [ ] Verify patch-center coordinates.
- [ ] Verify rectangular image dimensions.
- [ ] Verify horizontal and vertical resize scaling.
- [ ] Verify half-pixel mapping.
- [ ] Verify native and resized normalization equivalence.
- [ ] Verify actual camera calibration.
- [ ] Verify lens distortion handling.

### Correspondence Matching

- [ ] Verify cosine similarity dimensions.
- [ ] Verify descriptor normalization.
- [ ] Verify forward matching axes.
- [ ] Verify reverse matching axes.
- [ ] Verify mutual consistency.
- [ ] Verify cyclical distance calculation.
- [ ] Verify correspondence ordering.
- [ ] Verify spatial feature coverage.

### Depth Association

- [ ] Verify RGB-depth registration.
- [ ] Verify depth units.
- [ ] Verify positive axial depth.
- [ ] Verify known-distance measurements.
- [ ] Verify invalid depth filtering.
- [ ] Verify shared correspondence masks.

### Interaction Matrix

- [ ] Verify per-feature matrix dimensions.
- [ ] Verify matrix stacking order.
- [ ] Verify translational signs.
- [ ] Verify rotational signs.
- [ ] Verify depth dependence.
- [ ] Verify finite-difference derivatives.
- [ ] Verify matrix rank.
- [ ] Verify numerical conditioning.

### IBVS Controller

- [ ] Verify pseudoinverse dimensions.
- [ ] Verify controller sign.
- [ ] Verify zero error behavior.
- [ ] Verify local error reduction.
- [ ] Verify underactuation handling.
- [ ] Verify velocity smoothing.
- [ ] Verify velocity limits.
- [ ] Verify invalid-input stop behavior.
- [ ] Verify stale-frame rejection.

---

## 25. Current Learning and Verification Status

Labs 1–6 have been covered.

The next learning stage is Lab 7: RealSense depth
association.

The following remain outstanding:

- Independent half-pixel implementation.
- Numerical resize-equivalence testing.
- Actual RealSense intrinsic parameter retrieval.
- Lens distortion handling.
- RGB-depth registration.
- Per-feature metric depth verification.
- Paper-specific feature binning.
- Paper-specific correspondence selection.
- Interaction matrix implementation.
- IBVS controller implementation.
- Physical robot integration.

Understanding an equation does not establish that its
implementation has been numerically or physically verified.

---

## 26. References

### ViT-VS

Scherl et al.

ViT-VS: On the Applicability of Pretrained Vision Transformer
Features for Generalizable Visual Servoing.

https://arxiv.org/abs/2503.04545

### Visual Servo Control

Chaumette and Hutchinson.

Visual Servo Control, Part I: Basic Approaches.

IEEE Robotics and Automation Magazine, 2006.

### DINOv2

https://github.com/facebookresearch/dinov2

### OpenCV Camera Calibration

https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html

### RealSense Projection Geometry

https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0

### PyTorch Linear Algebra

https://docs.pytorch.org/docs/stable/linalg.html
