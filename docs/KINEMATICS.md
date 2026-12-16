# Kinematics of the RoArm-M2-S

How joint angles map to positions and back, for our arm. Code:
`src/rcfc/robot/kinematics.py`; tests: `tests/test_kinematics.py`; try it with
`uv run rcfc fk 0 0 1.5708` and `uv run rcfc ik 0.3 0.1 0.2`.

Reading along: *Modern Robotics* (Lynch & Park) ch. 3 (rigid-body motions), ch. 4 (forward
kinematics), ch. 5.1 (Jacobian), ch. 6 (inverse kinematics). The parameters come from the
official URDF; see [HARDWARE.md](HARDWARE.md) for sources and status (vendor values, not
yet verified on our unit).

## 1. Frames

A *frame* is an origin plus three perpendicular unit axes. We describe where one frame is
relative to another with a 4×4 **homogeneous transform**

$$
T = \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix},\qquad
\begin{bmatrix} x_A \\ 1 \end{bmatrix} = T_{AB} \begin{bmatrix} x_B \\ 1 \end{bmatrix}
$$

where $R$ (3×3 rotation) holds frame B's axes written in frame A, and $p$ is B's origin in
A. Transforms chain by multiplication: $T_{AC} = T_{AB}\,T_{BC}$.

| Frame | Where | Axes |
| --- | --- | --- |
| `base` | bottom centre of the base (= URDF `base_link` = MuJoCo world) | +x forward at base = 0, +y left, +z up |
| `link1` | on the base joint axis, at shoulder height | rotates with the base |
| `link2` | on the shoulder axis | rotates with the shoulder |
| `link3` | on the elbow axis; the forearm | forearm along −y, top side −x |
| `tcp` | gripper tip (URDF `hand_tcp`) | fixed to `link3` |
| `camera` | wrist camera optical centre (placeholder mount) | OpenCV: +z out of the lens, +x image right, +y image down |

Joint vector: `(base, shoulder, elbow, gripper)`. The TCP and camera are fixed to the
forearm, so they depend only on the first three; the gripper value is ignored.

## 2. Forward kinematics (FK): angles → pose

Each revolute joint contributes a fixed transform (its URDF `<origin>`) followed by a
rotation $R_z(q)$ about its own z axis:

$$
T_{\text{base},\text{link3}}(b,s,e) =
O_1 R_z(b)\; O_2 R_z(s)\; O_3 R_z(e),\qquad
T_{\text{base},\text{tcp}} = T_{\text{base},\text{link3}}\; T_{\text{link3},\text{tcp}}
$$

with, from the URDF ($\text{rpy}(r,p,y) = R_z(y)R_y(p)R_x(r)$, i.e. rotations about the
*fixed* X, Y, Z axes):

| | translation (m) | rotation |
| --- | --- | --- |
| $O_1$ base→link1 | (0.0100, 0, 0.12306) | none |
| $O_2$ link1→link2 | (0, 0, 0) | rpy(−π/2, −π/2, 0) |
| $O_3$ link2→link3 | (0.23682, 0.03000, 0) | rpy(0, 0, π/2) |
| link3→tcp | (0.002, −0.2802, 0) | rpy(π/2, 0, −π/2) |

`forward_kinematics()` is literally this product. It matches MuJoCo to 1e-12 m over 200
random configurations, which checks both the code and the model.

### The same thing as plane geometry

The shoulder and elbow axes are parallel and horizontal, so after the base turns, the
arm moves in one vertical plane. Let $r$ be the horizontal distance from the base axis and
$z$ the height. Write the upper arm and the elbow→TCP segment as lengths with small
angular offsets (they are not straight lines through the joint axes):

$$
\ell_2 = \sqrt{L_{2A}^2 + L_{2B}^2} = 0.23871\ \text{m},\quad \varphi_2 = \operatorname{atan2}(L_{2B}, L_{2A})\\
\ell_f = \sqrt{0.2802^2 + 0.002^2} = 0.28021\ \text{m},\quad \varphi_f = \operatorname{atan2}(0.002, 0.2802)
$$

Measuring angles from vertical (shoulder 0 = upper arm up, + leans forward), with
$\alpha = s + \varphi_2$ and $\beta = s + e + \varphi_f$:

$$
r = \ell_2 \sin\alpha + \ell_f \sin\beta,\qquad
z = h + \ell_2 \cos\alpha + \ell_f \cos\beta
$$

$$
x = x_0 + r\cos b,\qquad y = r \sin b
$$

where $h = 0.12306$ m is the shoulder height and $x_0 = 0.0100$ m the shoulder's offset
from the base axis. Check with the firmware's init pose $(0, 0, \pi/2)$: $r = 0.030 + 0.2802$,
$z = 0.12306 + 0.23682 - 0.002$, so the TCP is at (0.3202, 0, 0.3579) m.

## 3. Jacobian: joint speeds → TCP velocity

Differentiate the position with respect to time: $\dot p = J(q)\,\dot q$. For a revolute
joint with unit axis $\omega_i$ through point $o_i$, turning at $\dot q_i$ moves point $p$
with velocity $\omega_i \times (p - o_i)\,\dot q_i$. So column $i$ of the **geometric
Jacobian** is

$$
J_i = \omega_i \times (p - o_i)
$$

and $\omega_i$, $o_i$ are just the z axis and origin of the joint's frame from FK
(`position_jacobian()`). The test compares it with finite differences.

From the plane formulas you can also write it out:

$$
\frac{\partial r}{\partial s} = \ell_2\cos\alpha + \ell_f\cos\beta,\quad
\frac{\partial r}{\partial e} = \ell_f\cos\beta,\quad
\frac{\partial z}{\partial s} = -\ell_2\sin\alpha - \ell_f\sin\beta,\quad
\frac{\partial z}{\partial e} = -\ell_f\sin\beta
$$

**Singularities** are where $\det J = 0$: some direction cannot be moved in, and IK
needs huge joint speeds nearby. For this arm: (1) the arm stretched straight or folded
completely ($\beta - \alpha = 0$ or $\pi$), and (2) the TCP on the base axis ($r = 0$),
where turning the base does nothing. The workspace plot colours the plane by
$|\det J_{\text{plane}}|$ (manipulability): dark edges = near singular.

![Workspace](images/workspace.png)

## 4. Inverse kinematics (IK): position → angles

Three joints, three coordinates: a TCP *position* usually has a finite number of
solutions. (We cannot also choose the TCP's *orientation*: that needs more joints.)

**Analytical** (`ik_tcp_analytic()`):

1. Base: $b = \operatorname{atan2}(y,\ x - x_0)$ and $r = \sqrt{(x-x_0)^2 + y^2}$.
   The other choice, $b + \pi$ with $-r$, reaches back over the top.
2. Let $P = (r,\ z - h)$ and $\delta = \beta - \alpha$ (the bend at the elbow). The law of
   cosines on the triangle shoulder–elbow–TCP gives
   $$|P|^2 = \ell_2^2 + \ell_f^2 + 2\ell_2\ell_f\cos\delta \;\Rightarrow\; \delta = \pm\arccos\frac{|P|^2 - \ell_2^2 - \ell_f^2}{2\ell_2\ell_f}$$
   (no solution if the fraction is outside [−1, 1]: out of reach). $+\delta$ is "elbow
   down", $-\delta$ "elbow up".
3. With $\gamma = \operatorname{atan2}(r,\ z-h)$ the direction of $P$ from vertical:
   $$\alpha = \gamma - \operatorname{atan2}(\ell_f\sin\delta,\ \ell_2 + \ell_f\cos\delta),\quad s = \alpha - \varphi_2,\quad e = \alpha + \delta - \varphi_f - s$$

Up to four solutions; `ik_tcp()` keeps those within the joint limits and returns the one
closest to the current configuration (smallest joint motion). The URDF writes π/2 as
1.5708 (3.7 µrad off), so the analytical answer is exact only to about 2 µm, far below the
arm's ±4 mm repeatability.

**Numerical** (`ik_numeric()`), damped least squares: start from a guess and repeat

$$
\Delta q = J^\top \left(J J^\top + \lambda^2 I\right)^{-1} (p_{\text{target}} - p(q)),\qquad q \leftarrow \text{clip}(q + \Delta q)
$$

Plain Newton ($\Delta q = J^{-1} e$) explodes near singularities; the damping $\lambda$
trades a little accuracy for bounded steps. It needs a starting guess and finds one
solution, but it works for any point on the forearm, which the next section uses.

## 5. Aiming the camera

"Look at point $t$ from distance $d$" means: the point at depth $d$ on the optical axis,
$c + d\,\hat z_{\text{cam}}$, must coincide with $t$. That virtual point is fixed to the
forearm, so it is ordinary position IK for a different point: three equations, three
joints (`camera_look_at()`). The test checks that the target then projects to the image
centre with the pinhole model

$$
u = c_x + f\,\frac{X_c}{Z_c},\qquad v = c_y + f\,\frac{Y_c}{Z_c},\qquad
(X_c, Y_c, Z_c) = R_{\text{cam}}^\top (t - p_{\text{cam}})
$$

This is the geometry behind visual servoing in Milestone 3B: image error $(u - c_x,\ v -
c_y)$ tells us which way to turn.

![Camera look-at in simulation](images/mujoco_look_at.png)

## 6. Limits of this model

- Vendor dimensions, not yet measured on our arm; camera mount entirely assumed.
- Joint limits only. No self-collision or table collision checks (Milestone 2C); some
  configurations inside the limits put the forearm through the base or the table.
- Kinematics only: no masses, speeds or servo lag (those are in the MuJoCo model).
