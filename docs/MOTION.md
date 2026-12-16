# Motion planning

How the arm gets from A to B: smooth time profiles, limits, straight lines, collision
checks. Code: `src/rcfc/robot/trajectory.py`, `src/rcfc/robot/collision.py`, checks in
`src/rcfc/safety/validation.py`; tests: `tests/test_trajectory.py`,
`tests/test_collision.py`. Builds on [KINEMATICS.md](KINEMATICS.md).

Reading along: *Modern Robotics* ch. 9 (trajectory generation: time scaling, polynomial
profiles, straight lines in joint and task space) and ch. 10.1–10.2 (collision checking
with simple shapes).

![Motion](images/motion.png)

## 1. Path vs. time scaling

A trajectory answers two separate questions: **where** (the path, a curve $\theta(s)$ for
$s \in [0, 1]$) and **when** (the time scaling $s(t)$). For a point-to-point move the path
is a straight line in joint space,

$$
\theta(s) = \theta_0 + s\,(\theta_1 - \theta_0),
$$

so every joint starts and finishes together. The time scaling decides how smooth it is.

## 2. Minimum-jerk time scaling

Linear timing, $s = t/T$, has constant velocity, which means the velocity *jumps* from
zero at the start and back at the end: infinite acceleration, so the servos jerk and the
arm shakes. Asking for zero velocity **and** zero acceleration at both ends gives six
conditions, which a fifth-order polynomial can meet exactly:

$$
s(0)=0,\ \dot s(0)=0,\ \ddot s(0)=0,\qquad s(T)=1,\ \dot s(T)=0,\ \ddot s(T)=0
$$

With $\tau = t/T$ the solution is

$$
s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5,\qquad
\frac{ds}{d\tau} = 30\tau^2(1-\tau)^2,\qquad
\frac{d^2s}{d\tau^2} = 60\tau(1-\tau)(1-2\tau).
$$

It is called *minimum jerk* because, among all motions with those boundary conditions,
it minimises the integral of squared jerk $\int \dddot{s}^{\,2}\,dt$ (Flash & Hogan 1985;
human reaching motions look like this too).

**Peaks.** Velocity peaks in the middle: $ds/d\tau(0.5) = 1.875$. Acceleration peaks at
$\tau = (3 \mp \sqrt3)/6 \approx 0.21$ and $0.79$ with value $\pm 10/\sqrt3 \approx 5.774$.
For a joint moving $\Delta$ radians in $T$ seconds:

$$
\dot\theta_{\max} = 1.875\,\frac{|\Delta|}{T},\qquad
\ddot\theta_{\max} = 5.774\,\frac{|\Delta|}{T^2}.
$$

## 3. Choosing the duration

Given limits $v_{\max}$ and $a_{\max}$ (scaled by the operational mode), the shortest
safe duration is

$$
T = \max_j\left(\frac{1.875\,|\Delta_j|}{v_{\max,j}},\ \sqrt{\frac{5.774\,|\Delta_j|}{a_{\max,j}}}\right)
$$

(`min_jerk_duration()`). The safety guard applies the same formulas in reverse to reject
commands that are too fast. RoArm-M2-S acceleration limits are not documented by
Waveshare, so `max_acceleration_rad_s2` is empty (not checked) until we measure it.

## 4. Straight lines in Cartesian space

A straight line in joint space is generally a *curve* for the TCP. To move the TCP along
a straight line (for example towards the cat at a fixed height), interpolate in task
space and solve IK at every sample:

$$
p(t) = p_0 + s(t/T)\,(p_1 - p_0),\qquad \theta(t_k) = \text{IK}(p(t_k))\ \text{closest to}\ \theta(t_{k-1})
$$

(`cartesian_line()`, every 20 ms). Choosing the solution closest to the previous sample
keeps the arm on one branch (no sudden "elbow up ↔ elbow down" flip). The planner refuses
if a point is unreachable, or if consecutive samples are more than 0.25 rad apart: that
happens near singularities, e.g. a line passing over the base axis, where the base would
have to spin half a turn in an instant. The result is a `SampledTrajectory`, which the
guard checks sample by sample (limits, start position, velocity from finite differences).

## 5. Collision checking with capsules

A **capsule** is a line segment $[a, b]$ thickened by a radius $\rho$: every point within
$\rho$ of the segment. It is the cheapest shape with an exact distance test:

$$
d(\text{caps}_1, \text{caps}_2) = \min_{s,t\in[0,1]} \big\|(a_1 + s\,(b_1-a_1)) - (a_2 + t\,(b_2-a_2))\big\| - \rho_1 - \rho_2
$$

The inner minimum is a small quadratic problem in $s, t$ with a closed-form solution
(Ericson, *Real-Time Collision Detection*, 5.1.9; `segment_distance()`). Against the
table (the plane $z = 0$) it is even simpler: clearance $= \min(a_z, b_z) - \rho$.

**Where the capsules come from.** Each link's official STL mesh (Waveshare `roarm_ws`,
fetched by `rcfc fetch-meshes`, not stored in this repository) is cut into pieces by
axis-aligned boxes in the link's frame, 14 pieces in all (base foot left/right, base
column, link1, three upper-arm pieces, forearm hub, forearm, fixed jaw and its tip, and
three gripper pieces, the blade split in two). Cutting is exact: every triangle is clipped
against the box planes (Sutherland–Hodgman), and the clipped corners of a piece span its
convex hull. `tools/fit_collision_capsules.py` then fits a capsule around each piece:

$$
\min_{a,\,b}\; \max_i \operatorname{dist}(p_i, [a,b]) \;+\; 0.05\,\|b-a\|
$$

(the radius is the largest corner distance; the small length term stops the segment from
growing for free). The radius is rounded **up** to 0.1 mm. Why this is a proof and not a
sample: a capsule is convex, so if it contains every corner of a piece it contains the
piece's convex hull, and the pieces together cover the mesh. The test
`test_every_mesh_piece_lies_inside_its_capsule` checks the containment, and
`test_mesh_pieces_cover_their_whole_mesh` checks that the cutting boxes tile space. The
two camera capsules contain the (placeholder) camera housing and riser boxes.

Splitting matters because a capsule fits a long round part well and a flat or boxy one
badly: one capsule around the base block reaches far above its top face, and one around
the 1.5 mm thin jaw blade is 3 cm thick. Smaller pieces hug the shape.

**Upper arm vs forearm (self-collision).** These two parts move relative to each other
only through the elbow (and the gripper, for the moving jaw), so whether they touch is a
question about one joint: an obstacle in joint space that is just an interval of elbow
angles. The fitting tool computes, with the MuJoCo hulls of the pieces, the gap
$g(e)$ between the upper-arm pieces and the folding pieces (forearm beyond 6 cm from the
elbow axis, fixed jaw, moving jaw, camera) for gripper angles across the range:

- first contact at $e_c = 3.114$ rad (178°); within the configured elbow range
  ($e \le 2.95$) the gap is at least 9 mm;
- near contact the gap closes at a rate of at least $k = 0.056$ m/rad, so
  $g(e) \ge k\,(e_c - e)$ and a margin $m$ needs $e \le e_c - m/k$
  ($3.025$ rad for the default 5 mm).

The forearm hub within 6 cm of the elbow axis sits in the upper arm's fork and always
overlaps its hull; that is the joint itself, not a collision, and it is left out. The
real fold angle is on the arrival checklist (HARDWARE.md).

![Collision capsules over the arm (reach pose, and elbow at its 2.95 rad limit)](images/collision_capsules.png)

**How tight is it?** MuJoCo collides meshes as convex hulls; the mesh model has one hull
per piece (`rcfc.sim.model`). Over 20,000 random configurations within the joint
limits, 2,596 touch the table, the base turret or (upper arm vs forearm) each other. The
checker at zero margin flags all of them and 100 more (3.9 % extra); the 2C capsules,
sized around bounding boxes, flagged 416 more (16 %). With the default margins (1 cm
above the table, 5 mm elsewhere) 2,882 are refused. The test repeats the comparison with
3,000 configurations, and CI fetches the meshes so it runs there too.

Paths are checked at small time steps so that a collision cannot slip between two checked
configurations: a point at distance $r$ from a joint axis moves $r\,|\Delta q|$, so no
point of the arm moves more than $L \sum_j |\dot q_j|\,\Delta t$ in one step ($L = 0.65$ m
bounds every lever arm). The step is chosen to keep that below 5 mm, which the 1 cm table
margin and the conservative capsules cover. At the full 4.18 rad/s on all three joints
that is a step of about 0.6 ms. A broad phase skips capsule pairs whose bounding spheres
are far apart; one configuration takes about 0.3 ms to check. Not checked: the cat and
other obstacles. The MuJoCo backend independently faults if
a joint is blocked (tracking error).

## 6. What the safety guard does per command

| Command | Checks before anything moves |
| --- | --- |
| `move_joints(target, T)` | target within limits; minimum-jerk peak velocity (and acceleration, if known) within the mode's limits; collision check along the minimum-jerk path |
| `execute_trajectory(traj)` | starts within 0.05 rad of the current position; every sample within limits; peak velocity/acceleration from finite differences; collision check of every sample |

Collision checking is enabled automatically when the configured joints are the
RoArm-M2-S's (`create_robot`).

## 7. Simulated result

A 2 s straight line from the init pose to (0.30, 0.15, 0.15) m in MuJoCo: the TCP lags the
reference by at most 4.9 mm and ends 0.8 mm from the target. Simulated with assumed servo
gains: **not** a real-world result; the real arm is measured in Milestone 5.
