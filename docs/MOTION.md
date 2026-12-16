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

Our capsules (base, upper arm, forearm with fixed jaw, moving jaw, camera) are sized to
**contain** the bounding boxes of Waveshare's meshes, so the check is conservative. Over
20,000 random configurations within the joint limits, MuJoCo found 2,773 that touch the
table or the base (14 %); our checker flagged all of them, plus 239 near misses (about 9 %
extra). The test repeats this with 3,000 configurations. With the default margins (1 cm
above the table, 5 mm from the base) 3,236 are refused.

Paths are checked at small time steps so that a collision cannot slip between two checked
configurations: a point at distance $r$ from a joint axis moves $r\,|\Delta q|$, so no
point of the arm moves more than $L \sum_j |\dot q_j|\,\Delta t$ in one step ($L = 0.65$ m
bounds every lever arm). The step is chosen to keep that below 5 mm, which the 1 cm table
margin and the conservative capsules cover. At the full 4.18 rad/s on all three joints
that is a step of about 0.6 ms. Not checked: upper arm vs forearm (the elbow limit
keeps them apart), the cat, other obstacles. The MuJoCo backend independently faults if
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
