# Hardware

Every hardware fact used in code must come from official documentation or our own
measurement, and must be recorded here with its source and status:

- **Vendor** — stated by Waveshare, not yet checked on our unit.
- **Verified** — checked on our unit (date, method).
- **Assumed** — working assumption; must not be used for safety limits.

## Robotic arm: Waveshare RoArm-M2-S

Ordered 2026-12 (decision: Milestone 0). Exact hardware revision and firmware version are
to be recorded on arrival.

| Property | Value | Status | Source |
| --- | --- | --- | --- |
| Degrees of freedom | 4 (base, shoulder, elbow, end joint) | Vendor | [Wiki][wiki] |
| End joint | Gripper (135°) or wrist (270°) configuration | Vendor | [Wiki][wiki] |
| Servos | ST3215 serial bus servos, 30 kg·cm at 12 V | Vendor | [Product page][product] |
| Feedback | Joint angle, speed, load, voltage, current, temperature | Vendor | [Product page][product] |
| Controller | ESP32-based driver board | Vendor | [Wiki][wiki] |
| Interfaces | USB/UART JSON commands, Wi-Fi HTTP, ESP-NOW | Vendor | [Wiki][wiki] |
| Power | 12 V 5 A supply (inclusion in package not confirmed) | Vendor | [Wiki][wiki] |
| Weight | 826 ± 15 g (clamp 290 g extra) | Vendor | [Product page][product] |
| Repeatability | about ±4 mm | Vendor | [Product page][product] |
| Emergency stop command | None found in firmware docs; only torque off | Vendor | [Wiki][wiki] |
| Behaviour on host disconnect | — | **Unknown** | Test in Milestone 5 |
| Acceleration limits | — (config field `max_acceleration_rad_s2` exists, unset) | **Unknown** | Measure in Milestone 5 |

[wiki]: https://www.waveshare.com/wiki/RoArm-M2-S
[product]: https://www.waveshare.com/roarm-m2-s.htm

### Sources used for the model and joint limits

| Key | Source | Version |
| --- | --- | --- |
| URDF | [`roarm_ws` …/urdf/roarm_m2/roarm_m2.xacro][urdf] | commit `40dbd84` (2025-07-25) |
| FW | [`roarm_m2` firmware][fw]: `RoArm-M2_config.h`, `RoArm-M2_module.h`, `json_cmd.h` | commit `c6ccc5b` (2025-01-13) |
| SDK | [`waveshare_roarm_sdk`][sdk]: `roarm_sdk/utils.py`, `common.py` | commit `d989363` (2026-08-12) |
| ST3215 | [ST3215 servo product page][st3215] | read 2026-12-16 |

[urdf]: https://github.com/waveshareteam/roarm_ws/blob/40dbd84b553695212fab713e8465f817ba95454d/src/roarm_main/roarm_description/urdf/roarm_m2/roarm_m2.xacro
[fw]: https://github.com/waveshareteam/roarm_m2/tree/c6ccc5bda2eb92df2f0850d3e63cc42b81557f4f/RoArm-M2_example
[sdk]: https://github.com/waveshareteam/waveshare_roarm_sdk/tree/d9893632aa7f5a9cb283136ab024faf3143ea7db
[st3215]: https://www.waveshare.com/st3215-servo.htm

### Joint conventions

Joint order and names used everywhere in RCFC: `base`, `shoulder`, `elbow`, `gripper`.
Angles follow the official URDF. For base, shoulder and elbow they are identical to the
firmware's JSON joint angles (`{"T":102,"base":..,"shoulder":..,"elbow":..,"hand":..}`):
the SDK passes URDF angles to the firmware unchanged. The gripper is the exception:
firmware `hand` = π − `gripper` (SDK `handle_m2_joints_radian`, "angular_direct" gripper).

| Joint | Zero | Positive direction (FW `json_cmd.h`) | Servo(s) |
| --- | --- | --- | --- |
| base | arm points along +x | turns left (towards +y) | ID 11 |
| shoulder | upper arm vertical | leans forward | IDs 12 + 13 (two servos, opposite directions) |
| elbow | forearm in line with upper arm (pointing up) | moves down | ID 14 |
| gripper | closed (FW `hand` = π) | opens | ID 15 |

Firmware "init" pose (`{"T":100}`): base 0, shoulder 0, elbow π/2 (forearm horizontal),
gripper closed. All Vendor status.

### Joint limits (defaults in `src/rcfc/config.py`)

| Joint | URDF | Firmware clamp | SDK check | Vendor page | **RCFC default** |
| --- | --- | --- | --- | --- | --- |
| base | ±3.1416 | ±π | ±3.3 | 360° | **[−3.1416, 3.1416]** |
| shoulder | ±1.5708 | ±π/2 | ±1.9 | 180° | **[−1.5708, 1.5708]** |
| elbow | [−1.0, 2.95] | servo steps 512–3071 → [−π/4, 3.140] | [−0.2, 3.3] | 225° (wiki), 180° (product page) | **[−0.7854, 2.95]** |
| gripper | [0, 1.5] | steps 700–3396 (FW `hand` 1.07–5.21) | [−0.2, 1.9] | 135° | **[0, 1.5]** |

Rule used: the narrower of the URDF and the firmware clamp, which are the two sources that
describe the joint angle itself. The sources disagree (elbow lower limit, gripper range),
so these stay **Vendor** until measured. Configurations that collide with the table or
the arm itself are *not* excluded by these limits (Milestone 2C).

### Speed, torque, dimensions

| Property | Value | Status | Source |
| --- | --- | --- | --- |
| Joint speed (no load, no torque limit) | 40 rpm = 4.19 rad/s; RCFC uses 4.18 rad/s as `max_velocity_rad_s` | Vendor | [Product page][product] |
| ST3215 no-load speed | 0.222 s/60° (45 rpm) at 12 V | Vendor | ST3215 |
| ST3215 stall torque | 30 kg·cm = 2.94 N·m at 12 V (shoulder: two servos) | Vendor | ST3215 |
| Encoder | 4096 steps per turn (0.088°) | Vendor | ST3215, FW |
| FW speed / acceleration units | `spd` in servo steps/s, `acc` in steps/s² per the FW comments; the SDK rescales both, and the meaning of `spd` = 0 is not documented. To verify | Vendor | FW `json_cmd.h` |
| Shoulder axis height | 123.06 mm above the base origin (URDF); FW `L1` = 126.06 mm | Vendor, sources differ by 3 mm | URDF, FW |
| Upper arm (shoulder → elbow) | 236.82 mm along, 30.00 mm offset | Vendor | URDF, FW (`L2A`, `L2B`) |
| Forearm (elbow → TCP) | 280.2 mm (URDF TCP); FW `L3A` 280.15 mm, `L3B` 1.73 mm | Vendor | URDF, FW |
| Elbow → gripper axis | 215.99 mm | Vendor | URDF, FW (`L3A_1`) |
| Link masses and inertias | base 256 g, link1 73 g, link2 70 g, link3 27 g, gripper jaw 3 g (sum 429 g vs 826 g arm weight) | Vendor, **suspect** | URDF |

The URDF masses add up to about half the stated arm weight (servos are probably not fully
included), so dynamics in simulation are approximate.

### MuJoCo model (`src/rcfc/sim/models/roarm_m2s.xml`)

- Kinematic tree, masses and inertias copied from the URDF. Checked with
  `tools/check_mjcf_against_urdf.py`, which imports the official URDF into MuJoCo and
  compares TCP positions: **max difference 0.000000 mm over 500 random poses**
  (2026-12-16). `tests/test_mujoco_arm.py` also checks the model against the firmware's
  own forward kinematics (within 3 mm; the difference is the firmware's 1.73 mm `L3B`).
- Shapes: the official STL meshes when fetched (`uv run rcfc fetch-meshes`: downloads
  them from `roarm_ws` @ 40dbd84 and checks each file's SHA-256; they are not copied into
  this repository, which has no license for them). Drawn as the full mesh; collide as one
  convex hull per piece (the same 14 pieces the collision checker uses, docs/MOTION.md).
  Without the meshes, `rcfc.sim.model.load_model` falls back to the bounding boxes in the
  MJCF file, which stay in the model either way (hidden, no contacts, when meshes are used).
- **Assumed** (no source, to calibrate in Milestone 5): position-servo gains (kp 60, 120
  for the double shoulder, 10 for the gripper; critical damping), joint damping 0.05,
  armature 0.005, friction loss 0.005. The floor is the table top at the base's bottom.
- **Wrist camera (`wrist_camera`), assumed:** placement decided by Luke (2026-12-16):
  fixed to the top of the forearm just behind the gripper, so the camera pose depends only
  on base, shoulder and elbow and the gripper stays free for the toy. Everything else is a
  placeholder until a camera and bracket are chosen: 4 cm riser, 15° downward tilt,
  vertical field of view 60°, 25 g. Renders (`tools/render_model.py`) show the fixed jaw
  and gripper in the lower part of the image. With the real mesh shapes, at the look-down
  pose (`CAMERA_POSE`) the arm covers this much of the simulated wrist image:

  | Riser (camera centre above forearm top) | Gripper closed | Gripper open 1.2 rad |
  | --- | --- | --- |
  | 2 cm | 27 % | 15 % |
  | 4 cm | 5 % | 3 % |
  | 6 cm | 0 % | 0 % |

  The box model had overstated this (45 % / 19 % / 4 % closed). 4 cm remains the
  recommendation: a thin strip at the bottom edge, while a taller riser adds lever arm and
  wobble. Riser height and tilt are still design parameters for the real bracket.

![Wrist view with 2, 4 and 6 cm risers](images/wrist_camera_riser.png)

![Scene view and wrist-camera view](images/mujoco_wrist_camera.png)

## Arrival checklist (Milestone 5)

Hardware Test Mode rules apply (docs/SAFETY.md): no animals in the room, arm clamped,
power switch within reach. Record each result in the tables above (status → Verified).

**Before any motion (arm unpowered or torque off)**
- [ ] Hardware revision, firmware version (boot output on the serial console), package
  contents, whether the 12 V 5 A supply is included.
- [ ] With a ruler/caliper: shoulder axis height above the table, shoulder→elbow axis
  distance and offset, elbow→gripper-tip length. Compare with 123.06, 236.82/30.00 and
  280.2 mm.
- [ ] Weigh the arm (826 ± 15 g stated) and, if possible, the forearm alone.
- [ ] Gripper type: confirm it is the standard gripper (FW `EEMode` 0).
- [ ] Compare the arm with the official meshes (photos next to `collision_capsules.png`):
  any part sticking out that the meshes lack (cables, screws, bracket) needs a margin.
- [ ] By hand, torque off: the elbow angle at which forearm or gripper first touches the
  upper arm (the mesh hulls say 3.114 rad; the checker allows up to 3.025).

**Read-only over USB serial (feedback `{"T":105}`)**
- [ ] Move each joint by hand with torque off; record the reported angle at each
  mechanical stop and at the init pose. Compare with the limits table and the joint
  conventions (signs, zero positions).
- [ ] Check that reported angles match the URDF convention (forearm horizontal ⇒ elbow ≈
  π/2; gripper closed ⇒ `t` ≈ π).

**Slow motion, unloaded**
- [ ] One joint at a time, small steps, low `spd`: confirm directions and that the
  firmware clamps match the table.
- [ ] Measure actual joint speed at a few `spd` values and the time to stop; this sets
  realistic `max_velocity_rad_s` values for the hardware config.
- [ ] Record step responses for sim-vs-real comparison (servo gains in the model).

**Faults**
- [ ] Behaviour on USB disconnect, host crash and power loss.
- [ ] Stopping time from torque-off and from the physical e-stop.

## Other components (planned)

| Item | Purpose | Status |
| --- | --- | --- |
| Small wide-angle USB camera | Wrist camera | To buy |
| Latching e-stop switch + 12 V wiring | Cuts arm power, independent of software | To buy |
| Mounting plate, weight, cable management, USB extension | Secure mounting | To buy |
| Stringless rigid toy (e.g. feather wand without string) | Supervised play | To buy |

Budget limit: KRW 500,000 total, including shipping and import costs.
