# Project Overview

## Motivation

Cat owners who are away want to check on their cat and, when someone is at home, give it
some play. RCFC explores that with a single low-cost robotic arm: a camera on the wrist
lets the arm *look around* a room to find the cat, keep it in view, photograph it, and
move a toy for supervised play.

As a portfolio project, RCFC is meant to show engineering that a robotics programme cares
about: kinematics derived and validated by hand, simulation-first development in MuJoCo,
measured sim-to-real discrepancy, visual servoing under real latency, and a safety design
that holds up when software, communication or perception fails.

## Prior work and independent contributions

RCFC builds on an idea first explored in a **group project during the final year of
Luke Kim's undergraduate degree** (BSc Computer Science, University of Bristol). This
repository contains **no code, CAD or other material from that project**; everything here
was written from scratch for RCFC.

### The earlier group project

- Concept: an owner sends a command from a phone; a camera on a robot arm scans the room,
  detects the cat, takes a photo and sends it back; the owner can request a play session.
- Outcome: partially working. Phone–laptop–robot communication and the overall software
  architecture worked, and basic remote interaction was demonstrated.
- What went wrong: an oversized, heavy, 3D-printed open-source arm; mechanical assembly
  and servo/electrical integration consumed the schedule; hardware troubleshooting
  delayed software integration; the unsuitable design was kept because of deadline
  pressure.
- Luke's role in the team: _to be written by Luke._

### What RCFC does differently (independent work, from December 2026)

| Problem in the group project | RCFC approach |
| --- | --- |
| Custom 3D-printed, heavy arm | Commercial, pre-assembled RoArm-M2-S with bus servos and position feedback |
| Hardware blocked software | Simulation first: mock and MuJoCo backends behind one robot interface, CI without hardware |
| Integration problems found late | Common interface contract; the same code drives sim and real arm |
| Ad-hoc motion | Derived FK/IK, smooth time-parameterised trajectories with velocity/acceleration limits |
| Safety implicit | Explicit operational modes, command validation, watchdog, physical e-stop, no auto-resume |
| Demonstration only | Measured results: detection accuracy, latency, tracking error, sim-vs-real error, stop time |

Everything in this repository — architecture, code, models, experiments and
documentation — is Luke Kim's independent work, developed with AI coding assistants
(see `AGENTS.md`).
