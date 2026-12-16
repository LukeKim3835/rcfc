# Safety

Animal welfare is a requirement, not a feature. The robot must stay safe through
foreseeable hardware, software, communication and perception failures.

## Operational modes

Selected by `mode` in the configuration (`rcfc.config.OperationalMode`).

| Mode | Physical actuation | People / animals | Allowed |
| --- | --- | --- | --- |
| `simulation` (default) | Never | — | Algorithm development, fault injection |
| `hardware_test` | Yes, after explicit opt-in | No animals within reach; operator present | Controlled testing of the real arm |
| `supervised_interaction` | Yes, after explicit opt-in | A responsible person physically present, able to intervene | Play with approved stringless toys, conservative limits |
| `unattended_monitoring` | Only validated animal-safe mechanisms | Nobody required | Observation and photography only; no play |

## Enabling physical actuation

Enforced at configuration load time (Milestone 1A). All of the following must be set
explicitly, otherwise the configuration is rejected:

1. `robot.backend = "waveshare"`
2. `mode` is not `simulation`
3. `robot.allow_physical_actuation = true`
4. `robot.serial_port` is set (never auto-detected)

## Rules

- Ordinary string-based toys are never used for unattended interaction; remote video is
  not supervision for string toys.
- A **physical emergency stop** cuts the arm's 12 V supply, independent of all software.
- On communication loss, a **locally enforced safe state** has priority.
- **No automatic homing** after a fault unless that recovery path has been validated.
- **No automatic resumption** of interrupted motion after reconnection or reboot.
- Servo load feedback is **not** treated as adequate contact safety.
- Learned or adaptive behaviour always runs behind deterministic safety constraints; no
  reinforcement-learning exploration on a live animal.
- Testing progresses: simulation → unloaded hardware → representative objects →
  supervised interaction, each stage validated before the next.

## Safety features and status

| Feature | Status |
| --- | --- |
| Simulation default, explicit actuation opt-in | Implemented (1A) |
| Command validation, joint limits, mode restrictions | Planned (1B) |
| Velocity, acceleration and workspace limits | Planned (2C) |
| Host watchdog, Fault state, no motion after restart | Planned (5) |
| Physical e-stop | Planned (5, hardware) |
| Session time limits, supervised-mode gate for play | Planned (7) |
| Firmware heartbeat timeout | Stretch |
