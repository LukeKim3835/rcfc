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
| Link lengths, joint limits, zero positions | — | **Unknown** | Check official URDF / drawings (Waveshare `roarm_ws`), else measure |
| Behaviour on host disconnect | — | **Unknown** | Test in Milestone 5 |
| Max speed / acceleration | — | **Unknown** | Official docs, then measure |

[wiki]: https://www.waveshare.com/wiki/RoArm-M2-S
[product]: https://www.waveshare.com/roarm-m2-s.htm

## Arrival checklist (Milestone 5)

- [ ] Record hardware revision, firmware version, package contents.
- [ ] Confirm the JSON command set, feedback messages and units from official docs.
- [ ] Measure joint limits, zero positions and joint directions; compare with the model.
- [ ] Test behaviour on USB disconnect, host crash and power loss.
- [ ] Measure stopping time from torque-off and from the physical e-stop.

## Other components (planned)

| Item | Purpose | Status |
| --- | --- | --- |
| Small wide-angle USB camera | Wrist camera | To buy |
| Latching e-stop switch + 12 V wiring | Cuts arm power, independent of software | To buy |
| Mounting plate, weight, cable management, USB extension | Secure mounting | To buy |
| Stringless rigid toy (e.g. feather wand without string) | Supervised play | To buy |

Budget limit: KRW 500,000 total, including shipping and import costs.
