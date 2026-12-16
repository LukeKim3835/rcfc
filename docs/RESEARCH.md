# Research and Evaluation

This is an engineering evaluation of a robotic system, not a study of animal behaviour.
No claims are made about a cat's emotions, mental state, health or welfare. Sessions with
a real cat are short, supervised, and stop at any sign of withdrawal or stress.

Working title: _Adaptive Robotic Play for Domestic Cats Using Real-Time Visual Behaviour
Recognition_ (the adaptive part is stretch scope).

## Research questions

1. How accurately can a low-cost robotic system locate and track a cat in a domestic
   environment?
2. How does visual-servoing performance change with perception latency and control
   parameters?
3. How closely does simulated motion of the arm correspond to its physical motion?
4. _(Stretch)_ Can adaptive interaction strategies increase voluntary engagement compared
   with fixed motion patterns?

## Metrics

| Metric | Question | Planned in |
| --- | --- | --- |
| Detection precision / recall, inference latency | 1 | W2 |
| Target acquisition time, reacquisition success rate | 1 | W6 |
| Tracking error in image space, fraction of frames centred | 1, 2 | W5–W6 |
| End-to-end latency (camera → command) | 2 | W5 |
| Joint tracking error, end-effector position error | 3 | W4–W5 |
| Sim-vs-real trajectory discrepancy | 3 | W5, W11 |
| Stop time (app Stop, watchdog, e-stop), recovery from communication loss | Safety | W5, W11 |

## Reproducibility

Each experiment will have a config file, a run id (shared with the logs), raw results in
CSV/JSON/SQLite under `data/`, and a script that regenerates its plots. Results are
reported with the number of trials. Simulated results are always labelled as simulated.
