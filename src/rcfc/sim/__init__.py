"""MuJoCo simulation.

MJCF model, virtual camera, simulated targets and fault injection (Milestones 2A, 3B).
Importing this package does not import MuJoCo; ``rcfc.sim.model`` and ``rcfc.sim.arm`` do.
"""

from pathlib import Path

MODEL_PATH = Path(__file__).with_name("models") / "roarm_m2s.xml"
