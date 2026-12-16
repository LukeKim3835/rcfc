"""Check that the RCFC MJCF model has the same kinematics as Waveshare's official URDF.

Downloads the RoArm-M2 URDF from waveshareteam/roarm_ws at a pinned commit, removes the
mesh geometry and xacro includes (MuJoCo only needs the kinematic tree for this check),
loads it with MuJoCo's URDF importer and compares the tool-centre-point position of both
models over random joint configurations.

    uv run --extra sim python tools/check_mjcf_against_urdf.py

Needs network access to raw.githubusercontent.com. Not part of the test suite because of
that; the result is recorded in docs/HARDWARE.md.
"""

from __future__ import annotations

import re
import sys
import urllib.request
from pathlib import Path

import mujoco
import numpy as np

COMMIT = "40dbd84b553695212fab713e8465f817ba95454d"
URL = (
    f"https://raw.githubusercontent.com/waveshareteam/roarm_ws/{COMMIT}/"
    "src/roarm_main/roarm_description/urdf/roarm_m2/roarm_m2.xacro"
)
MJCF = Path(__file__).resolve().parents[1] / "src/rcfc/sim/models/roarm_m2s.xml"
JOINTS = ("base", "shoulder", "elbow", "gripper")
URDF_JOINTS = ("base_link_to_link1", "link1_to_link2", "link2_to_link3", "link3_to_gripper_link")


def load_urdf() -> mujoco.MjModel:
    text = urllib.request.urlopen(URL, timeout=30).read().decode()
    text = re.sub(r"<xacro:include[^>]*/>", "", text)
    text = re.sub(r"<visual>.*?</visual>", "", text, flags=re.S)
    text = re.sub(r"<collision>.*?</collision>", "", text, flags=re.S)
    # Keep the TCP frame: give the massless hand_tcp link a tiny body so it survives import.
    text = text.replace(
        '<link name="hand_tcp"></link>',
        '<link name="hand_tcp"><inertial><mass value="1e-6"/>'
        '<inertia ixx="1e-9" iyy="1e-9" izz="1e-9" ixy="0" ixz="0" iyz="0"/></inertial></link>',
    )
    text = text.replace('xmlns:xacro="http://www.ros.org/wiki/xacro"', "")
    # Keep fixed-joint child bodies instead of merging them into their parents.
    text = text.replace(
        '<robot name="roarm_m2" >',
        '<robot name="roarm_m2"><mujoco><compiler fusestatic="false"/></mujoco>',
    )
    return mujoco.MjModel.from_xml_string(text)


def main() -> int:
    urdf = load_urdf()
    mjcf = mujoco.MjModel.from_xml_path(str(MJCF))
    du, dm = mujoco.MjData(urdf), mujoco.MjData(mjcf)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(500):
        q = [rng.uniform(*mjcf.joint(j).range) for j in JOINTS]
        for name, value in zip(URDF_JOINTS, q, strict=True):
            du.qpos[urdf.joint(name).qposadr[0]] = value
        for name, value in zip(JOINTS, q, strict=True):
            dm.qpos[mjcf.joint(name).qposadr[0]] = value
        mujoco.mj_kinematics(urdf, du)
        mujoco.mj_kinematics(mjcf, dm)
        err = np.linalg.norm(du.body("hand_tcp").xpos - dm.site("tcp").xpos)
        worst = max(worst, float(err))
    print(f"max TCP position difference over 500 random poses: {worst * 1000:.6f} mm")
    return 0 if worst < 1e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
