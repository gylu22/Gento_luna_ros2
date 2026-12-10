from pathlib import Path

import numpy as np
import pytest

from gento_luna_mujoco_sim.dynamics import PinocchioDynamics
from gento_luna_mujoco_sim.model import resolve_joint_bindings, set_position_targets


DESCRIPTION_DIR = (
    Path(__file__).resolve().parents[3]
    / "description"
    / "gento_luna_description"
)
MODEL_PATH = DESCRIPTION_DIR / "MJCF" / "Gento_Luna_V3_0_M6SLite_750_D405GA_Gripper.xml"
URDF_PATH = DESCRIPTION_DIR / "urdf" / "gento_luna.urdf"


def test_pinocchio_nonlinear_effects_match_mujoco_bias() -> None:
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("pinocchio")

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    bindings = resolve_joint_bindings(mujoco, model)
    by_name = {binding.name: binding for binding in bindings}
    dynamics = PinocchioDynamics(
        URDF_PATH,
        bindings,
        gravity=tuple(float(v) for v in model.opt.gravity),
    )

    test_pose = {
        "Gento_Luna_Leg_J2_Joint": 0.30,
        "Gento_Luna_Leg_J4_Joint": -0.35,
        "Joint1_L": -0.963,
        "Joint2_L": 1.546,
        "Joint3_L": 1.616,
        "Joint4_L": -2.047,
        "Joint1_R": -2.105,
        "Joint2_R": -1.443,
        "Joint3_R": 1.551,
        "Joint4_R": -2.064,
    }
    for name, q_val in test_pose.items():
        b = by_name[name]
        data.qpos[b.qpos_address] = q_val
        data.qvel[b.dof_address] = 0.25

    mujoco.mj_forward(model, data)
    nle = dynamics.nonlinear_effects(data.qpos, data.qvel)

    gripper_joints = {"Arm_L10_Joint", "Arm_L11_Joint", "Arm_R10_Joint", "Arm_R11_Joint"}
    for b in bindings:
        if b.actuator_id is None or b.name in gripper_joints:
            continue
        pin_tau = float(nle[dynamics.pinocchio_velocity_index(b.name)])
        mj_tau = float(data.qfrc_bias[b.dof_address])
        assert pin_tau == pytest.approx(mj_tau, abs=1.0e-3), f"mismatch on {b.name}"


def test_dynamics_feedforward_adds_to_pd_actuator_torque() -> None:
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("pinocchio")

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    bindings = resolve_joint_bindings(mujoco, model)
    by_name = {binding.name: binding for binding in bindings}
    dynamics = PinocchioDynamics(
        URDF_PATH,
        bindings,
        gravity=tuple(float(v) for v in model.opt.gravity),
    )

    binding = by_name["Joint4_L"]
    aid = binding.actuator_id
    kp = float(model.actuator_gainprm[aid, 0])
    kv = float(-model.actuator_biasprm[aid, 2])
    data.qpos[binding.qpos_address] = -0.50
    data.qvel[binding.dof_address] = 0.20

    set_position_targets(model, data, by_name, ["Joint4_L"], [-0.49], velocities=[0.30])
    nle = dynamics.nonlinear_effects(data.qpos, data.qvel)
    tau_nle = float(nle[dynamics.pinocchio_velocity_index("Joint4_L")])
    model.actuator_biasprm[aid, 0] = kv * 0.30 + tau_nle
    mujoco.mj_forward(model, data)

    expected = float(
        np.clip(
            kp * (-0.49 - (-0.50)) + kv * (0.30 - 0.20) + tau_nle,
            model.actuator_forcerange[aid, 0],
            model.actuator_forcerange[aid, 1],
        )
    )
    assert data.actuator_force[aid] == pytest.approx(expected, abs=1.0e-5)
