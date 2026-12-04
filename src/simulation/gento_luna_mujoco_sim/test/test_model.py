from pathlib import Path

import numpy as np
import pytest

from gento_luna_mujoco_sim.model import (
    resolve_joint_bindings,
    set_position_targets,
)


MODEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "description"
    / "gento_luna_description"
    / "MJCF"
    / "Gento_Luna_V3_0_M6SLite_750_D405GA_Gripper.xml"
)


def load_model():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    return mujoco, model, mujoco.MjData(model)


def test_official_model_contract() -> None:
    mujoco, model, _ = load_model()
    bindings = resolve_joint_bindings(mujoco, model)
    actuated = [binding for binding in bindings if binding.actuator_id is not None]
    assert model.njnt == 34
    assert model.nu == 32
    assert len(bindings) == 34
    assert len(actuated) == 32
    names = {binding.name for binding in actuated}
    assert "Arm_L_Finger_TCP" not in names
    assert "Arm_R_Finger_TCP" not in names
    assert {f"Joint{index}_{side}" for index in range(1, 8) for side in "LR"} <= names


def test_position_targets_are_clamped_and_unknown_joints_are_reported() -> None:
    mujoco, model, data = load_model()
    bindings = resolve_joint_bindings(mujoco, model)
    by_name = {binding.name: binding for binding in bindings}
    unknown = set_position_targets(
        model,
        data,
        by_name,
        ["Joint1_L", "not_a_joint"],
        [100.0, 0.0],
    )
    binding = by_name["Joint1_L"]
    assert unknown == ["not_a_joint"]
    assert data.ctrl[binding.actuator_id] == pytest.approx(
        model.actuator_ctrlrange[binding.actuator_id, 1]
    )
    assert np.isfinite(data.ctrl).all()
