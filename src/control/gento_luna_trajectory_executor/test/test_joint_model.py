from pathlib import Path

import pytest

from gento_luna_trajectory_executor.joint_model import (
    load_joint_model,
    ordered_values,
)


PACKAGE_ROOT = Path(__file__).parents[1]
WORKSPACE_SRC = PACKAGE_ROOT.parents[1]
CONFIG_PATH = PACKAGE_ROOT / "config" / "controlled_joints.yaml"
URDF_PATH = (
    WORKSPACE_SRC
    / "description"
    / "gento_luna_description"
    / "urdf"
    / "gento_luna.urdf"
)


def test_joint_model_matches_description() -> None:
    model = load_joint_model(CONFIG_PATH, URDF_PATH)
    assert len(model.names) == 22
    assert model.names[0] == "Gento_Luna_Leg_J1_Joint"
    assert model.names[-1] == "Head_J2_Joint"
    assert all(limit.lower < limit.upper for limit in model.limits.values())
    assert all(limit.velocity > 0.0 for limit in model.limits.values())


def test_ordered_values_reorders_and_rejects_missing() -> None:
    expected = ("joint_a", "joint_b")
    assert ordered_values(
        ("joint_b", "joint_a"), (2.0, 1.0), expected
    ) == [1.0, 2.0]
    with pytest.raises(ValueError, match="missing controlled joints"):
        ordered_values(("joint_a",), (1.0,), expected)
