"""Unit tests for the 22-DOF fixed-base acceleration-level QP-WBC."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from gento_luna_wbc.integrator import AntiWindupIntegrator
from gento_luna_wbc.pinocchio_model import FixedBasePinocchioModel
from gento_luna_wbc.qp_wbc import AccelerationQpWbc, WbcConfig
from gento_luna_wbc.trajectory_sampler import TrajectorySample, interpolate_reference


REPO_ROOT = Path(__file__).resolve().parents[4]
URDF_PATH = (
    REPO_ROOT
    / "src"
    / "description"
    / "gento_luna_description"
    / "urdf"
    / "gento_luna.urdf"
)
JOINTS_YAML = (
    REPO_ROOT
    / "src"
    / "control"
    / "gento_luna_trajectory_executor"
    / "config"
    / "controlled_joints.yaml"
)


def _load_controlled_joints() -> list[str]:
    return list(yaml.safe_load(JOINTS_YAML.read_text())["controlled_joints"])


def test_pinocchio_model_includes_base_link_mass_and_spd_inertia() -> None:
    pytest.importorskip("pinocchio")
    joints = _load_controlled_joints()
    model = FixedBasePinocchioModel(URDF_PATH, joints)
    assert model.dof == 22

    q0 = np.zeros(22)
    v0 = np.zeros(22)
    dyn = model.update(q0, v0)
    assert dyn.mass_matrix.shape == (22, 22)
    assert np.allclose(dyn.mass_matrix, dyn.mass_matrix.T, atol=1e-9)
    eigvals = np.linalg.eigvalsh(dyn.mass_matrix)
    assert float(np.min(eigvals)) > 0.0
    # Whole-body zero-pose CoM including base_Link (69.1 kg) is near origin.
    assert abs(float(dyn.com_xy[0])) < 0.01
    assert abs(float(dyn.com_xy[1])) < 0.01
    assert dyn.j_com_xy.shape == (2, 22)


def test_qp_wbc_enforces_torque_limits_and_solves_fast() -> None:
    pytest.importorskip("pinocchio")
    joints = _load_controlled_joints()
    model = FixedBasePinocchioModel(URDF_PATH, joints)
    cfg = WbcConfig(
        dt_sec=0.01,
        track_kp=200.0,
        track_kd=20.0,
        torque_margin_ratio=0.15,
        enable_com_constraint=True,
    )
    wbc = AccelerationQpWbc(
        model.joint_names, model.q_min, model.q_max, model.v_max, model.tau_max, cfg
    )

    q = np.zeros(22)
    v = np.zeros(22)
    # Large reference step that would violate wrist/shoulder torque limits without QP.
    q_ref = np.full(22, 0.5)
    v_ref = np.zeros(22)
    a_ref = np.full(22, 8.0)

    dyn = model.update(q, v)
    res = wbc.solve(q, v, q_ref, v_ref, a_ref, dyn)
    assert res.solved
    assert np.all(np.isfinite(res.qdd))
    assert np.all(np.isfinite(res.tau_ff))
    # Torque feedforward must respect margined URDF effort limits (within OSQP tol).
    allowed = model.tau_max * (1.0 - cfg.torque_margin_ratio) + 0.25
    assert np.all(np.abs(res.tau_ff) <= allowed)
    assert res.solve_time_ms < 25.0


def test_qp_wbc_remains_feasible_with_com_slack_near_boundary() -> None:
    pytest.importorskip("pinocchio")
    joints = _load_controlled_joints()
    model = FixedBasePinocchioModel(URDF_PATH, joints)
    # Intentionally tight CoM box so the slack variable must activate cleanly.
    cfg = WbcConfig(
        enable_com_constraint=True,
        com_support_bounds_m=(-0.001, 0.001, -0.001, 0.001),
        com_margin_m=0.0,
        com_slack_weight=20000.0,
    )
    wbc = AccelerationQpWbc(
        model.joint_names, model.q_min, model.q_max, model.v_max, model.tau_max, cfg
    )
    q = np.zeros(22)
    v = np.zeros(22)
    dyn = model.update(q, v)
    res = wbc.solve(q, v, q, v, np.zeros(22), dyn)
    assert res.solved
    assert np.all(np.isfinite(res.qdd))


def test_anti_windup_integrator_clamps_to_measured_window_and_limits() -> None:
    integrator = AntiWindupIntegrator(
        q_min=[-1.0, -1.0],
        q_max=[1.0, 1.0],
        v_max=[2.0, 2.0],
        max_pos_error_rad=0.05,
        max_vel_error_radps=0.5,
    )
    q_meas = np.array([0.0, 0.98])
    v_meas = np.array([0.0, 0.0])
    integrator.reset(q_meas, v_meas)

    for _ in range(50):
        q_cmd, v_cmd = integrator.step([10.0, 10.0], 0.01, q_meas, v_meas)

    # First joint clamped by anti-windup window (+0.05 rad from q_meas=0.0).
    assert q_cmd[0] == pytest.approx(0.05)
    assert v_cmd[0] == pytest.approx(0.5)
    # Second joint clamped by hard upper limit (+1.0 rad).
    assert q_cmd[1] == pytest.approx(1.0)


def test_interpolate_reference_hermite_and_accelerations() -> None:
    samples = [
        TrajectorySample(
            time_sec=0.0,
            positions=np.array([0.0, 0.0]),
            velocities=np.array([0.0, 0.0]),
            accelerations=np.array([1.0, -1.0]),
        ),
        TrajectorySample(
            time_sec=1.0,
            positions=np.array([1.0, -1.0]),
            velocities=np.array([0.0, 0.0]),
            accelerations=np.array([-1.0, 1.0]),
        ),
    ]
    q_mid, v_mid, a_mid = interpolate_reference(samples, 0.5)
    assert np.allclose(q_mid, [0.5, -0.5])
    assert np.allclose(v_mid, [1.5, -1.5])
    assert np.allclose(a_mid, [0.0, 0.0])

    q_end, v_end, a_end = interpolate_reference(samples, 2.0)
    assert np.allclose(q_end, [1.0, -1.0])
    assert np.allclose(v_end, [0.0, 0.0])
    assert np.allclose(a_end, [0.0, 0.0])


def test_tracking_only_id_wbc_follows_reference_acceleration_within_torque_limits() -> None:
    pytest.importorskip("pinocchio")
    joints = _load_controlled_joints()
    model = FixedBasePinocchioModel(URDF_PATH, joints)
    cfg = WbcConfig(
        dt_sec=0.01,
        track_kp=0.0,
        track_kd=0.0,
        weight_track=1000.0,
        weight_jerk=0.5,
        weight_body=0.0,
        weight_head=0.0,
        torque_margin_ratio=0.15,
        enable_com_constraint=False,
    )
    wbc = AccelerationQpWbc(
        model.joint_names, model.q_min, model.q_max, model.v_max, model.tau_max, cfg
    )
    q = np.zeros(22)
    v = np.zeros(22)
    dyn = model.update(q, v)

    # Mild reference acceleration: should be tracked almost identically.
    a_mild = np.full(22, 0.5)
    res_mild = wbc.solve(q, v, q, v, a_mild, dyn)
    assert res_mild.solved
    assert np.allclose(res_mild.qdd, a_mild, atol=0.02)

    # Aggressive reference acceleration: tau_ff stays strictly within margined limits.
    a_high = np.full(22, 10.0)
    res_high = wbc.solve(q, v, q, v, a_high, dyn)
    assert res_high.solved
    allowed = model.tau_max * (1.0 - cfg.torque_margin_ratio) + 0.25
    assert np.all(np.abs(res_high.tau_ff) <= allowed)
