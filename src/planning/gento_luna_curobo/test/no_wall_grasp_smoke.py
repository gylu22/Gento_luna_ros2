"""Headless real-GPU grasp checks. Refuses a world with any bin walls."""
from pathlib import Path
import json

from gento_luna_curobo.backend import CuroboBackend, PlannerOptions


def main():
    import mujoco
    from gento_luna_mujoco_sim.scene import load_model_with_scene
    from gento_luna_mujoco_sim.model import resolve_joint_bindings, set_position_targets
    root = Path(__file__).resolve().parents[4]
    config = root / 'src/planning/gento_luna_curobo/config/gento_luna.yml'
    world = root / 'src/description/gento_luna_description/config/world_scene.yml'
    model = load_model_with_scene(mujoco, root / 'src/description/gento_luna_description/MJCF/Gento_Luna_V3_0_M6SLite_750_D405GA_Gripper.xml', world)
    data = mujoco.MjData(model)
    bindings = {b.name: b for b in resolve_joint_bindings(mujoco, model)}
    with CuroboBackend(config, world, PlannerOptions(num_ik_seeds=32, num_trajopt_seeds=4)) as backend:
        assert not any(n.startswith('bin_') and n != 'bin_bottom' for n in backend.world_object_names)
        backend.warmup(iterations=1)
        backend.enable_world_object('target_cube', enable=False)
        start = backend.default_positions
        target = [0.8, 0.2, 0.73, 0.7071067812, 0.7071067812, 0, 0]
        for hold in (True, False):
            result = backend.plan_grasp(
                start, 'Arm_L_Finger_TCP', [target], approach_axis='y',
                approach_offset_m=0.15, approach_in_tool_frame=True,
                path_tolerance=(0.02, 0.1), disable_collision_links=(),
                hold_inactive_arm=hold,
            )
            report = dict(hold=hold, success=backend.succeeded(result), status=result.status)
            if backend.succeeded(result):
                a, b = backend.grasp_phase_plans(result)
                dynamics = mujoco.MjData(model)
                for name, value in zip(backend.joint_names, start):
                    dynamics.qpos[bindings[name].qpos_address] = value
                for binding in bindings.values():
                    if binding.actuator_id is not None:
                        dynamics.ctrl[binding.actuator_id] = dynamics.qpos[binding.qpos_address]
                mujoco.mj_forward(model, dynamics)
                for label, path in [('approach', a), ('insertion', b)]:
                    names = list(path.joint_names)
                    q = path.position.reshape(-1, len(names))
                    indices = [names.index(f'Joint{i}_R') for i in range(1, 8)]
                    initial = q.new_tensor([start[backend.joint_names.index(names[i])] for i in indices])
                    report[label + '_right_max_delta_rad'] = float((q[:, indices] - initial).abs().max())
                    endpoint = [float(q[-1, names.index(n)]) for n in backend.joint_names]
                    right_start = backend.compute_tool_poses(start)['Arm_R_Finger_TCP']
                    right_end = backend.compute_tool_poses(endpoint)['Arm_R_Finger_TCP']
                    report[label + '_right_tcp_endpoint_translation_m'] = sum((a-b)**2 for a,b in zip(right_start[:3], right_end[:3]))**0.5
                    hits = {}
                    for row in q.detach().cpu().tolist():
                        for name, position in zip(names, row):
                            if name in bindings:
                                data.qpos[bindings[name].qpos_address] = position
                        mujoco.mj_forward(model, data)
                        for contact in data.contact:
                            a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or ''
                            b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or ''
                            if contact.dist < -0.001 and (a == 'bin_bottom' or b == 'bin_bottom'):
                                pair = '/'.join(sorted((a,b)))
                                hits[pair] = min(hits.get(pair, 0), float(contact.dist))
                    report[label + '_mujoco_bin_penetrations_m'] = hits
                    samples = q.detach().cpu().numpy()
                    velocities = path.velocity.reshape(-1, len(names)).detach().cpu().numpy()
                    dt = float(path.dt.reshape(-1)[0])
                    duration = (len(samples)-1) * dt
                    hits, max_error, worst_joint, worst_force = {}, 0.0, '', 0.0
                    for step in range(int(duration / model.opt.timestep) + 1):
                        t = min(step * model.opt.timestep / dt, len(samples)-1)
                        i = min(int(t), len(samples)-2)
                        fraction = t-i
                        desired = samples[i] * (1-fraction) + samples[i+1]*fraction
                        velocity = velocities[i]*(1-fraction) + velocities[i+1]*fraction
                        set_position_targets(model, dynamics, bindings, names, desired.tolist(), velocity.tolist())
                        mujoco.mj_step(model, dynamics)
                        errors = [(abs(float(dynamics.qpos[bindings[n].qpos_address])-p), n)
                                  for n,p in zip(names,desired) if n in bindings]
                        error, joint_name = max(errors)
                        if error > max_error:
                            max_error, worst_joint = error, joint_name
                            actuator = bindings[joint_name].actuator_id
                            worst_force = float(dynamics.actuator_force[actuator])
                        for contact in dynamics.contact:
                            ga = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or ''
                            gb = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or ''
                            if contact.dist < -0.001 and (ga == 'bin_bottom' or gb == 'bin_bottom') and ('Arm_' in ga or 'Arm_' in gb):
                                pair = '/'.join(sorted((ga,gb)))
                                hits[pair] = min(hits.get(pair,0),float(contact.dist))
                    report[label + '_dynamic_bin_penetrations_m'] = hits
                    report[label + '_dynamic_max_joint_error'] = float(max_error)
                    report[label + '_dynamic_worst_joint'] = worst_joint
                    report[label + '_dynamic_force_at_worst_error_n_or_nm'] = worst_force
            print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
