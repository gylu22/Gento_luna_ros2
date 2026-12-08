"""Run headless Action integration checks in an isolated ROS domain.

Run with pt210 Python after sourcing ROS and the workspace; set ROS_DOMAIN_ID
to an unused domain. This creates its own simulation, never connects to hardware.
"""

import time

import numpy as np
import rclpy
from control_msgs.action import GripperCommand
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from gento_luna_interfaces.srv import UpdateObjectAttachment

from gento_luna_mujoco_sim.sim_node import MujocoSimNode


def main():
    rclpy.init()
    sim = MujocoSimNode()
    client_node = Node('gripper_smoke_client')
    executor = SingleThreadedExecutor()
    executor.add_node(sim)
    executor.add_node(client_node)
    clients = [ActionClient(client_node, GripperCommand,
                            f'{side}_gripper/gripper_command')
               for side in ('left', 'right')]

    def wait(future, timeout=8.0):
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert future.done(), 'Action future timed out'
        return future.result()

    def send(client, width):
        goal = GripperCommand.Goal()
        goal.command.position = width
        goal.command.max_effort = 15.0
        return wait(client.send_goal_async(goal))

    try:
        for client in clients:
            assert client.wait_for_server(timeout_sec=5.0)
        for width in (0.04, 0.08, 0.0, 0.08):
            handles = [send(client, width) for client in clients]
            assert all(h.accepted for h in handles)
            for side, handle in zip(('left', 'right'), handles):
                response = wait(handle.get_result_async())
                result = response.result
                print(side, 'target=', width, 'status=', response.status,
                      'actual=', result.position, 'reached=', result.reached_goal,
                      'stalled=', result.stalled, flush=True)
                assert response.status == 4
                assert result.reached_goal or result.stalled
                assert np.isfinite(sim._data.qpos).all()
                assert result.reached_goal, 'empty-space motion failed'
                controller = sim._grippers[0 if side == 'left' else 1]
                driven = sim._data.qpos[controller.binding.qpos_address]
                follower_name = controller.binding.name.replace('10_Joint', '11_Joint')
                follower = sim._bindings_by_name[follower_name]
                assert abs(driven - sim._data.qpos[follower.qpos_address]) < 0.002
                assert abs(result.effort) <= 15.001
                if width == 0.08:
                    assert result.reached_goal, 'opening failed'
        assert not send(clients[0], 0.09).accepted
        handle = send(clients[0], 0.0)
        assert handle.accepted
        assert not send(clients[0], 0.04).accepted, 'busy goal accepted'
        cancel = wait(handle.cancel_goal_async())
        assert cancel.goals_canceling
        assert wait(handle.get_result_async()).status == 5
        controller = sim._grippers[0]
        stopped_target = controller.target
        sim._command_callback(JointState(
            name=[controller.binding.name], position=[0.04],
        ))
        for _ in range(10):
            executor.spin_once(timeout_sec=0.02)
        assert controller.target == stopped_target
        assert sim._data.ctrl[controller.actuator] == stopped_target
        reset = client_node.create_client(Trigger, 'reset_simulation')
        assert reset.wait_for_service(timeout_sec=5.0)
        handle = send(clients[1], 0.0)
        assert handle.accepted
        assert wait(reset.call_async(Trigger.Request())).success
        assert wait(handle.get_result_async()).status == 6
        client_node.destroy_client(reset)
        attachment = client_node.create_client(UpdateObjectAttachment, 'set_simulated_attachment')
        assert attachment.wait_for_service(timeout_sec=5.0)
        request = UpdateObjectAttachment.Request()
        request.operation = request.ATTACH
        request.object_name = 'target_cube'
        request.link_name = 'Arm_L_Finger_TCP'
        response = wait(attachment.call_async(request))
        assert not response.success
        assert 'grasp unconfirmed' in response.message, response.message
        assert not sim._simulated_attachments
        # Regression only: inject a monitoring record, not a successful grasp.
        # The object must remain governed by free-body dynamics even when registered.
        import mujoco
        tcp = mujoco.mj_name2id(sim._model, mujoco.mjtObj.mjOBJ_BODY, request.link_name)
        sim._simulated_attachments['target_cube'] = (tcp, [0, 0, 0], [1, 0, 0, 0])
        joint = sim._object_free_joints['target_cube']
        q = sim._model.jnt_qposadr[joint]
        v = sim._model.jnt_dofadr[joint]
        sim._data.qpos[q + 2] += 0.2
        sim._data.qvel[v:v + 6] = [0.1, 0, 0, 0, 0, 0]
        mujoco.mj_forward(sim._model, sim._data)
        initial = sim._data.qpos[q:q + 3].copy()
        for _ in range(3):
            sim._update()
        assert sim._data.qpos[q] > initial[0]
        assert sim._data.qpos[q + 2] < initial[2]
        assert sim._data.qvel[v + 2] < -0.1
        request.operation = request.CHECK_GRASP
        assert not wait(attachment.call_async(request)).success
        request.operation = request.DETACH
        assert wait(attachment.call_async(request)).success
        client_node.destroy_client(attachment)
        print('PASS: bilateral motion, mimic/force checks, invalid/busy rejection, '
              'cancellation hold, command isolation, reset abort, empty-grasp rejection, '
              'registered object retains free dynamics, lost-grasp check', flush=True)
    finally:
        for client in clients:
            client.destroy()
        executor.shutdown()
        client_node.destroy_node()
        sim.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
