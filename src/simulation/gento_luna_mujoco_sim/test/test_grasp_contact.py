from gento_luna_mujoco_sim.grasp_contact import GraspContactMonitor


def test_requires_both_fingers_on_same_target_with_sustained_force():
    monitor = GraspContactMonitor(0.1, 0.1)
    fingers, objects = {'left': (1, 2), 'right': (3, 4)}, {'cube': 10, 'other': 11}
    for contacts in ([], [(1, 10, 1)], [(1, 10, 1), (2, 11, 1)],
                     [(1, 10, 1), (2, 10, 0.01)]):
        monitor.update(0, contacts, fingers, objects)
        monitor.update(1, contacts, fingers, objects)
        assert not monitor.ready('left', 'cube', 1)
    contacts = [(10, 1, 1), (2, 10, 1)]
    monitor.update(2, contacts, fingers, objects)
    assert not monitor.ready('left', 'cube', 2.05)
    monitor.update(2.11, contacts, fingers, objects)
    assert monitor.ready('left', 'cube', 2.11)
    assert not monitor.ready('right', 'cube', 2.11)
    monitor.update(2.12, [], fingers, objects)
    assert not monitor.ready('left', 'cube', 2.12)
    monitor.update(3, contacts, fingers, objects)
    monitor.clear()
    assert not monitor.ready('left', 'cube', 4)
