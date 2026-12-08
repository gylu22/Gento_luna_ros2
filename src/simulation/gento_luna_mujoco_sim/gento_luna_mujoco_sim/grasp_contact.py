"""Require sustained, force-bearing contact with both fingers of one gripper."""

import math

class GraspContactMonitor:
    def __init__(self, duration_sec: float, minimum_force_n: float):
        self.duration_sec = duration_sec
        self.minimum_force_n = minimum_force_n
        self.since = {}

    def update(self, now, contacts, finger_pairs, objects):
        """Contacts are (body_a, body_b, normal_force_n), sampled each physics step."""
        valid = set()
        for tool, fingers in finger_pairs.items():
            for name, object_id in objects.items():
                touched = set()
                for a, b, force in contacts:
                    if not math.isfinite(force) or force < self.minimum_force_n:
                        continue
                    if a == object_id and b in fingers:
                        touched.add(b)
                    if b == object_id and a in fingers:
                        touched.add(a)
                if touched == set(fingers):
                    valid.add((tool, name))
        self.since = {key: self.since.get(key, now) for key in valid}

    def ready(self, tool, name, now):
        since = self.since.get((tool, name))
        return since is not None and now - since >= self.duration_sec

    def clear(self):
        self.since.clear()
