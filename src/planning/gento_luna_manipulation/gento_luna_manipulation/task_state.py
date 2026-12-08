"""Pure grasp-task attachment transaction state."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GraspAttachmentState:
    """Track physical-grasp registration and planner collision attachment.

    simulation_attached is a legacy field name: it denotes monitoring only,
    never a weld or kinematic constraint. object_attached reports transaction
    registration, not proof that friction can support the payload.
    """

    simulation_attached: bool = False
    planner_prepared: bool = False
    planner_attached: bool = False

    @property
    def object_attached(self) -> bool:
        """Return true once either system owns an attachment side effect."""
        return self.simulation_attached or self.planner_attached

    @property
    def committed(self) -> bool:
        """Return true when simulation and planner agree on the attachment."""
        return self.simulation_attached and self.planner_attached

    @property
    def needs_simulation_rollback(self) -> bool:
        """Return true for the only automatically recoverable partial state."""
        return self.simulation_attached and not self.planner_attached

    @property
    def needs_planner_restore(self) -> bool:
        """Return true while the target world obstacle remains disabled."""
        return self.planner_prepared and not self.planner_attached

    def mark_planner_prepared(self) -> None:
        if self.planner_prepared or self.planner_attached:
            raise RuntimeError("planner scene is already prepared or attached")
        self.planner_prepared = True

    def mark_simulation_attached(self) -> None:
        if self.simulation_attached:
            raise RuntimeError("simulation attachment is already active")
        self.simulation_attached = True

    def mark_planner_attached(self) -> None:
        if not self.simulation_attached:
            raise RuntimeError(
                "planner attachment requires simulation attachment"
            )
        if not self.planner_prepared:
            raise RuntimeError("planner attachment requires scene preparation")
        if self.planner_attached:
            raise RuntimeError("planner attachment is already active")
        self.planner_prepared = False
        self.planner_attached = True

    def mark_simulation_detached(self) -> None:
        if self.planner_attached:
            raise RuntimeError("cannot detach simulation after planner commit")
        self.simulation_attached = False

    def mark_planner_restored(self) -> None:
        if self.planner_attached:
            raise RuntimeError("cannot restore an attached planner payload")
        self.planner_prepared = False
