"""Optimizer-boundary decisions for G2-B; not wired to either trainer."""
from dataclasses import dataclass


@dataclass
class Boundaries:
    branch_step: int = 19_465
    unique_target: int = 5_000_000
    milestone_saved: bool = False
    branch_saved: bool = False

    def decisions(self, completed_step: int, unique_labels: int) -> tuple[str, ...]:
        """Call only after an optimizer update, before the next batch is drawn.

        A caller must persist these flags atomically with the actual checkpoint;
        a decision on its own is not proof that a checkpoint was saved.
        """
        if self.branch_step <= 0 or self.unique_target <= 0 or completed_step < 1 or unique_labels < 0:
            raise ValueError("invalid boundary configuration or counts")
        if completed_step > self.branch_step and not self.branch_saved:
            raise RuntimeError("branch boundary was passed without saving")
        result = []
        if not self.milestone_saved and unique_labels >= self.unique_target:
            result.append("unique_checkpoint")
        if completed_step == self.branch_step and not self.branch_saved:
            result.extend(("branch_checkpoint", "hold"))
        return tuple(result)

    def mark_saved(self, decisions: tuple[str, ...]) -> None:
        if "unique_checkpoint" in decisions:
            self.milestone_saved = True
        if "branch_checkpoint" in decisions:
            self.branch_saved = True

    def qat_enabled(self, zero_based_step: int) -> bool:
        if zero_based_step < 0:
            raise ValueError("negative optimizer step")
        return zero_based_step >= self.branch_step
