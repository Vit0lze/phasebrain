"""Partial field/controller reference. Witness outputs are supplied externally."""
from dataclasses import dataclass


@dataclass
class Field:
    weights: list[float]
    essential: list[bool]
    active: list[bool]

    def tension(self, violations: list[float]) -> float:
        if not (len(self.weights) == len(self.essential) == len(self.active) == len(violations)):
            raise ValueError('field dimensions differ')
        if any(not 0 <= v <= 1 for v in violations) or any(w < 0 for w in self.weights):
            raise ValueError('invalid violation or weight')
        # Explicit choice for the unspecified asymmetric aggregator: weighted sum.
        return sum(w * v for w, v, active in zip(self.weights, violations, self.active) if active)

    def relax(self, index: int) -> None:
        if self.essential[index]:
            raise ValueError('essential invariant cannot be relaxed')
        self.active[index] = False

    def gate(self, violations: list[float], threshold: float) -> tuple[str, tuple[int, ...], float]:
        tension = self.tension(violations)
        tag = tuple(i for i, active in enumerate(self.active) if active)
        return ('emit' if tension <= threshold else 'unknown', tag, tension)
