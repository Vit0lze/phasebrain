"""Partial reference: dependency-local revision and fixed-point controller.

The caller supplies tension and repair. This is not a trained language model,
KV implementation, or queue job.
"""
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Seam:
    value: Any
    depends_on: tuple[str, ...] = ()


def affected(seams: dict[str, Seam], roots: set[str]) -> set[str]:
    if not roots <= seams.keys():
        raise KeyError(roots - seams.keys())
    result = set(roots)
    while True:
        expanded = result | {k for k, s in seams.items() if result.intersection(s.depends_on)}
        if expanded == result:
            return result
        result = expanded


def revise(seams: dict[str, Seam], tensions: dict[str, float], threshold: float,
           repair: Callable[[str, Seam], Seam]) -> set[str]:
    roots = {key for key, t in tensions.items() if t > threshold}
    targets = affected(seams, roots)
    # All repairs observe the pre-revision snapshot, then commit together.
    updates = {key: repair(key, seams[key]) for key in targets}
    seams.update(updates)
    return targets


def decide(history: list[dict[str, float]], threshold: float, stable_steps: int,
           exhausted: bool = False) -> tuple[str, tuple[str, ...]]:
    if stable_steps < 1:
        raise ValueError('stable_steps must be positive')
    if len(history) >= stable_steps and all(all(t <= threshold for t in row.values()) for row in history[-stable_steps:]):
        return 'emit', ()
    if exhausted:
        return 'abstain', tuple(sorted(k for k, t in (history[-1] if history else {}).items() if t > threshold))
    return 'continue', ()
