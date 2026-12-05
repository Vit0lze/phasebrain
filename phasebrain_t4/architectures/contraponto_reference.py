"""Partial homeostasis and cadence reference, without learned voices/performer."""
from math import sqrt


def advance(discord: list[float], metabolic: float, alpha: float, beta: float) -> float:
    if not discord or any(not 0 <= x <= 1 for x in discord):
        raise ValueError('discord must be a nonempty vector in [0, 1]')
    if not 0 <= metabolic <= 1 or alpha < 0 or beta < 0:
        raise ValueError('invalid metabolic parameters')
    mean = sum(discord) / len(discord)
    return min(1.0, max(0.0, metabolic - alpha * mean + beta * (1 - mean)))


def decision(history: list[list[float]], metabolic: float, k: int, epsilon: float,
             assert_limit: float, max_steps: int) -> str:
    if k < 2 or epsilon < 0 or max_steps < 1:
        raise ValueError('invalid cadence parameters')
    if history and (not history[0] or any(len(v) != len(history[0]) for v in history)):
        raise ValueError('inconsistent discord dimensions')
    # Exhaustion has priority: an exhausted voice cannot assert.
    if metabolic <= 0:
        return 'ask'
    recent = history[-k:]
    if len(recent) == k and all(sqrt(sum((a-b)**2 for a, b in zip(x, y))) < epsilon for x, y in zip(recent, recent[1:])):
        return 'assert' if sum(recent[-1]) / len(recent[-1]) <= assert_limit else 'hedge'
    return 'ask' if len(history) >= max_steps else 'continue'
