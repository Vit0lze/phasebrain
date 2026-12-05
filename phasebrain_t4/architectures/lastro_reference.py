"""LASTRO accounting reference; caller supplies claims and reserve estimates.

No learned differentiable ledger, reserve auditor, renderer or training is
implemented. The reserve vector is required for every claim and scores do not
establish the truth of a claim.
"""
from dataclasses import dataclass
import math


@dataclass
class Claim:
    name: str
    strength: float
    reserves: tuple
    central: bool
    status: str = 'POST'
    was_published: bool = False


def clear(claim):
    if not math.isfinite(claim.strength) or not 0 <= claim.strength <= 1:
        raise ValueError('invalid strength')
    if len(claim.reserves) != 4 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in claim.reserves):
        raise ValueError('four reserves in [0,1] required')
    if claim.strength <= min(claim.reserves):
        claim.status = 'SETTLED'
        claim.was_published = True
        return 'assert'
    claim.status = 'ASK' if claim.central else 'HYPOTHESIS'
    return 'ask' if claim.central else 'hypothesis'


def challenge(claim, reserves):
    """A previously published claim must retract if it becomes insolvent."""
    old_published = claim.was_published
    claim.reserves = tuple(reserves)
    claim.status = 'CHALLENGE'
    decision = clear(claim)
    if old_published and decision != 'assert':
        claim.status = 'VOID'
        claim.was_published = False
        return 'retract'
    return decision
