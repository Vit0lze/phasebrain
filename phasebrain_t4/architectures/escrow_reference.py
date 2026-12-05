"""Partial ledger transaction reference; semantic auditing is caller supplied."""
from dataclasses import dataclass, field


@dataclass
class Ledger:
    budgets: list[int]
    negative: set[int] = field(default_factory=set)
    emitted: list[tuple[str, int]] = field(default_factory=list)
    rejected: list[tuple[str, int, str]] = field(default_factory=list)

    def transact(self, token: str, claim: int, prohibited: bool, votes: list[bool], quorum: int) -> bool:
        if not 0 <= claim < len(self.budgets):
            raise IndexError(claim)
        if not 1 <= quorum <= len(votes):
            raise ValueError('invalid quorum')
        if claim in self.negative or prohibited or self.budgets[claim] <= 0:
            self.rejected.append((token, claim, 'gate'))
            return False
        # Reserve before audit; a rejected token is never emitted and funds return.
        self.budgets[claim] -= 1
        if sum(votes) < quorum:
            self.budgets[claim] += 1
            self.rejected.append((token, claim, 'audit'))
            return False
        self.emitted.append((token, claim))
        return True
