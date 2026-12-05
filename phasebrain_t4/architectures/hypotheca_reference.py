"""Hypotheca bounded symbolic sentence protocol; no NLI or language model.

Only structured propositions are audited by exact equality; no claim is made
about natural-language entailment. Caller supplies a calibrated confidence.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import math


@dataclass(frozen=True)
class Pledge:
    subject: str
    relation: str
    obj: str
    polarity: bool
    evidence: str
    confidence: float

    def __post_init__(self):
        if self.evidence not in {'document', 'memory', 'inference', 'unknown'}:
            raise ValueError('invalid evidence')
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError('invalid confidence')

    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, ensure_ascii=False,
                                         separators=(',', ':')).encode()).hexdigest()


def sentence(pledge, realize, threshold, max_rehearsals, ledger):
    """Register pledge before invoking realize; audit structured claims only.

    The callback receives the original pledge and trial index. Breach cannot be
    repaired by mutating the preregistered pledge. Exhaustion abstains.
    """
    if not 0 <= threshold <= 1 or max_rehearsals < 0:
        raise ValueError('invalid controls')
    digest = pledge.digest()
    entry = {'pledge': asdict(pledge), 'hash': digest, 'trials': []}
    ledger.append(entry)
    if pledge.confidence < threshold or pledge.evidence == 'unknown':
        entry['outcome'] = 'abstain'
        return entry
    target = (pledge.subject, pledge.relation, pledge.obj, pledge.polarity)
    for i in range(max_rehearsals + 1):
        result = tuple(realize(pledge, i))
        breach = float(result != target)
        entry['trials'].append({'claim': result, 'breach': breach})
        if not breach:
            entry['outcome'] = 'settled'
            return entry
    entry['outcome'] = 'abstain'
    return entry
