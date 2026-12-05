"""FIADOR: deterministic append-only graph and escrow micro-reference.

Caller supplies propositions and support; no adversarial or learned verifier is
implied by a ledger operation. This is not the complete architecture.
"""
from dataclasses import dataclass, asdict
import hashlib
import json

@dataclass(frozen=True)
class Claim:
    content: str
    bond: str
    scope: str
    valid_until: int
    burden: str
    stake: float
    dependencies: tuple = ()

class Court:
    def __init__(self, credit):
        self.credit = credit
        self.events = []
        self.claims = {}
        self.status = {}

    def _event(self, kind, claim_id, detail=''):
        previous = self.events[-1]['hash'] if self.events else ''
        body = {'kind': kind, 'claim_id': claim_id, 'detail': detail, 'previous': previous}
        body['hash'] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        self.events.append(body)

    def propose(self, claim):
        if claim.stake < 0 or claim.stake > self.credit or not claim.bond or not claim.burden:
            raise ValueError('invalid stake or missing bond/burden')
        if any(d not in self.claims for d in claim.dependencies):
            raise ValueError('unknown dependency')
        cid = hashlib.sha256(json.dumps(asdict(claim), sort_keys=True).encode()).hexdigest()
        if cid in self.claims:
            raise ValueError('duplicate claim')
        self.credit -= claim.stake
        self.claims[cid], self.status[cid] = claim, 'pending'
        self._event('propose', cid, asdict(claim))
        return cid

    def accept(self, cid, now, scope):
        c = self.claims[cid]
        if self.status[cid] != 'pending' or now > c.valid_until or scope != c.scope or any(self.status[d] != 'live' for d in c.dependencies):
            raise ValueError('claim is not eligible')
        self.status[cid] = 'live'
        self.credit += c.stake
        self._event('accept', cid)

    def revoke(self, cid, reason):
        if self.status[cid] not in ('pending', 'live'):
            return
        self.status[cid] = 'revoked'
        self._event('revoke', cid, reason)
        # A returned live stake is burned when subsequent evidence revokes it.
        if self.claims[cid].stake and any(e['kind'] == 'accept' and e['claim_id'] == cid for e in self.events):
            self.credit -= self.claims[cid].stake
        for child, c in list(self.claims.items()):
            if cid in c.dependencies:
                self.revoke(child, 'dependency:' + cid)

    def render(self, now, scope):
        return [(cid, c.content, c.bond) for cid, c in self.claims.items()
                if self.status[cid] == 'live' and c.valid_until >= now and c.scope == scope
                and all(self.status[d] == 'live' and self.claims[d].valid_until >= now and self.claims[d].scope == scope for d in c.dependencies)]

def run(job, output, deadline):
    return {'status':'partial', 'hypothesis':'fiador21', 'questions_total':0,
            'evaluation_complete':False, 'probes_complete':False, 'trace_complete':False,
            'missing':['typed graph decoder, adversary and defender', 'signed observation adapters and self-play',
                       'durable resumable training and evaluation']}
