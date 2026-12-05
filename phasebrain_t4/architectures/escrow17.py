"""Escrow prototype with learned funding, tripwire and auditor quorum.

One slot stands for the supplied claim; differentiable gates approximate token
funding while hard trace decisions expose the ledger. Not a semantic verifier.
"""
import torch
from torch import nn
from .trainable_16_19 import Backbone


class Model(nn.Module):
    def __init__(self, vocab_size=260, width=96, depth=4, max_seq=128):
        super().__init__()
        self.base = Backbone(vocab_size, width, max_seq)
        self.assayer = nn.Linear(width * 2, 2)
        self.auditors = nn.ModuleList([nn.Linear(width * 3, 1) for _ in range(3)])
        self.fund = nn.Linear(width, width)

    def forward(self, tokens, claim, evidence, *, ablate=False):
        h, c, e = self.base.inputs(tokens, claim, evidence)
        signals = self.assayer(torch.cat([c, e], -1)).sigmoid()
        present = evidence.ne(0).any(1).to(h.dtype)
        budget = signals[:, 0] * present
        forbidden = signals[:, 1]
        ce = torch.cat([c, e], -1).unsqueeze(1).expand(-1, h.size(1), -1)
        votes = torch.cat([a(torch.cat([h, ce], -1)).sigmoid() for a in self.auditors], -1)
        quorum = (votes > .5).sum(-1) >= 2
        # Budget is consumed in sequence; no funded evidence means no token is released.
        positions = torch.arange(h.size(1), device=h.device, dtype=h.dtype).unsqueeze(0)
        remaining = (budget.unsqueeze(1) - positions / max(h.size(1), 1)).clamp_min(0)
        soft = remaining * (1 - forbidden.unsqueeze(1)) * votes.mean(-1)
        allowed = (remaining > 0) & (forbidden.unsqueeze(1) < .5) & quorum & tokens.ne(0)
        updated = h if ablate else h + soft.unsqueeze(-1) * self.fund(c).unsqueeze(1)
        state = self.base.pool(updated, tokens) + c + e
        return {'logits': self.base.readout(updated), 'decision': self.base.decision(state),
                'trace': {'budget': remaining, 'prohibition': forbidden, 'audit_votes': votes,
                          'allowed': allowed, 'decision_allowed': allowed.any(1), 'attribution': torch.zeros_like(tokens)}}


def run(job, output, deadline):
    from phasebrain_t4.campaign_train import train
    return train(Model, job, output, deadline)
