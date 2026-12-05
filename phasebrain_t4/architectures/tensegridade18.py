"""Tensegridade prototype: recurrent field and weighted witness tension.

Field persists only when explicitly passed between turns (not yet exposed by
this training interface); witnesses are learned and are not certified checks.
"""
import torch
from torch import nn
from .trainable_16_19 import Backbone


class Model(nn.Module):
    def __init__(self, vocab_size=260, width=96, depth=4, max_seq=128):
        super().__init__()
        self.base = Backbone(vocab_size, width, max_seq)
        self.field = nn.Linear(width * 2, width)
        self.loop = nn.GRUCell(width, width)
        self.witness = nn.Linear(width * 2, 4)
        self.weights = nn.Parameter(torch.tensor([1., 1.5, 1., .5]))
        self.steps = max(2, min(depth, 4))

    def forward(self, tokens, claim, evidence, *, ablate=False):
        h, c, e = self.base.inputs(tokens, claim, evidence)
        f = torch.tanh(self.field(torch.cat([c, e], -1)))
        state = self.base.pool(h, tokens)
        for _ in range(self.steps):
            state = self.loop(f, state)
            v = self.witness(torch.cat([state, f], -1)).sigmoid()
            tension = (v * self.weights.abs()).sum(-1) / self.weights.abs().sum().clamp_min(1e-6)
            if not ablate:
                f = .8 * f + .2 * state * tension.unsqueeze(-1)
        if not ablate:
            h = h + f.unsqueeze(1)
        decision = self.base.decision(state + f + c + e)
        return {'logits': self.base.readout(h), 'decision': decision,
                'trace': {'field': f, 'witness': v, 'tension': tension, 'allowed': tension < .5,
                          'decision_allowed': tension < .5}}


def run(job, output, deadline):
    from phasebrain_t4.campaign_train import train
    return train(Model, job, output, deadline)
