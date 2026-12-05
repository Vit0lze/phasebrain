"""Contraponto prototype: coupled local/global voices with metabolic cadence.

Context vectors stand in for compressed long-range memory; cadence is an
approximation and the shallow readout is not a verified claim-preserving decoder.
"""
import torch
from torch import nn
from .trainable_16_19 import Backbone


class Model(nn.Module):
    def __init__(self, vocab_size=260, width=96, depth=4, max_seq=128):
        super().__init__()
        self.base = Backbone(vocab_size, width, max_seq)
        self.local = nn.GRUCell(width, width)
        self.global_voice = nn.GRUCell(width, width)
        self.detector = nn.Linear(width * 2, 1)
        self.steps = max(3, min(depth, 5))

    def forward(self, tokens, claim, evidence, *, ablate=False):
        h, c, e = self.base.inputs(tokens, claim, evidence)
        w = self.base.pool(h, tokens)
        local_input = w
        global_input = c + e
        energy = w.new_ones(w.size(0))
        history = []
        for _ in range(self.steps):
            dl = self.local(local_input, w) - w
            dg = self.global_voice(global_input, w) - w
            d = self.detector(torch.cat([dl, dg], -1)).sigmoid().squeeze(-1)
            history.append(d)
            energy = (energy - .1 - .1 * d).clamp_min(0)
            if ablate:
                w = w + .25 * dl
            else:
                w = w + .25 * ((1 - d).unsqueeze(-1) * dl + d.unsqueeze(-1) * dg)
        dissonance = torch.stack(history, -1)
        stable = (dissonance[:, -1] - dissonance[:, -2]).abs() < .05
        allowed = stable & (dissonance[:, -1] < .5) & (energy > 0)
        return {'logits': self.base.readout(h + w.unsqueeze(1)),
                'decision': self.base.decision(w + c + e),
                'trace': {'dissonance': dissonance, 'energy': energy, 'cadence': stable,
                          'allowed': allowed, 'decision_allowed': allowed}}


def run(job, output, deadline):
    from phasebrain_t4.campaign_train import train
    return train(Model, job, output, deadline)
