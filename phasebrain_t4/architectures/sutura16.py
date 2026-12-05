"""SUTURA prototype: learned tension and local dependent revision.

Each question token is a provisional seam. A forward dependency chain supplies
closure; it approximates span extraction and compressed KV, not actual KV repair.
"""
import torch
from torch import nn
from .trainable_16_19 import Backbone


class Model(nn.Module):
    def __init__(self, vocab_size=260, width=96, depth=4, max_seq=128):
        super().__init__()
        self.base = Backbone(vocab_size, width, max_seq)
        self.tension = nn.Linear(width * 3, 1)
        self.repair = nn.Sequential(nn.Linear(width * 3, width), nn.Tanh())
        self.steps = max(2, min(depth, 4))

    def forward(self, tokens, claim, evidence, *, ablate=False):
        h, c, e = self.base.inputs(tokens, claim, evidence)
        ctx = torch.cat([c, e], -1).unsqueeze(1).expand(-1, h.size(1), -1)
        tensions = []
        for _ in range(self.steps):
            x = torch.cat([h, ctx], -1)
            t = self.tension(x).sigmoid() * tokens.ne(0).unsqueeze(-1)
            # Prefix maximum propagates reopening to later dependent seams only.
            closure = torch.cummax(t, dim=1).values
            if not ablate:
                h = h + 0.25 * closure * self.repair(x)
            tensions.append(t)
        last = tensions[-1].squeeze(-1)
        valid = tokens.ne(0)
        total = valid.sum(1).clamp_min(1)
        avg = (last * valid).sum(1) / total
        stable = torch.stack([x.squeeze(-1) for x in tensions[-2:]]).amax(0).le(.5)
        allowed = (stable | ~valid).all(1)
        state = self.base.pool(h, tokens) + c + e
        decision = self.base.decision(state)
        return {'logits': self.base.readout(h), 'decision': decision,
                'trace': {'tension': last, 'reopened': (torch.cummax(last, 1).values > .5) & valid,
                          'allowed': allowed, 'decision_allowed': allowed, 'mean_tension': avg}}


def run(job, output, deadline):
    from phasebrain_t4.campaign_train import train
    return train(Model, job, output, deadline)
