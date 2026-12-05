"""LASTRO pilot: a differentiable vector reserve and solvency gate.

Reserve components are learned proxies (context, consistency, permission,
computation), not verified NLI, policy, or executable calculations. A latent
single-clause slot replaces the proposed multi-turn ledger; no expiry,
retraction, real permissions, or external verifiers are claimed.
"""
import torch
from torch import nn


def pool(x, ids):
    mask = ids.ne(0).unsqueeze(-1)
    return (x * mask).sum(1) / mask.sum(1).clamp_min(1)


class Model(nn.Module):
    def __init__(self, vocab_size=260, width=96, depth=4, max_seq=128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, width, padding_idx=0)
        self.slot = nn.Sequential(nn.Linear(width * 3, width), nn.Tanh())
        self.reserve_heads = nn.ModuleList(nn.Linear(width * 3, 1) for _ in range(4))
        self.strength_head = nn.Linear(width, 1)
        self.decision_head = nn.Linear(width + 5, 3)
        self.decoder = nn.Linear(width, vocab_size)

    def forward(self, tokens, claim, evidence, *, ablate=False):
        q = pool(self.embed(tokens), tokens)
        c_emb = self.embed(claim)
        c = pool(c_emb, claim)
        e = pool(self.embed(evidence), evidence)
        features = torch.cat((q, c, e), -1)
        slot = self.slot(features)
        reserves = torch.cat([head(features).sigmoid() for head in self.reserve_heads], -1)
        if ablate:
            # Remove the evidence reserve, not merely its trace.
            reserves = torch.cat((torch.zeros_like(reserves[:, :1]), reserves[:, 1:]), -1)
        strength = self.strength_head(slot).sigmoid()
        solvency = reserves.min(-1, keepdim=True).values - strength
        decision = self.decision_head(torch.cat((slot, reserves, solvency), -1))
        logits = self.decoder(c_emb + (slot * reserves.min(-1, keepdim=True).values)[:, None, :])
        return {'logits': logits, 'decision': decision, 'trace': {'reserves': reserves,
                'strength': strength[:, 0], 'solvency': solvency[:, 0],
                'can_assert': solvency[:, 0] >= 0, 'ledger_slot': slot}}


def run(job, output, deadline):
    from phasebrain_t4.campaign_train import train
    return train(Model, job, output, deadline)
