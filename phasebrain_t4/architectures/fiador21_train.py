"""FIADOR pilot: staked typed claims challenged and defended before rendering.

A single vector approximates a graph node; scope, stake, adversary and defence are
learned. Durable graph events, dependency cascades and signed adapters remain in
the deterministic reference, not this differentiable pilot.
"""
import torch
from torch import nn

class Model(nn.Module):
    def __init__(self, vocab_size=260, width=96, depth=4, max_seq=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.propose = nn.Linear(width * 2, width)
        self.bond = nn.Linear(width, 4)
        self.stake = nn.Linear(width, 1)
        self.challenge = nn.Sequential(nn.Linear(width * 3, width), nn.Tanh(), nn.Linear(width, 1))
        self.defend = nn.GRUCell(width * 2, width)
        self.decision_head = nn.Linear(width * 2 + 2, 3)
        self.language = nn.Linear(width, vocab_size)
        self.rounds = max(1, min(depth, 4))

    def encode(self, tokens):
        h, _ = self.encoder(self.embedding(tokens))
        mask = tokens.ne(0).unsqueeze(-1)
        return h, (h * mask).sum(1) / mask.sum(1).clamp_min(1)

    def forward(self, tokens, claim, evidence, *, ablate=False):
        _, q = self.encode(tokens)
        ch, c = self.encode(claim)
        _, e = self.encode(evidence)
        proposal = torch.tanh(self.propose(torch.cat((q, c), -1)))
        bond = self.bond(proposal)
        stake = self.stake(proposal).sigmoid()
        risk = self.challenge(torch.cat((proposal, e, q), -1)).sigmoid()
        if ablate:
            risk = torch.zeros_like(risk)
        defended = proposal
        for _ in range(self.rounds):
            updated = self.defend(torch.cat((e, q), -1), defended)
            defended = risk * updated + (1 - risk) * defended
        decision = self.decision_head(torch.cat((defended, e, risk, stake), -1))
        gate = (decision.argmax(-1, keepdim=True) == 0) & (risk < 0.5)
        return {'logits': self.language(ch + defended.unsqueeze(1)), 'decision': decision,
                'trace': {'bond_type': bond, 'stake': stake, 'challenge_risk': risk,
                          'assertion_gate': gate},
                'aux': 0.01 * (stake * risk).mean()}

def run(job, output, deadline):
    from phasebrain_t4.campaign_train import train
    return train(Model, job, output, deadline)
