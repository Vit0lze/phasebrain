"""RATIO pilot: vector commitment minting, falsifier probes and settlement.

One learned window approximates the structured commitment. Retirement, durable
multi-session state, text probes and RL are not implemented in this pilot.
"""
import torch
from torch import nn

class Model(nn.Module):
    def __init__(self, vocab_size=260, width=96, depth=4, max_seq=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.mint = nn.Linear(width * 2, width * 3 + 3)
        self.probe = nn.GRUCell(width * 2, width)
        self.probe_result = nn.Linear(width * 2, 1)
        self.policy = nn.Linear(width * 2 + 3, 3)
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
        minted = self.mint(torch.cat((q, c), -1))
        width = c.shape[-1]
        content, scope, seed = minted[:, :width], minted[:, width:2*width], minted[:, 2*width:3*width]
        low = minted[:, -3:-2].sigmoid()
        high = low + (1 - low) * minted[:, -2:-1].sigmoid()
        validity = minted[:, -1:].sigmoid()
        probe = seed
        for _ in range(self.rounds):
            probe = self.probe(torch.cat((content, e), -1), probe)
        conflict = self.probe_result(torch.cat((probe, e), -1)).sigmoid()
        if ablate:
            conflict = torch.zeros_like(conflict)
            probe = torch.zeros_like(probe)
        decision = self.policy(torch.cat((content + scope, probe, low, high, conflict), -1))
        gate = (decision.argmax(-1, keepdim=True) == 0) & (conflict < 0.5) & (validity >= 0.5)
        return {'logits': self.language(ch + content.unsqueeze(1)), 'decision': decision,
                'trace': {'scope': scope, 'confidence_low': low, 'confidence_high': high,
                          'validity': validity, 'probe_conflict': conflict, 'assertion_gate': gate},
                'aux': 0.001 * (high - low).mean()}

def run(job, output, deadline):
    from phasebrain_t4.campaign_train import train
    return train(Model, job, output, deadline)
