"""MCL pilot: differentiable double-entry ledger and bounded revision.

This approximates one commitment window per candidate. Maturity and guarantee are
learned latent predictions, not independent verification or persisted knowledge.
"""
import torch
from torch import nn

class Model(nn.Module):
    def __init__(self, vocab_size=260, width=96, depth=4, max_seq=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.claim_channel = nn.Linear(width * 2, width)
        self.guarantee = nn.Sequential(nn.Linear(width * 3, width), nn.Tanh())
        self.debit = nn.Linear(width, 1)
        self.credit = nn.Linear(width, 1)
        self.maturity = nn.Linear(width, 3)
        self.revise = nn.GRUCell(width * 2, width)
        self.settlement = nn.Linear(width * 2, 1)
        self.decision_head = nn.Linear(width * 2 + 2, 3)
        self.language = nn.Linear(width, vocab_size)
        self.max_revisions = max(1, min(depth, 4))

    def encode(self, tokens):
        h, _ = self.encoder(self.embedding(tokens))
        mask = tokens.ne(0).unsqueeze(-1)
        return h, (h * mask).sum(1) / mask.sum(1).clamp_min(1)

    def forward(self, tokens, claim, evidence, *, ablate=False):
        _, q = self.encode(tokens)
        ch, c = self.encode(claim)
        _, e = self.encode(evidence)
        proposal = torch.tanh(self.claim_channel(torch.cat((q, c), -1)))
        guarantee = self.guarantee(torch.cat((q, c, e), -1))
        if ablate:
            guarantee = torch.zeros_like(guarantee)
        debit = torch.sigmoid(self.debit(proposal))
        credit = torch.sigmoid(self.credit(guarantee)) if not ablate else torch.zeros_like(debit)
        balance = credit - debit
        state = proposal
        for _ in range(self.max_revisions):
            candidate = self.revise(torch.cat((guarantee, balance.expand_as(state)), -1), state)
            # The deficit controls revision smoothly during training.
            need = torch.sigmoid(-5 * balance)
            state = need * candidate + (1 - need) * state
        score = self.settlement(torch.cat((state, guarantee), -1))
        decision = self.decision_head(torch.cat((state, guarantee, balance, score), -1))
        maturity = self.maturity(guarantee)
        gate = (score > 0) & (balance >= 0) & (maturity.argmax(-1, keepdim=True) == 0)
        return {'logits': self.language(ch + state.unsqueeze(1)), 'decision': decision,
                'trace': {'balance': balance, 'settlement': score.sigmoid(),
                          'maturity': maturity, 'assertion_gate': gate},
                'aux': 0.01 * balance.square().mean()}

def run(job, output, deadline):
    from phasebrain_t4.campaign_train import train
    return train(Model, job, output, deadline)
