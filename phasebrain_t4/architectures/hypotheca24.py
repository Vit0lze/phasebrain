"""Hypotheca pilot with a pre-realization structured latent pledge and auditor.

Slots approximate subject, relation, object, polarity and evidence type; they
are learned latent categories, not extracted entities. The auditor is learned,
not an NLI oracle. No append-only ledger, hashes, retrieval, or sentence-level
natural-language entailment guarantee is implemented.
"""
import torch
from torch import nn
import torch.nn.functional as F


def pool(x, ids):
    mask = ids.ne(0).unsqueeze(-1)
    return (x * mask).sum(1) / mask.sum(1).clamp_min(1)


class Model(nn.Module):
    def __init__(self, vocab_size=260, width=96, depth=4, max_seq=128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, width, padding_idx=0)
        self.context = nn.Sequential(nn.Linear(width * 2, width), nn.Tanh())
        self.pledge_heads = nn.ModuleList(nn.Linear(width, n) for n in (16, 8, 16, 2, 4))
        self.pledge_embeddings = nn.ModuleList(nn.Linear(n, width, bias=False) for n in (16, 8, 16, 2, 4))
        self.confidence = nn.Linear(width, 1)
        self.auditor = nn.Sequential(nn.Linear(width * 3, width), nn.Tanh(), nn.Linear(width, 1))
        self.decision_head = nn.Linear(width * 3 + 2, 3)
        self.decoder = nn.Linear(width, vocab_size)

    def forward(self, tokens, claim, evidence, *, ablate=False):
        q = pool(self.embed(tokens), tokens)
        e = pool(self.embed(evidence), evidence)
        context = self.context(torch.cat((q, e), -1))
        # Pledge and confidence depend only on context and evidence, before the claim.
        pledge_logits = [head(context) for head in self.pledge_heads]
        pledge = sum(layer(F.softmax(logits, -1)) for layer, logits in zip(self.pledge_embeddings, pledge_logits)) / 5
        confidence = self.confidence(context).sigmoid()
        if ablate:
            pledge = torch.zeros_like(pledge)
        c_emb = self.embed(claim)
        c = pool(c_emb, claim)
        breach = self.auditor(torch.cat((pledge, c, e), -1)).sigmoid()
        decision = self.decision_head(torch.cat((pledge, c, e, confidence, breach), -1))
        logits = self.decoder(c_emb + pledge[:, None, :])
        # The hard gate is an observable policy; learned decisions are still logits.
        evidence_present = evidence.ne(0).any(-1)
        can_assert = (confidence[:, 0] >= 0.5) & evidence_present & (breach[:, 0] < 0.5)
        return {'logits': logits, 'decision': decision, 'trace': {'pledge': pledge,
                'pledge_slots': torch.cat(pledge_logits, -1), 'pre_confidence': confidence[:, 0],
                'breach': breach[:, 0], 'can_assert': can_assert}}


def run(job, output, deadline):
    from phasebrain_t4.campaign_train import train
    return train(Model, job, output, deadline)
