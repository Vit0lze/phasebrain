"""CANTUS pilot: three latent voices, tension and bounded recurrent exchange.

This is a compact clause-level experiment, not a shared-KV language model. The
literal, inferential and pragmatic views use pooled evidence, context and claim;
its learned tension and decision heads require calibration. No multi-turn ledger
or human-rated cadence is implemented.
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
        self.views = nn.ModuleList(nn.Sequential(nn.Linear(width * 2, width), nn.Tanh()) for _ in range(3))
        self.voice_heads = nn.ModuleList(nn.Linear(width, 3) for _ in range(3))
        self.workspace = nn.Linear(width, width // 2)
        self.recur = nn.GRUCell(width // 2, width)
        self.tension_type = nn.Linear(width // 2 + 1, 2)
        self.decision_head = nn.Linear(width + 3 + 1, 3)
        self.decoder = nn.Linear(width, vocab_size)
        self.max_loops = max(1, min(depth, 4))

    def forward(self, tokens, claim, evidence, *, ablate=False):
        q = pool(self.embed(tokens), tokens)
        c_emb = self.embed(claim)
        c = pool(c_emb, claim)
        e = pool(self.embed(evidence), evidence)
        voices = torch.stack([self.views[0](torch.cat((e, c), -1)),
                              self.views[1](torch.cat((q, e), -1)),
                              self.views[2](torch.cat((q, c), -1))], 1)
        if ablate:
            # Collapse the distinct views while retaining the same heads and compute.
            voices = voices.mean(1, keepdim=True).expand_as(voices)
        initial = voices
        # Bounded cadenza; soft tension-dependent updates remain differentiable.
        for _ in range(self.max_loops):
            scores = torch.stack([head(voices[:, i]) for i, head in enumerate(self.voice_heads)], 1)
            p = scores.softmax(-1).clamp_min(1e-8)
            js = (p * (p.log() - p.mean(1, keepdim=True).log())).sum(-1).mean(1)
            workspace = torch.tanh(self.workspace(voices.mean(1)))
            proposal = self.recur(workspace[:, None, :].expand(-1, 3, -1).reshape(-1, workspace.shape[-1]),
                                  voices.reshape(-1, voices.shape[-1])).reshape_as(voices)
            gate = (js / 0.1).clamp(0, 1).view(-1, 1, 1)
            voices = voices + gate * (proposal - voices)
        scores = torch.stack([head(voices[:, i]) for i, head in enumerate(self.voice_heads)], 1)
        p = scores.softmax(-1).clamp_min(1e-8)
        js = (p * (p.log() - p.mean(1, keepdim=True).log())).sum(-1).mean(1)
        workspace = torch.tanh(self.workspace(voices.mean(1)))
        kind = self.tension_type(torch.cat((workspace, js[:, None]), -1))
        decision = self.decision_head(torch.cat((voices[:, 0], scores[:, 0], js[:, None]), -1))
        logits = self.decoder(c_emb + voices[:, 0, None, :])
        return {'logits': logits, 'decision': decision, 'trace': {'tension': js, 'tension_type': kind,
                'voices': scores, 'workspace': workspace, 'voice_states_initial': initial,
                'cadence': decision.argmax(-1), 'cadenza_budget': torch.full_like(js, self.max_loops)}}


def run(job, output, deadline):
    from phasebrain_t4.campaign_train import train
    return train(Model, job, output, deadline)
