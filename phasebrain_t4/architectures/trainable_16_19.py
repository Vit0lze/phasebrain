"""Shared small causal backbone for the experimental 16–19 models.

These are approximate learned mechanisms, not full implementations of the
source proposals; in particular, they do not implement span KV editing or
semantic proof verification. Padding ID is zero.
"""
import torch
from torch import nn


class Backbone(nn.Module):
    def __init__(self, vocab_size, width, max_seq):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, width, padding_idx=0)
        self.position = nn.Embedding(max_seq, width)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, vocab_size)
        self.decision = nn.Linear(width, 3)
        self.max_seq = max_seq

    def encode(self, x):
        if x.ndim != 2 or x.shape[1] > self.max_seq:
            raise ValueError('tokens must be [batch, sequence] within max_seq')
        pos = torch.arange(x.size(1), device=x.device)
        h, _ = self.encoder(self.embed(x) + self.position(pos))
        return self.norm(h)

    @staticmethod
    def pool(h, ids):
        mask = ids.ne(0).unsqueeze(-1)
        return (h * mask).sum(1) / mask.sum(1).clamp_min(1)

    def inputs(self, tokens, claim, evidence):
        h = self.encode(tokens)
        c = self.pool(self.encode(claim), claim)
        e = self.pool(self.encode(evidence), evidence)
        return h, c, e
