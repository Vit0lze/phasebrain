"""Compact causal token models for comparing PhaseBrain sequence mixers.

Every variant shares the token and position embeddings, tied output weights,
pre-normalization, residual connections, and 2x feed-forward blocks. Recipes
can alternate mixers across layers, for example "ssm+attention". Equal width
and depth do not imply equal parameter counts or compute.

The diagonal SSM and damped oscillator are time-invariant causal convolutions
computed by FFT. They have learned decay, but no input-dependent state
transition. The gated linear recurrence has input-dependent decay and uses a
parallel inclusive scan. None of these is a reproduction of Mamba, Gated
DeltaNet or a fused custom kernel. This backend only implements full-sequence
forward passes and does not persist streaming state between calls. Optional
ternary fake quantization affects explicit linear weights and keeps floating
point optimization and inference. Native recurrent cells and embeddings
remain floating point. Optional latent refinement repeats a single shared,
position-wise residual block.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F


class RecurrentMixer(nn.Module):
    def __init__(self, width, cell):
        super().__init__()
        self.recurrent = cell(width, width, batch_first=True)

    def forward(self, x):
        return self.recurrent(x)[0]


class TemporalConvMixer(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        kernel_size = 5
        self.left_padding = dilation * (kernel_size - 1)
        self.in_projection = nn.Linear(width, width)
        self.convolution = nn.Conv1d(width, width, kernel_size, dilation=dilation, groups=width)
        self.out_projection = nn.Linear(width, width)

    def forward(self, x):
        x = self.in_projection(x).transpose(1, 2)
        x = self.convolution(F.pad(x, (self.left_padding, 0)))
        return self.out_projection(F.silu(x.transpose(1, 2)))


class AttentionMixer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = next(
            heads for heads in (8, 4, 2, 1)
            if width % heads == 0 and (width // heads >= 16 or heads == 1)
        )
        self.head_dim = width // self.heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out_projection = nn.Linear(width, width)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, self.heads, self.head_dim).unbind(2)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True,
        )
        return self.out_projection(y.transpose(1, 2).reshape(batch, length, width))


def causal_fft(x, kernel):
    """Convolve [B,T,W] with [T,W], retaining only causal output indices."""
    length = x.size(1)
    fft_length = 1 << (2 * length - 2).bit_length()
    signal = torch.fft.rfft(x.float(), n=fft_length, dim=1)
    response = torch.fft.rfft(kernel.float(), n=fft_length, dim=0)
    return torch.fft.irfft(signal * response, n=fft_length, dim=1)[:, :length].to(x.dtype)


class DiagonalSSMMixer(nn.Module):
    def __init__(self, width, max_seq):
        super().__init__()
        timescale = torch.logspace(math.log10(2), math.log10(max(2, max_seq)), width)
        decay = torch.exp(-timescale.reciprocal()).clamp(max=0.9999)
        self.decay_logit = nn.Parameter(torch.logit(decay))
        self.in_projection = nn.Linear(width, width)
        self.out_projection = nn.Linear(width, width)

    def forward(self, x):
        signal = self.in_projection(x)
        time = torch.arange(x.size(1), device=x.device, dtype=torch.float32)[:, None]
        log_decay = F.logsigmoid(self.decay_logit.float())
        decay = log_decay.exp()
        kernel = (1 - decay) * (time * log_decay).exp()
        return self.out_projection(causal_fft(signal, kernel))


class OscillatorMixer(nn.Module):
    def __init__(self, width, max_seq):
        super().__init__()
        timescale = torch.logspace(math.log10(2), math.log10(max(2, max_seq)), width)
        damping = torch.exp(-timescale.reciprocal()).clamp(max=0.9999)
        self.damping_logit = nn.Parameter(torch.logit(damping))
        self.frequency_logit = nn.Parameter(torch.logit(torch.linspace(0.05, 0.80, width)))
        self.sine_readout = nn.Parameter(torch.zeros(width))
        self.in_projection = nn.Linear(width, width)
        self.out_projection = nn.Linear(width, width)

    def forward(self, x):
        signal = self.in_projection(x)
        time = torch.arange(x.size(1), device=x.device, dtype=torch.float32)[:, None]
        log_damping = F.logsigmoid(self.damping_logit.float())
        phase = time * (math.pi * self.frequency_logit.float().sigmoid())
        oscillation = phase.cos() + self.sine_readout.float() * phase.sin()
        kernel = (1 - log_damping.exp()) * (time * log_damping).exp() * oscillation
        return self.out_projection(causal_fft(signal, kernel))


class GatedLinearMixer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.in_projection = nn.Linear(width, 2 * width)
        self.out_projection = nn.Linear(width, width)

    def forward(self, x):
        decay, value = self.in_projection(x).chunk(2, dim=-1)
        decay = (decay.float() + 2).sigmoid()
        state = (1 - decay) * value.float()
        # Associative composition of affine state updates, s -> decay*s + state.
        # Independent factor products use old prefixes at each scan distance.
        distance = 1
        while distance < x.size(1):
            past_decay = decay[:, distance:]
            state = torch.cat((state[:, :distance], state[:, distance:] + past_decay * state[:, :-distance]), dim=1)
            decay = torch.cat((decay[:, :distance], past_decay * decay[:, :-distance]), dim=1)
            distance *= 2
        return self.out_projection(state.to(x.dtype))


MIXERS = {
    "gru": lambda width, layer, max_seq: RecurrentMixer(width, nn.GRU),
    "lstm": lambda width, layer, max_seq: RecurrentMixer(width, nn.LSTM),
    "tcn": lambda width, layer, max_seq: TemporalConvMixer(width, 2 ** (layer % 3)),
    "attention": lambda width, layer, max_seq: AttentionMixer(width),
    "ssm": lambda width, layer, max_seq: DiagonalSSMMixer(width, max_seq),
    "oscillator": lambda width, layer, max_seq: OscillatorMixer(width, max_seq),
    "gated": lambda width, layer, max_seq: GatedLinearMixer(width),
}
ALIASES = {"attn": "attention", "diag_ssm": "ssm", "osc": "oscillator", "gated_linear": "gated"}


class Block(nn.Module):
    def __init__(self, width, mixer):
        super().__init__()
        self.mixer_norm = nn.LayerNorm(width)
        self.mixer = mixer
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width),
        )

    def forward(self, x):
        x = x + self.mixer(self.mixer_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class TernaryWeight(nn.Module):
    def forward(self, weight):
        detached = weight.detach().float()
        scale = detached.abs().mean().clamp_min(1e-6)
        quantized = (detached / scale).round().clamp(-1, 1) * scale
        return quantized.to(weight.dtype) + (weight - weight.detach())


class Model(nn.Module):
    def __init__(self, vocab_size, width, depth, recipe, max_seq, *, ternary=False, refinement_steps=0):
        super().__init__()
        if min(vocab_size, width, depth, max_seq) < 1:
            raise ValueError("vocab_size, width, depth and max_seq must be positive")
        if not isinstance(recipe, str):
            raise TypeError("recipe must be a '+'-separated mixer name string")
        names = [name.strip().lower() for name in recipe.split("+")]
        names = [ALIASES.get(name, name) for name in names]
        invalid = set(names).difference(MIXERS)
        if invalid:
            raise ValueError(f"unknown sequence mixers: {sorted(invalid)}")
        if len(names) > depth:
            raise ValueError("depth must be at least the number of mixers in the recipe")
        if type(refinement_steps) is not int or refinement_steps < 0:
            raise ValueError("refinement_steps must be a non-negative integer")

        self.max_seq = max_seq
        self.refinement_steps = refinement_steps
        self.logit_scale = width ** -0.5
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(max_seq, width)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        self.blocks = nn.Sequential(*(
            Block(width, MIXERS[names[layer % len(names)]](width, layer, max_seq))
            for layer in range(depth)
        ))
        if refinement_steps:
            self.refinement = nn.Sequential(
                nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width),
            )
        self.final_norm = nn.LayerNorm(width)
        if ternary:
            for module in tuple(self.modules()):
                if isinstance(module, nn.Linear):
                    nn.utils.parametrize.register_parametrization(module, "weight", TernaryWeight())

    def forward(self, ids):
        if ids.ndim != 2 or not 1 <= ids.size(1) <= self.max_seq:
            raise ValueError(f"expected token IDs of shape [batch, length] with length in [1, {self.max_seq}]")
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.blocks(self.token_embedding(ids) + self.position_embedding(positions))
        for _ in range(self.refinement_steps):
            x = x + 0.25 * self.refinement(x)
        return F.linear(self.final_norm(x), self.token_embedding.weight) * self.logit_scale
