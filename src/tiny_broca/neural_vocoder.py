"""Neural iSTFT vocoder used by experimental tiny-broca-neural checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import length_mask


class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim, inner_dim):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, inner_dim)
        self.pw2 = nn.Linear(inner_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-6))

    def forward(self, x):
        y = self.norm(self.dw(x).transpose(1, 2))
        return x + (self.gamma * self.pw2(F.gelu(self.pw1(y)))).transpose(1, 2)


class Generator(nn.Module):
    def __init__(self, n_mels=80, dim=192, layers=4, mult=3, n_fft=1024, hop=256):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.embed = nn.Conv1d(n_mels, dim, 7, padding=3)
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList(ConvNeXtBlock1D(dim, dim * mult) for _ in range(layers))
        self.final = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_fft + 2)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, mel):
        x = self.norm(self.embed(mel.transpose(1, 2)).transpose(1, 2)).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        magnitude, phase = self.head(self.final(x.transpose(1, 2))).float().chunk(2, -1)
        spectrum = torch.polar(torch.exp(magnitude).clamp(max=1e2), phase).transpose(1, 2)
        return torch.istft(
            spectrum,
            self.n_fft,
            self.hop,
            self.n_fft,
            self.window,
            center=True,
            length=mel.shape[1] * self.hop,
        )


class NeuralVocoder(nn.Module):
    """Map Tiny-Broca acoustic hidden states through a mel head and neural generator."""

    is_neural_vocoder = True

    def __init__(self, config, generator_config):
        super().__init__()
        self.mel_head = nn.Linear(config.channels, config.n_mels)
        self.generator = Generator(**generator_config)
        self.mel_mean = float(config.mel_mean)
        self.mel_scale = float(config.mel_scale)

    def forward(self, acoustic, frequency=None, lengths=None, noise=None, phase=None, **_):
        mel = self.mel_head(acoustic).float() * self.mel_scale + self.mel_mean
        wave = self.generator(mel)
        if lengths is not None:
            wave = wave * length_mask(lengths * self.generator.hop, wave.shape[1])
        return wave
