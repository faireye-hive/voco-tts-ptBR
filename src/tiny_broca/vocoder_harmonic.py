"""Pitch-guided phase refinement for the existing Mel/iSTFT vocoder.

The reference transports neighbouring predicted phases using the expected
phase advance of each harmonic. It needs neither an absolute starting phase
nor an external recording. A zero-initialized, frequency-dependent gate
makes the initial waveform identical to the ordinary MelVocoder.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import length_mask
from .modular import MelVocoder

HARMONIC_FORMAT = "voco-modular-mel100-harmonic-v1"
HARMONIC_BANDS = 12


def harmonic_phase_delta(phase, pitch, config, lengths=None):
    """Local circular phase correction around stable, voiced harmonic ridges.

    phase: [batch, frames, FFT bins], pitch: normalized log F0 and voicing.
    The two neighbours on either side are transported with integrated F0.
    Only pairs belonging to the same harmonic throughout their interval
    contribute, and bins far from that harmonic receive zero weight.
    """
    hz = torch.arange(phase.shape[-1], device=phase.device, dtype=torch.float32)
    hz = hz * (config.sample_rate / config.n_fft)
    log_f0 = pitch[..., 0].float().clamp(
        math.log(config.f0_min / config.pitch_reference_hz),
        math.log(config.f0_max / config.pitch_reference_hz),
    )
    f0 = config.pitch_reference_hz * log_f0.exp()
    voiced = pitch[..., 1] > .5
    if lengths is not None:
        voiced = voiced & length_mask(lengths, phase.shape[1])

    harmonic = (hz / f0[..., None]).round()
    distance = (hz - harmonic * f0[..., None]).abs()
    width = torch.minimum(.35 * f0, torch.full_like(f0, 2 * config.sample_rate / config.n_fft))
    proximity = (1 - distance / width[..., None]).clamp(0, 1)
    reliability = proximity * voiced[..., None] * (harmonic >= 1)
    # DC and Nyquist coefficients are real for a real-valued waveform.
    reliability = reliability * ((hz > 0) & (hz < config.sample_rate / 2))

    # Trapezoidal integration of F0 between frame centres. Use only local
    # differences (one or two steps), so crop boundaries/absolute phase do
    # not impose an arbitrary initial glottal phase.
    advance = (math.pi * config.hop / config.sample_rate) * (f0[:, 1:] + f0[:, :-1])
    sine = torch.zeros_like(phase)
    cosine = torch.ones_like(phase)  # keep the current phase in the circular mean

    for offset in (1, 2):
        if phase.shape[1] <= offset:
            continue
        weight = torch.minimum(reliability[:, :-offset], reliability[:, offset:])
        same = harmonic[:, :-offset] == harmonic[:, offset:]
        theta = advance if offset == 1 else advance[:, :-1] + advance[:, 1:]
        if offset == 2:
            weight = torch.minimum(weight, reliability[:, 1:-1])
            same = same & (harmonic[:, :-2] == harmonic[:, 1:-1])
        weight = weight * same / offset

        # Transport the phase of the future frame backwards to the current
        # one, and transport the current frame forwards to that neighbour.
        residual = phase[:, offset:] - phase[:, :-offset] - harmonic[:, :-offset] * theta[..., None]
        s = residual.sin() * weight
        c = residual.cos() * weight
        sine = sine + F.pad(s, (0, 0, 0, offset)) - F.pad(s, (0, 0, offset, 0))
        cosine = cosine + F.pad(c, (0, 0, 0, offset)) + F.pad(c, (0, 0, offset, 0))

    # The average may cancel when neighbours disagree. Suppress that
    # correction and avoid the singular gradient of atan2 at the origin.
    stable = sine.square() + cosine.square() > 1e-4
    return torch.atan2(torch.where(stable, sine, torch.zeros_like(sine)),
                       torch.where(stable, cosine, torch.ones_like(cosine)))


class HarmonicMelVocoder(MelVocoder):
    """100 Mel vocoder with a learnable pitch-guided phase correction."""

    def __init__(self, config, dim=256, layers=8, mult=3):
        super().__init__(config, dim=dim, layers=layers, mult=mult)
        self.harmonic_gate = nn.Linear(dim, HARMONIC_BANDS)
        nn.init.zeros_(self.harmonic_gate.weight)
        nn.init.zeros_(self.harmonic_gate.bias)

    def load_base_weights(self, state):
        result = self.load_state_dict(state, strict=False)
        if set(result.missing_keys) != {"harmonic_gate.weight", "harmonic_gate.bias"} or result.unexpected_keys:
            raise ValueError(f"Incompatible base vocoder: {result}")
        nn.init.zeros_(self.harmonic_gate.weight)
        nn.init.zeros_(self.harmonic_gate.bias)

    def forward(self, mel, pitch, lengths=None, return_correction=False):
        c = self.config
        x = torch.cat(((mel - c.mel_mean) / c.mel_scale, pitch), dim=-1)
        x = self.norm(self.embed(x.transpose(1, 2)).transpose(1, 2))
        hidden = self.final(self.blocks(x))
        mag, phase = self.head(hidden).float().chunk(2, -1)
        gains = self.harmonic_gate(hidden).float()

        with torch.autocast(device_type=mel.device.type, enabled=False):
            # Interpolate across frequency to avoid discontinuities between
            # bands. The signed gate lets training choose a bounded residual
            # correction, including zero when the F0 reference is unreliable.
            gain = F.interpolate(gains, size=phase.shape[-1], mode="linear", align_corners=True).tanh()
            correction = gain * harmonic_phase_delta(phase, pitch, c, lengths)
            spectrum = torch.polar(mag.clamp(-14, 6).exp(), phase + correction).transpose(1, 2)
            spectrum = torch.cat((spectrum, spectrum[..., -1:]), dim=-1)
            wave = torch.istft(spectrum, c.n_fft, c.hop, window=self.window, center=True,
                               length=mel.shape[1] * c.hop)
            if lengths is not None:
                wave = wave * length_mask(lengths * c.hop, wave.shape[1])
            if return_correction:
                return wave, correction
            return wave


def resume_harmonic_adamw(model, state, lr, from_base):
    """Preserve AdamW moments for all old parameters; new gate starts fresh."""
    base = [p for name, p in model.named_parameters() if not name.startswith("harmonic_gate.")]
    gate = list(model.harmonic_gate.parameters())
    optimizer = torch.optim.AdamW(base, lr=lr, betas=(.8, .99))
    if from_base:
        optimizer.load_state_dict(state)
        optimizer.add_param_group({"params": gate, "lr": lr})
    else:
        optimizer.add_param_group({"params": gate, "lr": lr})
        optimizer.load_state_dict(state)
    if any(group["lr"] != lr for group in optimizer.param_groups):
        raise ValueError("Checkpoint learning rate does not match the harmonic refinement")
    return optimizer
