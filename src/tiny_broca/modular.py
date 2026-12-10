"""Independent 80-band power-log-mel acoustic and waveform models."""
import torch
from torch import nn
from torch.nn import functional as F
from .config import Config
from .model import TinyBroca, length_mask
from .data import continuous_pitch

FORMAT = "voco-modular-8m-v1"


class Acoustic(TinyBroca):
    def __init__(self, config):
        super().__init__(config)
        del self.vocoder
        self.mel_head = nn.Linear(config.channels, config.n_mels)

    def forward(self, batch, teacher_probability=1.0):
        hidden, mask = self.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["speakers"])
        duration = self.duration(hidden, mask).float()
        frames, fm, lengths = self.expand(hidden, batch["durations"], mask, batch["speakers"])
        prosody_hidden, pred = self.predict_prosody(frames, fm)
        pred = pred.float()
        condition = self.hard_prosody(pred.detach())
        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
        condition = torch.where(teacher[:, None, None], batch["prosody"], condition)
        acoustic = self.decode(prosody_hidden, condition.to(prosody_hidden.dtype), fm)
        mel = self.mel_head(acoustic).float() * self.config.mel_scale + self.config.mel_mean
        return mel, pred, duration, fm, mask

    @torch.no_grad()
    def synthesize_features(self, tokens, stress, lengths, speakers, pitch_shift=0., pitch_range=1.):
        hidden, mask = self.encode(tokens, stress, lengths, speakers)
        durations = self.predict_durations(hidden, mask, tokens)
        frames, fm, lengths = self.expand(hidden, durations, mask, speakers)
        hidden, pred = self.predict_prosody(frames, fm)
        p = self.hard_prosody(pred.float())
        # Change the conditioning of both the acoustic decoder and vocoder.
        voiced = (p[..., 1] > .5) & fm
        mean = (p[..., 0] * voiced).sum(1) / voiced.sum(1).clamp_min(1)
        p[..., 0] = mean[:, None] + (p[..., 0] - mean[:, None]) * pitch_range + pitch_shift * 0.057762265
        import math
        p[..., 0].clamp_(math.log(self.config.f0_min / self.config.pitch_reference_hz),
                         math.log(self.config.f0_max / self.config.pitch_reference_hz))
        h = self.decode(hidden, p.to(hidden.dtype), fm)
        mel = self.mel_head(h).float() * self.config.mel_scale + self.config.mel_mean
        return mel, p[..., :2], lengths


class ConvNeXt(nn.Module):
    def __init__(self, dim=256, mult=3):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, dim * mult)
        self.down = nn.Linear(dim * mult, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x):
        y = self.norm(self.dw(x.transpose(1, 2)).transpose(1, 2))
        return x + self.gamma * self.down(F.gelu(self.up(y)))


class MelVocoder(nn.Module):
    def __init__(self, config, dim=256, layers=8, mult=3):
        super().__init__()
        self.config = config
        self.embed = nn.Conv1d(config.n_mels + 2, dim, 7, padding=3)
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.Sequential(*(ConvNeXt(dim, mult) for _ in range(layers)))
        self.final = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, config.n_fft + 2)
        self.register_buffer("window", torch.hann_window(config.n_fft), persistent=False)

    def forward(self, mel, pitch, lengths=None):
        c = self.config
        x = torch.cat(((mel - c.mel_mean) / c.mel_scale, pitch), dim=-1)
        x = self.norm(self.embed(x.transpose(1, 2)).transpose(1, 2))
        x = self.blocks(x)
        mag, phase = self.head(self.final(x)).float().chunk(2, -1)
        # FFT, exp and phase are deliberately FP32, even in AMP training.
        with torch.autocast(device_type=mel.device.type, enabled=False):
            spectrum = torch.polar(mag.clamp(-14, 6).exp(), phase).transpose(1, 2)
            # Centered iSTFT needs one additional frame to reconstruct T*hop.
            spectrum = torch.cat((spectrum, spectrum[..., -1:]), dim=-1)
            wave = torch.istft(spectrum, c.n_fft, c.hop, window=self.window, center=True,
                               length=mel.shape[1] * c.hop)
            if lengths is not None:
                wave = wave * length_mask(lengths * c.hop, wave.shape[1])
            return wave


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def config_from_cache(value):
    from dataclasses import fields, replace
    keys = {f.name for f in fields(Config)}
    c = Config.from_dict({k:v for k,v in value.items() if k in keys})
    if (c.sample_rate, c.hop, c.n_fft, c.n_mels) != (24000, 256, 1024, 80):
        raise ValueError("Modular v1 requires the original 24k/256/1024/80 cache")
    return replace(c, channels=192, heads=4, feedforward=640, predictor_channels=128,
                   encoder_layers=4, prosody_layers=2, acoustic_layers=5, vocoder_type="source_filter")
