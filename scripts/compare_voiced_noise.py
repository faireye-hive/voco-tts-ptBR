#!/usr/bin/env python3
"""Compare the original and reduced voiced-noise source-filter output."""

import argparse
import sys
import types
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_broca.infer import load_model, speak
from tiny_broca.model import SourceFilter, cepstrum_response, length_mask, pulse_train
from tiny_broca.text import set_frontend


def reduced_voiced_noise_forward(self, hidden, f0, lengths, noise=None, phase=None,
                                 voicing=None, *, pulse_gain=None, vowel_regions=None):
    """SourceFilter forward with quieter noise in voiced frames."""
    c = self.config
    frames = hidden.shape[1]
    samples = frames * c.hop
    voiced_noise_gain = getattr(self, "voiced_noise_gain", 0.30)

    with torch.autocast(device_type=hidden.device.type, enabled=False):
        hidden = hidden.float()
        audible = length_mask(lengths * c.hop, samples)
        last = (lengths - 1).clamp_min(0)[:, None]

        harmonic = self.harmonic(hidden)
        if vowel_regions is not None:
            harmonic = self._steady_vowel_filter(harmonic, vowel_regions)
        split = c.cep_causal + c.cep_anti
        sub = self._subframes(frames, lengths, self.harmonic_steps)
        here = sub // self.harmonic_steps
        following = torch.minimum((sub + 1) // self.harmonic_steps, last)
        causal = 0.5 * (
            self._take(harmonic[..., :c.cep_causal], here)
            + self._take(harmonic[..., :c.cep_causal], following)
        ) * self.causal_lifter
        anti = 0.5 * (
            self._take(harmonic[..., c.cep_causal:split], here)
            + self._take(harmonic[..., c.cep_causal:split], following)
        ) * self.anti_lifter
        causal = torch.cat((
            causal[..., :1]
            + harmonic[..., split:].flatten(1).gather(1, sub)[..., None],
            causal[..., 1:],
        ), dim=-1)
        harmonic_response = cepstrum_response(causal, anti, c.synth_fft)

        noise_params = self.noise(hidden)
        sub = self._subframes(frames, lengths, self.noise_steps)
        shape = self._take(noise_params[..., :c.noise_cep], sub // self.noise_steps) * self.noise_lifter
        shape = torch.cat((
            shape[..., :1]
            + noise_params[..., c.noise_cep:].flatten(1).gather(1, sub)[..., None],
            shape[..., 1:],
        ), dim=-1)
        noise_response = cepstrum_response(shape, None, c.noise_fft)

        f0 = f0.float().gather(
            1, torch.minimum(torch.arange(frames, device=f0.device)[None], last)
        )
        pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
        if noise is None:
            noise = torch.randn(hidden.shape[0], samples, device=hidden.device)

        noise_scale = torch.ones_like(pulses)
        if voicing is not None or pulse_gain is not None:
            frame_index = torch.minimum(torch.arange(frames, device=hidden.device)[None], last)
            position = torch.arange(samples, device=hidden.device, dtype=torch.float32) / c.hop
            low = position.floor().long()
            weight = position - low

            def interpolate(control):
                values = control.float().gather(1, frame_index)
                values = torch.cat((values, values[:, -1:]), dim=1)
                return values[:, low] * (1 - weight) + values[:, low + 1] * weight

            if pulse_gain is not None:
                pulses = pulses * interpolate(pulse_gain)
            if voicing is not None:
                voiced = interpolate(voicing)
                pulses = voiced * pulses + (1 - voiced) * noise * audible
                noise_scale = 1.0 - (1.0 - voiced_noise_gain) * voiced

        harmonic_wave = self._shape(
            pulses, harmonic_response, c.synth_fft, c.synth_hop, self.synth_window
        )
        noise_wave = self._shape(
            noise * audible, noise_response, c.noise_fft, c.noise_hop, self.noise_window
        ) * noise_scale
        return (harmonic_wave + noise_wave) * audible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=ROOT / "runs/ft-en-ptbr/step-00017000.pt",
        help="checkpoint source_filter de treino ou inferência",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "runs/ft-en-ptbr",
        help="pasta para os dois WAVs",
    )
    parser.add_argument(
        "--text", default=(
            "Todos os anos, por volta de outubro, quase 1,5 milhão de herbívoros "
            "viajam em direção às planícies do sul."
        ),
    )
    parser.add_argument("--voiced-noise-gain", type=float, default=0.30,
                        help="ganho do ruído durante voz sonora (0.30 = 30%%)")
    args = parser.parse_args()

    if not 0 <= args.voiced_noise_gain <= 1:
        parser.error("--voiced-noise-gain precisa ficar entre 0 e 1")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint não encontrado: {args.checkpoint}")

    set_frontend("pt")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    step = int(state.get("step", 0))
    del state
    model = load_model(args.checkpoint, device="cpu")
    if not isinstance(model.vocoder, SourceFilter):
        parser.error("este teste exige um checkpoint com vocoder source_filter")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    text = args.text
    sample_rate = model.config.sample_rate
    common = {"seed": 0, "pitch_range": 0.85, "pitch_smooth_ms": 50,
              "steady_vowels": True, "unvoiced_noise": True}

    original, _, _ = speak(model, text, "M1", **common)
    original_path = args.output_dir / f"1_original_{step}.wav"
    sf.write(original_path, original.numpy(), sample_rate, subtype="FLOAT")

    model.vocoder.voiced_noise_gain = args.voiced_noise_gain
    model.vocoder.forward = types.MethodType(reduced_voiced_noise_forward, model.vocoder)
    clean, _, _ = speak(model, text, "M1", **common)
    clean_path = args.output_dir / f"2_ruido_reduzido_{step}.wav"
    sf.write(clean_path, clean.numpy(), sample_rate, subtype="FLOAT")

    for label, path, wave in (
        ("Original", original_path, original),
        ("Ruído reduzido nas partes sonoras", clean_path, clean),
    ):
        peak = float(wave.abs().max())
        print(f"{label}: {path} | {len(wave) / sample_rate:.2f}s | pico={peak:.4f}")


if __name__ == "__main__":
    main()
