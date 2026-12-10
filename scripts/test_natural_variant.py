#!/usr/bin/env python3
"""Generate the experimental lower-harmonic, low-passed Tiny-Broca sample."""

import argparse
import sys
import types
from dataclasses import replace
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_broca.infer import load_model, speak
from tiny_broca.model import SourceFilter, cepstrum_response, length_mask, pulse_train
from tiny_broca.text import set_frontend


def natural_forward(self, hidden, f0, lengths, noise=None, phase=None, voicing=None,
                    *, pulse_gain=None, vowel_regions=None):
    c = self.config
    frames = hidden.shape[1]
    samples = frames * c.hop
    voiced_noise_gain = self.voiced_noise_gain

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
        # Limita o brilho do ramo harmônico; o ruído de s/f/ch não passa por este filtro.
        if self.lowpass_hz > 0:
            pulses = torchaudio.functional.lowpass_biquad(
                pulses, c.sample_rate, cutoff_freq=self.lowpass_hz, Q=0.55
            )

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
    )
    parser.add_argument(
        "--output", type=Path, default=None,
    )
    parser.add_argument(
        "--text", default=(
            "Todos os anos, por volta de outubro, quase 1,5 milhão de herbívoros "
            "viajam em direção às planícies do sul."
        ),
    )
    parser.add_argument("--harmonic-limit", type=float, default=0.26)
    parser.add_argument("--voiced-noise-gain", type=float, default=0.45)
    parser.add_argument("--lowpass-hz", type=float, default=3400.0)
    args = parser.parse_args()

    if not 0 < args.harmonic_limit < 0.5:
        parser.error("--harmonic-limit deve ser maior que 0 e menor que 0.5")
    if not 0 <= args.voiced_noise_gain <= 1:
        parser.error("--voiced-noise-gain deve ficar entre 0 e 1")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint não encontrado: {args.checkpoint}")

    set_frontend("pt")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    step = int(state.get("step", 0))
    del state
    model = load_model(args.checkpoint, device="cpu")

    if not isinstance(model.vocoder, SourceFilter):
        parser.error("este patch exige um checkpoint com vocoder source_filter")
    if not 0 <= args.lowpass_hz < model.config.sample_rate / 2:
        parser.error("--lowpass-hz deve ser 0 (desligado) ou ficar abaixo de metade da taxa de amostragem")
    args.output = args.output or ROOT / f"runs/ft-en-ptbr/3_natural_{step}.wav"
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Config é frozen: cria uma cópia com o teto harmônico desejado e aponta
    # tanto o modelo quanto o SourceFilter para a mesma configuração.
    model.config = replace(model.config, harmonic_limit=args.harmonic_limit)
    model.vocoder.config = model.config
    model.vocoder.voiced_noise_gain = args.voiced_noise_gain
    model.vocoder.lowpass_hz = args.lowpass_hz
    model.vocoder.forward = types.MethodType(natural_forward, model.vocoder)

    wave, _, _ = speak(
        model,
        args.text,
        "M1",
        seed=0,
        pitch_range=0.85,
        pitch_smooth_ms=25,
        steady_vowels=False,
        soften_word_tails=True,
    )
    sf.write(args.output, wave.numpy(), model.config.sample_rate, subtype="FLOAT")
    print(f"Salvo: {args.output}")
    print(f"Duração: {len(wave) / model.config.sample_rate:.2f}s | pico={float(wave.abs().max()):.4f}")


if __name__ == "__main__":
    main()
