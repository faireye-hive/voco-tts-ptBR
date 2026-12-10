import argparse
import os
from pathlib import Path
import sys
import torch
from .config import CHECKPOINT_FORMAT, Config
from .model import TinyBroca
from .text import FRONTEND_VARIABLE, FRONTENDS, frontend_fingerprint, phonemize, set_frontend


def checkpoint_frontend_fingerprint(state):
    """Read the front-end fingerprint from both checkpoint metadata formats."""
    frontend = state.get("frontend")
    if isinstance(frontend, dict):
        frontend = frontend.get("fingerprint")
    if not isinstance(frontend, str):
        raise ValueError("checkpoint does not contain a usable phoneme front-end fingerprint")
    return frontend


def load_model(path, device="cpu", check_frontend=True):
    """``check_frontend=False`` lets a checkpoint speak tokens of the other
    front end (same inventory, slightly different conventions): for listening
    tests of the new phonemizer before the model is retrained on it."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported checkpoint format: byte-token checkpoints (format 2-3) cannot be used with this code")
    if check_frontend and checkpoint_frontend_fingerprint(state) != frontend_fingerprint():
        raise ValueError("checkpoint was trained with a different phoneme inventory/front end")
    model = TinyBroca(Config.from_dict(state["config"]))
    if state.get("architecture") == "tiny-broca-neural":
        from .neural_vocoder import NeuralVocoder
        if "generator_config" not in state:
            raise ValueError("tiny-broca-neural checkpoint is missing generator_config")
        model.vocoder = NeuralVocoder(model.config, state["generator_config"])
    if "model" in state:
        weights = state["model"]
    elif "system" in state:
        # Full training snapshots store TrainingSystem.state_dict(), where the
        # inference model is namespaced under "model." alongside training-only
        # parameters such as mel_head. Allow testing these checkpoints directly.
        weights = {
            name.removeprefix("model."): value
            for name, value in state["system"].items()
            if name.startswith("model.")
        }
        if not weights:
            raise ValueError("training checkpoint has no model weights under system['model.*']")
    else:
        raise ValueError("checkpoint has neither exported 'model' weights nor a training 'system' state")
    model.load_state_dict(weights, strict=True)
    # Synthesis settings are explicit in exports and in the training recipe.
    synthesis = state.get("synthesis") or {}
    recipe = state.get("recipe", {})
    if "unvoiced_noise" not in synthesis:
        synthesis["unvoiced_noise"] = recipe.get("switched_excitation", False)
    if "voiced_vowels" not in synthesis:
        synthesis["voiced_vowels"] = recipe.get("voiced_vowel_targets", True)
    model.unvoiced_noise = bool(synthesis.get("unvoiced_noise", False))
    model.voiced_vowels = bool(synthesis.get("voiced_vowels", True))
    return model.to(device).eval()


def match_frontend(path):
    """Select the front end the checkpoint was trained with."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    wanted = checkpoint_frontend_fingerprint(state)
    for name in FRONTENDS:
        set_frontend(name)
        try:
            if frontend_fingerprint() == wanted:
                return name
        except ImportError:
            continue
    set_frontend(FRONTENDS[0])
    return None


def speak(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, *,
          pitch_smooth_ms=0.0, unvoiced_noise=None, soften_word_tails=False, steady_vowels=False):
    """Text -> (float waveform tensor, phonemized text). Same front end as training."""
    device = next(model.parameters()).device
    phones = phonemize(text)
    if len(phones) > model.config.max_tokens:
        raise ValueError("text is too long for one utterance; split it into sentences")
    tokens = torch.tensor([phones.ids], device=device)
    stress = torch.tensor([phones.stress], device=device)
    speaker = torch.tensor([model.config.speakers.index(voice)], device=device)
    if unvoiced_noise is None:
        unvoiced_noise = getattr(model, "unvoiced_noise", False)
    audio, lengths, details = model.synthesize(
        tokens, stress, torch.tensor([len(phones)], device=device), speaker,
        speed, pitch_shift, seed, pitch_range, unvoiced_noise=unvoiced_noise, pitch_smooth_ms=pitch_smooth_ms,
        voiced_vowels=getattr(model, "voiced_vowels", True),
        soften_word_tails=soften_word_tails, steady_vowels=steady_vowels,
    )
    if not torch.isfinite(audio).all():
        raise RuntimeError("model produced non-finite audio")
    return audio[0, :int(lengths[0])].cpu(), phones, details


def main():
    parser = argparse.ArgumentParser(description="Generate speech from a trained tiny-broca inference checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--voice", choices=("F1", "M1"), default="F1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--pitch-shift", type=float, default=0, help="Added to log F0 (0.058 is about one semitone)")
    parser.add_argument("--pitch-range", type=float, default=1, help="Scale pitch movement around the utterance mean (1 = as predicted)")
    parser.add_argument("--pitch-smooth-ms", type=float, default=0,
                        help="Smooth oscillator pitch within voiced regions over this window (0 = off, up to 200 ms)")
    parser.add_argument("--unvoiced-noise", action=argparse.BooleanOptionalAction, default=None,
                        help="Use noise instead of pulses in unvoiced frames (default: checkpoint setting)")
    parser.add_argument("--soften-word-tails", action="store_true",
                        help="Reduce periodic excitation in quiet word endings")
    parser.add_argument("--steady-vowels", action="store_true",
                        help="Smooth the vocoder's harmonic filter within each voiced vowel")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frontend", choices=FRONTENDS, help="Phonemizer (default: TINY_BROCA_FRONTEND, else the one the checkpoint was trained with)")
    parser.add_argument("--allow-frontend-mismatch", action="store_true",
                        help="Speak although the checkpoint was trained on the other front end's tokens")
    args = parser.parse_args()
    import soundfile as sf
    if args.frontend:
        set_frontend(args.frontend)
    elif FRONTEND_VARIABLE not in os.environ:
        match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, args.device, check_frontend=not args.allow_frontend_mismatch)
    if not 0 <= args.pitch_smooth_ms <= 200:
        parser.error("--pitch-smooth-ms must be between 0 and 200")
    if getattr(model.vocoder, "is_neural_vocoder", False):
        unsupported = []
        if args.pitch_shift != 0:
            unsupported.append("--pitch-shift")
        if args.pitch_smooth_ms != 0:
            unsupported.append("--pitch-smooth-ms")
        if args.unvoiced_noise is not None:
            unsupported.append("--[no-]unvoiced-noise")
        if args.soften_word_tails:
            unsupported.append("--soften-word-tails")
        if args.steady_vowels:
            unsupported.append("--steady-vowels")
        if unsupported:
            print("Aviso: o vocoder neural não usa estes controles do oscilador: " + ", ".join(unsupported),
                  file=sys.stderr)
    wave, phones, _ = speak(model, args.text, args.voice, args.speed, args.pitch_shift, pitch_range=args.pitch_range,
                            pitch_smooth_ms=args.pitch_smooth_ms, unvoiced_noise=args.unvoiced_noise,
                            soften_word_tails=args.soften_word_tails, steady_vowels=args.steady_vowels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Floating WAV preserves output for inspection; no silent clipping or normalization.
    sf.write(args.output, wave.numpy(), model.config.sample_rate, subtype="FLOAT")
    print(" ".join(phones.symbols))
    print(f"Saved {len(wave)/model.config.sample_rate:.2f}s; peak={float(wave.abs().max()):.4f}")


if __name__ == "__main__":
    main()
