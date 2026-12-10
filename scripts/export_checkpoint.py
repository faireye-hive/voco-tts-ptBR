"""Export the inference model from a full training checkpoint (last.pt or step-*.pt).

The export holds the speech model only: no optimizer state, no auxiliary mel
head and no discriminators.
"""

import argparse
from pathlib import Path
import torch

from tiny_broca.infer import load_model
from tiny_broca.train import export_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "system" not in state:
        parser.error("informe um checkpoint de treino com a chave 'system'")
    step, annotation = state["step"], state.get("annotation")
    del state
    model = load_model(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    synthesis = {"unvoiced_noise": model.unvoiced_noise, "voiced_vowels": model.voiced_vowels}
    export_model(model, args.output, step, annotation, synthesis)
    print(f"Exportado passo {step}: {args.output}")


if __name__ == "__main__":
    main()
