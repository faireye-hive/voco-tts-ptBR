# Acoustic Mel V4 — experimental

Base: experimental/voco-modular-8m-v31. No changes to Acoustic, MelVocoder,
tokenizer, cache format or inference parameter count. V4 trains the Acoustic
itself, not a Postnet. The vocoder is frozen but differentiable with respect to
its Mel input. All added loss functions and EMA are training-only.

## Kaggle

Import notebooks/kaggle_modular_8m_acoustic_v4.ipynb. Enable Internet and
GPU T4 x2; add HF_TOKEN using Kaggle Secrets. Run the cache and quality
scanner cells. Start with SMOKE=True (8 steps; test suite runs first);
after it completes, set SMOKE=False and rerun the configuration and training
cells. Smoke and real run paths are distinct.

By default starts from V1 acoustic 100000 and finetune vocoder 10000.
For direct comparison with the 75k offline experiments, provide
INIT_ACOUSTIC_PATH and GUIDE_VOCODER_PATH pointing to compatible portable
checkpoints already available in Kaggle. Do not change these paths/content
mid-run. The recipe records their SHA-256 hashes and the filter hash.

Use the same init, guide, filter, seed, LR, batch, EMA and outlier settings
across profiles. Each profile has its own run name and remote namespace.

| Profile | Mel weights | Extra low-band terms | Prosody terms |
|---|---|---|---|
| A | Uniform | Off | Off |
| B (default) | 3x below 2 kHz, 2x 2–4 kHz, 1x above | Off | Off |
| C | As B | Energy proxy .5, shape .5, local detail .25 | Off |
| D | As C | As C | F0 delta .5, acceleration .25, voicing .25, energy delta .1 |

Weights are normalized to mean 1 (including frequency derivative weights);
low-band energy is a log-sum-exp proxy over log-power Mel bins, not calibrated
physical energy. Shape compares centered spectra; detail matches absolute
local gradients in time/frequency rather than maximizing roughness. Prosody
matches target derivatives, not arbitrary smoothing, and F0 terms require
consecutive trusted voiced frames. They do not directly optimize waveform phase.

All profiles use the existing guided audio loss, the V3.1 automatic quarantine
and by default EMA=.995 and adaptive sample weighting. A is a V4 control, not
an exact reproduction of V3.1. To compare with the original behavior set
EMA_DECAY=0 and OUTLIER_FLOOR=1 for every profile. CONTRAST_WEIGHT remains
zero by default to isolate the new band-specific detail objective.

## Bad audio

Existing automatic quarantine removes severe invalid/silent/clipped/DC
samples and combined suspicious cases from training only; original recordings
and validation remain unchanged. A high Mel MAE alone is not proof of noise.
After at least 64 historical sample errors, V4 computes the original robust
threshold (max of 2*median and median+6*robust sigma) over prior batches.
A sample above it has its loss contribution multiplied by max(floor,
threshold/MAE). Default floor .25; no forced per-batch quota. The raw MAE,
threshold and weight are logged to outliers_rank*.jsonl. This is a heuristic,
not a calibrated audio quality model. Set floor=1 to disable weighting.

## Checkpoints and inference

Resume requires the same recipe, including the fixed LR schedule, source
hashes and quality filter. The resume checkpoint last.pt contains raw Acoustic
weights plus EMA, optimizer, scaler and guard state. Portable acoustic.pt,
best_*.pt and archived portable checkpoints contain EMA weights when enabled.
Use these for synthesis rather than last.pt. Changing profile, loss weights,
EMA, guide or source requires a fresh RUN_NAME (initialize from a portable
checkpoint, not resume). V3.1 and V4 optimizer states are not interchangeable.

The existing validation audio STFT/Mel metrics and best checkpoint rules
remain. V4 additionally logs low-band MAE, detail ratio, low-band shape and
energy, temporal prosody terms, full-Mel oracle and low-band oracle with
predicted pitch, and real-Mel/real-pitch reconstruction. Use the new notebook
Oracle listening cell to compare the same phrase with real and predicted
Mel/pitch. Use the free-text synthesis cell to evaluate generalization.
A lower spectral metric or detail ratio near 1 does not prove better sound.
No real audio is required for free-text synthesis.

Suggested order: smoke, then B and A at 1000–3000 steps (same schedule),
listen on held-out/free-text samples, then C; try D if pitch artifacts remain.
Use STOP_AT for a shorter initial run (keep schedule fixed). Do not blindly
extend training if validation worsens.

## Validation status

Regression tests: python -m unittest discover -s tests -p test_acoustic_v4.py.
The notebook runs these before the smoke train. Full dual-GPU training,
checkpoint resumption on actual Kaggle data and listening quality must still
be verified. Duration perturbation/realignment, dedicated harmonic/phase loss
and adversarial Mel training are deliberately deferred to separate experiments.
