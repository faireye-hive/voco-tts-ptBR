# Acoustic Mel V4.1 — scratch training

Derived from the V4 branch; the Acoustic and MelVocoder architecture, feature
cache, tokenizer and portable checkpoint format are unchanged. No Postnet
or new inference parameters. The default run creates randomly initialized
Acoustic weights and trains all Acoustic parameters. The already trained
vocoder is frozen. The old V1 acoustic may still be read by the quality
scanner and comparison cell, never as scratch training initialization.

## Kaggle setup

Import notebooks/kaggle_modular_8m_acoustic_v41.ipynb. Use T4 x2, Internet and
HF_TOKEN in Kaggle Secrets. Execute cache and quality-filter cells first.
The notebook can reuse the previous V4/V3.1 local filter or an explicitly
selected QUALITY_FILTER_OVERRIDE (local path or HF repo-relative path).
The manifest hash must match. If no filter is available, it runs the
existing V3.1 scanner and quarantine.

Defaults:
- INIT_VERSION="SCRATCH", PROFILE="D", BATCH=32 per rank (64 global).
- TARGET_STEPS=100000, LEARNING_RATE=3e-4, WARMUP=1000.
- EMA_DECAY=.995, SAVE_EVERY=1000, KEEP_EVERY=5000.
- SMOKE=True: 8 steps at the actual batch size, including audio guidance.
- For real training set SMOKE=False; optionally STOP_AT=3000 or 10000
  before extending to 30000/100000. The fixed schedule remains 100000.
- With the same RUN_NAME and settings, restore last.pt. Change RUN_NAME
  only to start a separate run. Never resume V4 optimizer states into V4.1.

A/B/C/D Mel and prosody profiles are inherited from V4. D enables all
low-band/shape/detail and temporal prosody losses. Scratch schedules:
- updates 1–3000: real prosody as decoder conditioning; predict and supervise
  duration, prosody and Mel as usual.
- updates 3001–10000: progressively replace real conditioning with predicted.
- updates 10001–30000: progressively introduce frozen-vocoder STFT/Mel losses;
  audio losses are not computed for training before this (validation still
  computes them); weights .125 and .25, half the previous V4 defaults because
  a V4 gradient check showed audio guidance could dominate Mel gradients.
- after update 10000: allow adaptive downweighting with historical threshold,
  nonzero .25 floor. Automatic static quality quarantine stays enabled
  throughout. No audio is deleted.
- after 30000: full configured audio loss. Fixed cosine LR decays to 10%
  of initial rate; stop based on validation and free synthesis, not step count.

To use fine-tuning instead, select V1 or V2/INIT_ACOUSTIC_PATH, choose new
RUN_NAME, and adjust teacher and audio schedules explicitly. Scratch does not
require an init Acoustic checkpoint in the trainer. Keep an explicit frozen
guide (default V1 finetune 10000).

## Large batch and reliability

The expensive vocoder waveform objective uses a single batch forward and
vectorized per-utterance STFT reductions even if some samples are downweighted.
The existing per-sample acoustic reductions still run when outliers occur.
Batch size 32 may fit on one dataset batch but later long utterances or the
audio-guided phase may need more memory; the smoke run exercises both phases
but cannot prove all batches fit. If it fails, start a new RUN_NAME with a
smaller batch. The existing minimum 128-frame annotation filter remains.

The notebook retains HF checkpoint backup/restore, disk guard, validation
and oracle listening. Raw and EMA parameters plus optimizer/scaler states
remain in last.pt. Portable checkpoints contain EMA when enabled.
Torchrun now saves rank stdout/stderr to OUT/ddp_logs and tees output,
with elastic error reporting to help identify the first rank failure.
This is instrumentation, not a proven fix for the previous Broken pipe.
Do not confuse remaining GPU quota with SESSION_HOURS for a single session.

Training log fields audio_active, audio_ramp, teacher_probability and
outlier_active identify the stage. When audio_active=false the training
audio loss is logged as 0 because it was not evaluated, not because the
model achieved zero error. Validation audio metrics remain measured.
Compare low-band detail, audio Mel/STFT, listening with real and predicted
pitch, and text-only synthesis; durations are still teacher-aligned during
training. No claim of improved speech quality until listening.

## Tests

Run python -m unittest discover -s tests -p 'test_acoustic_v4*.py'.
New tests cover curriculum boundaries and vectorized spectral loss
equivalence with per-sample weights, including finite nonzero gradients.
A CPU test of the new helper using the provided project's spectral loss
implementation passed; the published integrated trainer, two-GPU smoke,
actual data, HF resume and full scratch training have not been run here.
