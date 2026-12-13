# Experimental conditional Mel flow

The original Acoustic/Vocoder checkpoints and feature cache are unchanged.
The acoustic prior (including duration and prosody) and the vocoder are frozen.
The new trainable velocity network conditions on frame-level hidden features,
prosody, and prior Mel. It uses conditional rectified flow with a Gaussian source
centered on the prior, a linear interpolation to the normalized real Mel, and
a velocity MSE objective. Inference uses a midpoint ODE integrator (8 steps by
default). This is a warm-start flow decoder, not a pure unconditional F5-style
decoder or a one-pass Postnet.

Training uses real durations and predicted prosody; evaluation compares the
same aligned baseline/flow against real Mel, and additionally generates
free-running text audio with predicted durations. Audition those WAVs before
choosing a model. Holdout Mel is a diagnostic, not a measure of naturalness.
No speaker diversity is implied by this single-speaker pilot.

## Resume locally

From the repository root:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 15 python -u scripts/pilot_acoustic_flow.py \
  --bundle download/piloto_acoustic_250_aligned.pt \
  --acoustic download/100k/acoustic_100000.pt \
  --vocoder download/100k/vocoder.pt \
  --output download/100k/flow_pilot_250 \
  --batch 2 --steps 2000 --seconds 600 --measure-every 100 --eval-limit 8 --resume
```

For a new experiment use a new output directory and omit --resume. The --steps
argument is the accumulated number of updates in this flow pilot, not an
additional number. The --seconds limit covers training, with evaluation and
checkpoint writing allowed to finish. The SHA-256 of all input files and the
training recipe are checked at resume. Checkpoints contain the flow weights
and optimizer, not duplicate frozen 100k weights. For CUDA use --device cuda
(no CUDA_VISIBLE_DEVICES="" in that case); CPU/GPU trajectory equality is not
guaranteed. Batch size and other recipe values must remain unchanged on resume.

## CPU pilot results

250 training samples, first 8 aligned holdouts, batch 2, one CPU thread.
The frozen Acoustic baseline had aligned Mel L1 0.7082. Flow with noise
0.30 had L1 1.4457 initially and 1.4231 after 500 updates. Flow with noise
0.05 had L1 0.7638 initially and 0.7912 after 200 updates. Neither beat
the baseline on this metric. Both runs produce paired listening examples;
no perceptual improvement has yet been established.

The low-noise experiment can be resumed with the command above, changing
the output to `download/100k/flow_pilot_250_low_noise` and adding
`--noise-std .05`. Preserve the original 100k models for comparison.

Listening feedback (Eliel, one holdout phrase): the 200-update, low-noise
Flow Matching version sounded slightly better than Acoustic 100k, with a
perceived reduction in the artifact. This is preliminary subjective evidence,
not a controlled listening benchmark or a generalization claim.
