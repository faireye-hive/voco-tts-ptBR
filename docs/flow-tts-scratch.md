# Flow TTS scratch — independent acoustic model

The original conditional Flow used the entire pretrained Acoustic as a Mel
prior. The Direct variant removed the old Mel decoder but still reused the
pretrained text/duration/prosody frontend. The scratch variant creates all
acoustic weights independently, including text encoder, duration, F0, voicing,
energy, and Direct Flow. It does not instantiate or load an old Acoustic.

Default acoustic parameter count: 4,044,725 trainable; external frozen Mel
vocoder: 3,588,354. No Postnet. The training objective combines rectified
flow velocity, duration/pause/cumulative duration, pitch/voicing/energy,
and target energy/temporal-energy residual losses. Real aligned durations
are used for training; teacher prosody is gradually replaced by predictions.
Text-only WAVs use predicted durations and prosody.

## Local pilot

Use an aligned bundle and a matching frozen vocoder; no old Acoustic
checkpoint is supplied.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
nice -n 15 python -u scripts/pilot_flow_tts_scratch.py \
  --bundle download/piloto_acoustic_250_aligned.pt \
  --vocoder FLOW/vocoder.pt \
  --output FLOW/pilot_scratch250 \
  --batch 2 --steps 5000 --seconds 7200 --threads 1 --measure-every 1000
```

Use `--resume` to continue the same run. Total steps are cumulative, not
additional. The recipe and input hashes are checked. Checkpoints at each
evaluation are archived alongside latest and best. Use larger evaluation
intervals to reduce disk use. Model weights, optimizer and RNG are saved.
Audio quality should be assessed on unseen phrases, not Mel L1 alone.

Local CPU smoke: 250 train / 8 holdout, 100 updates, holdout Mel L1
4.34093 to 2.53957. This validates execution and joint training, not natural
speech or GPU performance.

## Earlier Direct model and inference controls

`pilot_acoustic_flow_direct.py` trains a new Flow decoder with a frozen
pretrained frontend, unlike the scratch model. `test_flow_direct_energy.py`
compares the original Direct checkpoint with energy-guided ODE integration.
`flow_energy.py` uses predicted RMS and a broadband Mel energy proxy to
reduce rapid deviations; it does not guarantee acoustic phase or exact
waveform loudness. The local 28k checkpoint had envelope jump P90 2.896 dB;
the combined energy/pause variant measured 2.445 dB over two previews.
High-band quiet-region energy did not improve versus the original, so
listening remains necessary. `flow_harmonic.py` provides optional constraints
for the earlier conditional Flow decoder.
