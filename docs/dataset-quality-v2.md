# Dataset Quality V2 (neural)

This is a separate, inference-only audit for the M1 training corpus, designed
to use existing features and alignment, not to retrain or rerun Whisper.
The training notebook and trainer are unchanged. The source audio, validation
set and annotation manifests are never modified.

## Models

- DNSMOS P.835/P.808 via TorchMetrics 1.7.4: voice quality, background,
  overall quality and P.808 MOS. CPU ONNX runtime, with session caching.
- Optional NISQA v2.0 via TorchMetrics: MOS, noisiness, discontinuity,
  coloration, loudness. Disabled by default because original weights have
  CC BY-NC-SA 4.0 terms (https://github.com/gabrielmittag/NISQA).
- Existing signal metrics: RMS, peak, clipping, DC offset and quiet/active
  energy ratio. The latter is a noise proxy, not a measured SNR.

Both neural models are estimates, not ground-truth labels or proof of
corruption. DNSMOS internally resamples and repeats short inputs to its
required window. It can miss high-band artifacts above its Nyquist frequency
and is not calibrated specifically for this Portuguese TTS corpus. No new
ASR, speaker verification or dedicated FFT defect detector is included.

## Use on Kaggle

Import notebooks/kaggle_dataset_quality_v2.ipynb. Prefer Accelerator=None
to conserve GPU quota. Use a separate CPU session (or after current training
has stopped). Reuse the same CACHE_KEY/CACHE_DIR as V4.1, or restore the
original cache from HF. The default scanner uses two CPU workers and two
threads per worker. A smoke inference of two recordings and unit tests run
first. The model weights are downloaded by TorchMetrics, not bundled here.

Scan every M1 training ID (including those shorter than the current trainer's
128-frame minimum). Each shard atomically saves its records every 50 samples.
If the session is interrupted, rerun with the same SCAN_NAME, versions and
shard count; snapshots are uploaded periodically to HF. IDs, text and scores
are stored in snapshots/reports; use BACKUP_HF=False if the repo is not
appropriate for those data. Model/backend versions, cache hashes and code
hashes are checked before continuing. Model downloads are managed by
TorchMetrics; exact remote weight bytes are not independently pinned.

The build requires a complete scan. No inference failures are labeled as
bad recordings; the scan stops instead. Hard clipping, DC and near silence
remain rejection criteria. Severe neural cutoffs (default SIG<2.8,
BAK<2.8, OVRL<2.5, optional NISQA MOS<2.8) are individually sufficient.
STRICT=True also quarantines moderate DNSMOS cases supported by NISQA,
clipping or elevated noise-floor proxy. Moderate model scores alone are
flagged as suspects. Thresholds are experimental and configurable.

MAX_FRACTION=.20 is a safety ceiling (not a target); the report is generated
but filter export is blocked if either all M1 or eligible M1 rejections
exceed it. Inspect scores and listen before increasing the cap. The notebook
can union a previous filter using BASE_FILTER_OVERRIDE; if a previous local
filter exists it is reused. Set the explicit old HF path for a new CPU
session if it is not local.

Outputs: scores.parquet, scores.csv, summary.json, quality_filter.json.
Adjust cutoffs or STRICT and rebuild without redoing model inference.
The review cell can play rejected, suspect and accepted cached audio.

## Train a second V4.1 run

Copy the exact printed HF path ending in quality_filter.json into
QUALITY_FILTER_OVERRIDE in the V4.1 training notebook. Set a new RUN_NAME
(e.g. acoustic-v41-scratch-d-b32-neural-v1), INIT_VERSION=SCRATCH,
keep PROFILE=D, BATCH=32, same frozen guide and schedule. Do not resume
last.pt of the original run with a changed filter. The trainer records
the filter hash and refuses incompatible resume. Compare fixed validation
and free-text audio at equal steps. Training-only quarantine does not
increase the TTS inference parameter count.

## Validation status

Unit tests added for score order/invalid scores, strict classification,
complete scan coverage, cap and stale export invalidation. The notebook
runs them and a two-record neural smoke. They have not been executed
in this environment; actual DNSMOS/NISQA inference, CPU throughput,
HF upload/restore and dataset rejection counts must be validated on Kaggle.
