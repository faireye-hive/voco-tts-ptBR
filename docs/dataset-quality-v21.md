# Dataset Quality V2.1

Standalone notebook: `notebooks/kaggle_dataset_quality_v21.ipynb`.
Acoustic V4.1 and original V2 scanner are unchanged.

## Migration

The source is pinned to HF revision
`95d2eec699a5acac306f621fdb30834f23c6898b` in the existing folder:
`quality-neural-v2/1956a02de8726eb2/dnsmos-v2-cpu/snapshots`.
The two shard SHA-256 values are checked after download:

- `shard-000.json`: `61e14484ce4cba70792e340916dc39dba92c04ea232994bb24db88157e779e6e`
- `shard-001.json`: `b3c29675f406df424f3e34f0ee8de779e29dde3fc84b81478c048d101cc3d694`

Stop the V2 run normally, confirm last uploaded shards, then open V2.1.
The notebook validates both old snapshot identities, cache and feature
manifest hashes, scanner version, all IDs, text, frame counts, and presence
of finite neural scores. Resumed V2.1 snapshots get the same row, shard
assignment, score-finiteness and duplicate-ID checks before their records are
trusted. It imports already scored records unchanged, reassigns them to the
new shard layout, and processes only missing IDs. It never writes to the old
remote folder.

New HF prefix: `quality-neural-v21/{CACHE_ID}/{SCAN_NAME}`. Migration metadata
contains the source revision and source snapshot hashes. Resume with the same
backend, batch, threads, versions and `SCAN_NAME`. A changed configuration
requires a new `SCAN_NAME`; the migration source is V2, not an already
partially completed V2.1 run.

## Acceleration

Select `BACKEND` in the first code cell before installation:

- `cpu`: default. Up to four CPU workers, eight audio files per batch. CPU
  core affinity sets an initial thread count; actual speed depends on CPU
  quotas and BLAS/ONNX threading.
- `cuda-nisqa`: one worker per visible GPU, sixteen files per batch, NISQA on
  GPU and DNSMOS on CPU. Recommended first GPU experiment.
- `cuda-both`: adds ONNX CUDA provider for DNSMOS, requiring compatible
  runtime, CUDA and cuDNN. The scanner records available and active ONNX
  providers plus provider device options; it stops if either DNSMOS session
  did not activate CUDA. It never silently falls back to CPU. Select
  `cuda-nisqa` for the explicit CPU DNSMOS path.

DNSMOS uses the same reference resampling, repeat/window rules, P.808
features and polynomial calibration from TorchMetrics 1.7.4. ONNX supports
dynamic batches and any fixed batch size; the final incomplete fixed batch is
filled by repeating its last window, then extra outputs are discarded.
NISQA extracts features per recording at its true duration, packs only valid
windows, batches the CNN and attention model, and masks padding. FP32 only;
no AMP/TF32. CPU preprocessing remains and may bottleneck. The NISQA weights
retain their original non-commercial terms.

The initial benchmark uses actual legacy recordings across duration
quantiles and worst/best MOS, compares nine metrics against individual
reference inference and saved scores, and aborts if any absolute score
deviation exceeds .03 or a classification differs with either default
strict setting. The benchmark prints reference and optimized seconds,
speedup, Torch CUDA version, ONNX Runtime version and active providers. This
is a limited empirical check, not mathematical proof that all scores will be
identical. Remote model bytes used by legacy V2 are not independently pinned,
so parity can fail if upstream weights or backend versions differ.

Per-shard logs report audio/s and estimated remaining minutes. Atomic
snapshots are updated after roughly 50+ records, depending on batch size,
and backed up to HF. Only one session may write to a given V2.1 namespace.
In the event of interruption, up to one snapshot interval of unsaved
computation may be repeated.

After completion, the original V2 filter builder produces CSV, Parquet,
summary and `quality_filter.json` without rescoring. The default V2.1
notebook uses `STRICT=False`, following the earlier preliminary data review.
Calibrate against full scores and listening; no files are deleted.

## Verification

The two original HF shards are present at the pinned revision; their IDs and
SHA-256 values match the source hashes in existing HF migration metadata and
are checked by the notebook. HF also contains an earlier `cuda-nisqa`
benchmark report: 34 samples, 1.208x speedup, no classification flips, and
maximum per-metric deviations below 0.000003 against reference and legacy
scores. That is evidence from a previous run, not a test performed by this
revision. The existing run has migration metadata but no V2.1 shard snapshots,
so the notebook uses a new `-r2` namespace and imports the completed V2
scores.

Local verification on this revision: four unit tests passed with one CPU
thread, covering NISQA attention pooling and padding masks, dynamic and fixed
ONNX batches (including fixed batch 2), snapshot validation, and migration
resume. No cache or audio was loaded. This machine has no CUDA device and has
only CPU ONNX Runtime; it lacks TorchMetrics and librosa, so no model
inference, parity benchmark, or CUDA provider initialization was run here.
Run the notebook benchmark on Kaggle before launching workers. If
`cuda-both` cannot activate CUDA for both ONNX sessions, use `cuda-nisqa` or
CPU; do not treat a provider warning as a successful GPU run.

## CUDA memory recovery

The Kaggle `cuda-both` benchmark reported an ONNX convolution allocation
failure requesting 794726400 bytes. CUDA DNSMOS now evaluates one window
at a time, while NISQA retains its configured utterance batch. CPU DNSMOS
retains sixteen windows. This reduces CUDA workspace pressure; actual T4
execution still requires the parity benchmark. No model or cache reinstall
is necessary if the CUDA runtime is already installed.
