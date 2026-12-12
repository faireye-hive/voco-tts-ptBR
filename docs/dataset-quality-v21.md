# Dataset Quality V2.1

Standalone notebook: notebooks/kaggle_dataset_quality_v21.ipynb.
Acoustic V4.1 and original V2 scanner are unchanged.

## Migration

The default source is the existing user's HF folder:
quality-neural-v2/1956a02de8726eb2/dnsmos-v2-cpu/snapshots.

Stop the V2 run normally, confirm last uploaded shards, then open V2.1.
The notebook pins a HF commit revision, validates both old snapshot identities,
cache and feature manifest hashes, scanner version, all IDs, text, frame
counts, and presence of finite neural scores. It imports already scored
records unchanged, reassigns them to the new shard layout, and processes
only missing IDs. It never writes to the old remote folder.

New HF prefix: quality-neural-v21/{CACHE_ID}/{SCAN_NAME}.
Migration metadata contains the source revision and source snapshot hashes.
Resume with the same backend, batch, threads, versions and SCAN_NAME.
A changed configuration requires a new SCAN_NAME; the default migration
source is V2, not an already partially completed V2.1 run.

## Acceleration

Select BACKEND in the first code cell before installation:
- cpu: default. Up to four CPU workers, eight audio files per batch.
  CPU core affinity sets an initial thread count; actual speed depends on
  CPU quotas and BLAS/ONNX threading.
- cuda-nisqa: one worker per visible GPU, sixteen files per batch,
  NISQA on GPU and DNSMOS on CPU. Recommended first GPU experiment.
- cuda-both: adds ONNX CUDA provider for DNSMOS, requires matching runtime,
  CUDA and cuDNN. The scanner refuses missing CUDA provider.

DNSMOS uses the same reference resampling, repeat/window rules, P.808
features and polynomial calibration from TorchMetrics 1.7.4. The ONNX
model is called on up to sixteen windows when its input allows dynamic
batch size; fixed batch=1 falls back to individual forwards.
NISQA extracts features per recording at its true duration, packs only
valid windows, batches the CNN and attention model, and masks padding.
FP32 only; no AMP/TF32. CPU preprocessing remains and may bottleneck.
The NISQA weights retain their original non-commercial terms.

The initial benchmark uses actual legacy recordings across duration
quantiles and worst/best MOS, compares nine metrics against individual
reference inference and saved scores, and aborts if any absolute score
deviation exceeds .03 or a classification differs with either default
strict setting. The benchmark prints reference and optimized seconds
and speedup. This is a limited empirical check, not mathematical proof
that all scores will be identical. Remote model bytes used by legacy V2
were not independently pinned, so parity can fail if upstream weights
or backend versions differ.

Per-shard logs report audio/s and estimated remaining minutes.
Atomic snapshots are updated after roughly 50+ records, depending on
batch size, and backed up to HF. Only one session may write to a given
V2.1 namespace. In the event of interruption, up to one snapshot
interval of unsaved computation may be repeated.

After completion, original V2 filter builder produces CSV, Parquet,
summary and quality_filter.json without rescoring. The default V2.1
notebook uses STRICT=False, following the earlier preliminary data
review. Calibrate against full scores and listening; no files are deleted.

## Verification

The two original HF shard files and headers were inspected; both report
M1, same manifest/cache identity, two shards, NISQA enabled and TorchMetrics
1.7.4. No remote snapshot was changed. Tests for fixed/dynamic ONNX batch
dispatch and migration/resume are included and run before benchmark.
No actual V2.1 inference, CUDA provider initialization, speedup benchmark
or end-to-end Kaggle run has been executed here. If the gate fails or the
benchmark is slower, keep the original scanner or try a new configuration.
