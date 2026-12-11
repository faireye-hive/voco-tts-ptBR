# Voco Modular V3

The V1/V2 architectures and weights remain unchanged. V3 optimizes acoustic weights through a fixed differentiable vocoder. It is an experiment, not a demonstrated quality improvement.

## Protocol

- Use notebooks/kaggle_modular_8m_v3.ipynb in a separate session or after stopping previous training. Default source is V1 acoustic 100k; optionally select an archived V2 checkpoint. Default guide is V1 fine-tune vocoder 10k; the original 100k is an optional separate run.
- Run unit tests with `python -m unittest discover -s tests -p test_guided_audio_v3.py`. The Kaggle smoke uses eight steps, no uploads. Require successful optimizer updates and finite metrics before proceeding.
- Real training: 10k additional steps; 2 examples per GPU; LR 2e-5; 500-step warmup and audio-loss ramp. Audio STFT weight .25, reconstructed audio log-power-mel .5. Retain V2 acoustic losses (5/1/1/.25). Optional per-band gradient-magnitude matching is disabled by default to isolate the guided-loss intervention. This is not Mel-GVar or SSIM.
- The vocoder is eval/frozen, FP32, not under no_grad during training. It is not in the optimizer. Only the mel input carries audio-loss gradients, using detached predicted pitch/voicing. Duration is ground truth; direct supervised duration and prosody losses remain.
- Crop 128 frames with 32 context on both sides; compare central reconstructed wave with matching recorded crop. Excludes training examples shorter than 128 frames. No samplewise waveform L1, no new GAN or critic.
- Save last.pt and acoustic.pt every 1000, historical acoustic weights every 2000. New run/HF prefix; resume checks source hashes and loss recipe. Do not change recipe mid-run.
- Compare with the exact same vocoder, identical texts, RMS matched without clipping. Diagnostic uses 32 fixed validation examples with real durations, predicted prosody. Ratios are not a proxy for subjective quality. The validation set selection differs from the prior V2 diagnostic when short samples are excluded.
- If audio quality does not improve, compare original vs adjusted guide in separate runs or investigate source-filter architecture. No change to deployment inference model; use the guide vocoder paired with V3 acoustic.

Tests were authored but not run in the authoring environment. Validate in Kaggle before long runs.

## Audit revision

The notebook now defaults to `guided-v3-v1-audit` to avoid mixing training recipes. A fresh smoke executes the CPU unit tests and verifies that the audio objective alone has a finite, nonzero gradient with respect to the predicted mel on the first real batch. Step-zero validation provides a baseline with the same held-out examples. Nonfinite losses abort before DDP backward. A successful smoke must report actual optimizer updates, not only saved checkpoint files. The exact repository test suite and T4 training still require execution in Kaggle.

## Review 2

Use the new default run name `guided-v3-v1-review2`; old V3 recipes are not resumed. Every launch measures the weighted audio-gradient norm relative to the acoustic Mel gradient at the Mel tensor (before and after ramp). The ratio is a diagnostic, not a target or a parameter-gradient ratio. The guidance check also requires an actual change in the Mel head by the end of the launch. Validation now measures three deterministic crops per utterance (start, middle, end) and includes a real-Mel reference with the same predicted pitch, to estimate the gap attributable to Mel conditioning. This reference may change with predicted F0 and is not an absolute lower bound on loss. The notebook retries outstanding uploads at finalization and excludes practically silent samples from shared RMS normalization. Final upload success reflects API acknowledgement, not a remote byte-level checksum. CPU reduced reproduction of differentiable vocoder/STFT and optimizer update passed; full repository tests and GPU DDP remain unexecuted in the review environment.

## Training Guard revision

Default run name: `guided-v3-v1-guard`. Existing V1/V2/V3-review2 checkpoints are not overwritten. The changed trainer recipe requires a new run (or a separately selected weight initialization).

- Finite losses, including large losses, are never automatically rejected. Gradients are clipped to global norm 10. After DDP backward and unscale, all ranks vote on whether the norm is finite before any optimizer update. Invalid gradients cause no parameter/optimizer step, halve AMP scale and retry the same batch with the same RNG seed. Default: two retries after the initial attempt; the final retry uses an FP32 forward (the GradScaler still applies loss scaling when AMP is enabled). Exhausted batches are logged and counted as skipped. Three consecutive exhausted batches abort. Nonfinite forward losses and failed isolated guidance checks abort rather than reuse a pending DDP forward. Step numbers count consumed batches; update counts are separate. Retry/skip counters and rolling history survive resume.
- Each sample's **raw Mel MAE** is compared with the preceding 256 observations (minimum 64); threshold = max(2×median, median + 6×1.4826×MAD, 1e-6). Audio losses in these events are batch-level, not per-sample. Outliers are never automatically removed; each rank logs events separately. Notebook can listen to the original training recordings. Logs contain IDs/text, and BACKUP_HF uploads them to session-specific log paths; repeated local sessions may include earlier events. Use an appropriately private HF repo for private training data.
- Best STFT, reconstructed audio Mel, and weighted combined audio score are saved at step zero and every validation improvement. Exact step archives are retained even outside KEEP_EVERY. Best selection scores remain fixed; last.pt retains best metadata; notebook repairs aliases from exact archives and waits for those archives to be uploaded before publishing last.pt. Metric-best is not necessarily listening-best.
- Gradient ratio is measured on the first batch of every launch and every 500 steps. Automatic loss-weight changes are deliberately disabled: collect evidence before modifying objective weights. The V3 architecture and inference parameter count remain unchanged.
- Added regression tests for nonfinite gradients, clipping and robust thresholds. An isolated reproduction of safe_update ran successfully using PyTorch 2.10 CPU, two Gloo DDP processes, CPU GradScaler and injected infinity on only rank 1: both ranks rejected the bad update, scale 1024→512, retried successfully and ended with identical parameters. Full repository tests, CUDA/NCCL, fused AdamW and real speech quality have not been validated here. Run SMOKE=True first.
