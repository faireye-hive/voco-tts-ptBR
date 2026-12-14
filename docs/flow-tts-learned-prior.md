# Learned prior + residual Flow TTS

This independent variant uses the standalone Scratch frontend and learns
a supervised conditional Mel prior and a low-noise residual Flow jointly.
It does not instantiate the legacy Acoustic or its Mel head. New priors
and residual Flow weights are initialized randomly, while the optional
warm start copies only Scratch text/duration/prosody weights. The source of
the Flow is prior + Gaussian noise (std 0.05). The prior's explicit loss
matches target Mel and temporal/frequency residuals; the residual Flow
uses a detached prior anchor to avoid minimizing its target by moving
the prior. The shared frontend and both heads remain trainable.

Default acoustic parameters: 3,596,325; frontend LR 5e-5; heads LR 3e-4.
The external frozen vocoder is unchanged.

The 229-utterance local CPU pilot reached 400 updates. On 8 aligned
evaluation samples, prior L1 was 1.03789 and final Flow L1 was 1.14649,
versus Direct Scratch L1 1.03851. Mean seed-to-seed Mel L1 was 0.35826
versus 1.02142 for Direct. These small-pilot samples may have been seen
during frontend training; this is not a generalization or listening
benchmark.

The Kaggle notebook uses the existing cache, quality and accent audits,
and only KEEP + pt_br. It initializes the frontend from the Scratch
91k checkpoint and trains the two new heads from zero, with their own
step counter and backup namespace. The vocoder stays frozen. No legacy
training recipes, source files or checkpoints are changed.
