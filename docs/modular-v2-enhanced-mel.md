# Modular V2: Enhanced Mel Loss

V1 remains unchanged. V2 uses the same 8,111,383 inference parameters, cached 24 kHz mel/F0 and annotations. The model format is unchanged; the training recipe is new.

## Motivation

On one aligned validation utterance, predicted vs real mean absolute temporal differences were 0.3899 vs 0.5644; adjacent mel-band differences 0.4647 vs 0.7021; second temporal differences 0.2355 vs 0.5953. These are evidence of over-smoothing on that example, not universal targets or proof of the waveform artifact mechanism.

## Experimental protocol

1. Complete V1 fine-tune and save listening references.
2. Use notebooks/kaggle_modular_8m_v2.ipynb; separate clone, run directory and HF prefix.
3. Smoke test two steps, then set SMOKE=False, STAGE=acoustic. Initialize weights from V1 acoustic 100000, new optimizer, predicted prosody only.
4. Train 20000 additional steps, LR 5e-5, 4 examples per GPU. Initial weights 5/1/1/.25 for L1, temporal, frequency and second temporal derivative matching. All differences are against target, not a smoothing penalty; padding excluded.
5. Save full latest optimizer state every 1000, immutable inference snapshots every 5000. STOP_AT can end a run early without changing the LR schedule. Never reuse a run name for a changed recipe.
6. Use fixed 32-utterance diagnostic and identical text/vocoder for acoustic A/B. Compare V1 fine-tuned end-to-end separately. Assess metallic artifacts by listening; ratios near one alone do not imply good speech.
7. For matched compute control, start another run with all three delta weights zero and same L1/seed/schedule. Compare both 20k continuations. Only if promising, fine-tune the original vocoder against V2 acoustic, 10k steps.
8. Consider structural/gradient variance losses only after evaluating this experiment; not implemented here.

## Verification

Run `python -m unittest discover -s tests -p test_enhanced_mel_v2.py` from the repo after installing its dependencies. Smoke and full DDP runs must be verified on actual Kaggle T4 x2. No claim of improved quality until listening tests. Historical weights do not include optimizers. V1 commits are not rewritten.
