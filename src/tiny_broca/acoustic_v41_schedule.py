"""Curriculum and batched spectral loss for Acoustic V4.1.
All step indices are zero-based, matching the optimizer loop.
"""
import torch
from .losses import magnitude


def teacher_probability(step, hold, ramp):
    if step < hold:
        return 1.
    if ramp == 0:
        return 0.
    return max(0.,1.-(step-hold+1)/ramp)


def audio_ramp_at(step,start,ramp):
    if step<start:
        return 0.
    return min(1.,(step-start+1)/ramp)


def active_threshold(step,start,threshold):
    return threshold if step>=start else None


def weighted_audio_terms(spectral,predicted,target,weights):
    """Same PowerSpectralLoss on equal-length crops, with per-sample weights.
    One batched vocoder and STFT call per resolution, no per-sample GPU loop.
    Divide by original batch size, not sum of weights, for equal-size DDP ranks.
    """
    if predicted.shape!=target.shape or predicted.ndim!=2 or weights.shape!=(len(predicted),):
        raise ValueError("Expected equal-length audio crops and one weight per sample")
    total=predicted.new_zeros((len(predicted),),dtype=torch.float32)
    for fft,hop in spectral.resolutions:
        window=getattr(spectral,f"window_{fft}")
        p,t=magnitude(predicted,fft,hop,window),magnitude(target,fft,hop,window)
        # Identical frame mask to SpectralLoss: discard center at sample length.
        valid=(torch.arange(p.shape[-1],device=p.device)*hop)<predicted.shape[-1]
        p,t=p[...,valid],t[...,valid]
        log=(p.clamp_min(1e-5).log()-t.clamp_min(1e-5).log()).abs().mean((1,2))
        convergence=((p-t).square().sum((1,2))+1e-9).sqrt()/t.square().sum((1,2)).sqrt().clamp_min(1.)
        total=total+log+convergence
    p,t=spectral.log_mel(predicted),spectral.log_mel(target)
    hop=spectral.mel[1]
    valid=(torch.arange(p.shape[-1],device=p.device)*hop)<predicted.shape[-1]
    mel=(p[...,valid]-t[...,valid]).abs().mean((1,2))
    w=weights.detach().float()
    return (total*w).mean()/len(spectral.resolutions),(mel*w).mean()
