"""Optional energy guidance for Direct Mel Flow, without a legacy Mel decoder.

This operates on estimated log-Mel endpoints inside the ODE. A single
per-frame log-power offset preserves Mel spectral ratios (not necessarily
waveform phase or exact loudness). Target dynamics come from predicted RMS.
"""
import math
import torch
from torch.nn import functional as F
from .losses import mel_filterbank


def mel_energy_weights(config,device):
    # Undo Slaney area normalization approximately: the triangle widths
    # weight Mel band power toward its contribution to total STFT power.
    fb=mel_filterbank(config.sample_rate,config.n_fft,config.n_mels).to(device)
    return -fb.amax(1).clamp_min(1e-8).log()


def smooth_masked(x,mask,radius):
    if radius<1:return x*mask
    k=2*radius+1
    valid=mask.to(x.dtype)
    numerator=F.avg_pool1d((x*valid).unsqueeze(1),k,stride=1,padding=radius).squeeze(1)
    denominator=F.avg_pool1d(valid.unsqueeze(1),k,stride=1,padding=radius).squeeze(1)
    return numerator/denominator.clamp_min(1e-8)*valid


def energy_correction(endpoint,prosody,mask,config,log_weights,tracking=.3,
                      continuity=.7,max_db=4.,radius=4,quiet_db=0.):
    """Log-Mel correction in normalized units, constant over frequency bins.

    Align broad relative power to the predicted log RMS curve; remove fast
    residual deviations from that curve. Quiet frames cannot be boosted.
    """
    if not 0<=tracking<=1 or not 0<=continuity<=1 or min(max_db,quiet_db)<0:
        raise ValueError('Invalid energy guidance values')
    target=2*(prosody[...,2]*config.energy_scale+config.energy_mean)
    power=torch.logsumexp(endpoint*config.mel_scale+config.mel_mean+log_weights,-1)
    peak=target.masked_fill(~mask,-float('inf')).amax(1,keepdim=True)
    active=mask & (target>peak-20*math.log(10)/10)
    # Offset estimated on active frames only: preserve overall level and
    # accommodate scale differences between the Mel power proxy and RMS.
    residual=power-target
    offset=(residual*active).sum(1,keepdim=True)/active.sum(1,keepdim=True).clamp_min(1)
    centered=(residual-offset)*mask
    slow=smooth_masked(centered,mask,radius)
    fast=centered-slow
    correction=-tracking*slow-continuity*fast
    correction=torch.where(active,correction,correction.clamp(max=0))
    # Soft attenuation only in very quiet, unvoiced frames; avoid cutting consonants
    # solely because they are unvoiced. This is a power offset, not a low-pass filter.
    if quiet_db:
        gap_db=(peak-target)*10/math.log(10)
        gate=((gap_db-18.)/12.).clamp(0.,1.)*(prosody[...,1]<.5)*mask
        gate=smooth_masked(gate,mask,2)*gate
        correction=correction-quiet_db*math.log(10)/10*gate
    limit=max_db*math.log(10)/10
    return (correction.clamp(-limit,limit)*mask/config.mel_scale)[...,None]


@torch.no_grad()
def sample_energy(flow,config,hidden,prosody,mask,steps=8,generator=None,
                  tracking=.3,continuity=.7,max_db=4.,radius=4,quiet_db=0.):
    if steps<1:raise ValueError('steps must be positive')
    if tracking==0 and continuity==0 and quiet_db==0:
        return flow.sample(hidden,prosody,mask,steps,generator)
    weights=mel_energy_weights(config,hidden.device)
    x=flow.source(hidden,mask,generator)
    dt=1./steps
    def field(state,t):
        v=flow(state,t,hidden,prosody,mask)
        remaining=(1-t)[:,None,None]
        endpoint=state+remaining*v
        delta=energy_correction(endpoint,prosody,mask,config,weights,tracking,continuity,max_db,radius,quiet_db)
        # Early flow endpoint estimates are noisy; later guidance is stronger.
        ramp=((t-.15)/.55).clamp(0.,1.)[:,None,None]
        return (v+ramp*delta/remaining.clamp_min(.25))*mask[...,None]
    for i in range(steps):
        t=x.new_full((len(x),),i*dt)
        k1=field(x,t)
        k2=field(x+.5*dt*k1,t+.5*dt)
        x=(x+dt*k2)*mask[...,None]
    return x
