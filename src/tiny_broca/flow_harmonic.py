"""Optional, inference-only constraints on Flow Matching velocity.

Mel cannot encode exact harmonic phase or guarantee waveform F0. These
constraints preserve low-frequency spectral contrast from the pretrained prior
and reduce changes in the correction along voiced pitch trajectories.
The original Flow architecture/checkpoint remains unchanged.
"""
import torch
from .acoustic_v4_losses import mel_centers


def pitch_aligned_average(delta, prior, prosody, mask, freq, radius=2):
    """Align neighboring voiced Mel corrections to current F0 before averaging."""
    if radius < 1:
        return delta
    mask = mask.bool()
    voiced = mask & (prosody[...,1]>.5)
    f0 = prosody[...,0].float()
    n=delta.shape[1]
    indices=torch.arange(n,device=delta.device)
    total=delta*(radius+1)
    count=torch.full_like(delta[...,:1],radius+1.)
    for offset in range(-radius,radius+1):
        if offset==0:
            continue
        index=(indices+offset).clamp(0,n-1)
        diff=f0[:,index]-f0
        valid=voiced & voiced[:,index] & ((indices+offset)>=0) & ((indices+offset)<n) & (diff.abs()<.15)
        # All intermediate frames must remain voiced; never smooth across pauses.
        for j in range(1,abs(offset)):
            valid &= voiced[:,(indices+(j if offset>0 else -j)).clamp(0,n-1)]
        query=freq[None,None,:]*diff.exp()[...,None]
        right=torch.searchsorted(freq,query.contiguous()).clamp(1,len(freq)-1)
        left=right-1
        w=((query-freq[left])/(freq[right]-freq[left]).clamp_min(1e-6)).clamp(0,1)
        def warp(x):
            x=x[:,index]
            return torch.lerp(x.gather(-1,left),x.gather(-1,right),w)
        # Preserve phonetic transitions rather than smoothing across them.
        similar=(-(warp(prior)-prior).abs().mean(-1)/.3).exp()
        weight=(radius+1-abs(offset))*valid[...,None]*similar[...,None]
        total=total+weight*warp(delta)
        count=count+weight
    return total/count


def constrain_velocity(delta, prior, prosody, mask, freq, temporal=0., harmonic=0.):
    """Shape the correction, not the prior; unvoiced frames are unchanged."""
    if not 0<=temporal<=1 or not 0<=harmonic<=1:
        raise ValueError('Strengths must be in [0,1]')
    voiced=(mask & (prosody[...,1]>.5))[...,None]
    # Strongest protection near fundamental and low harmonics; gradually
    # release it above 3 kHz, so consonant and timbre details remain available.
    low=((3000.-freq)/2200.).clamp(0.,1.)[None,None,:]
    x=delta
    if temporal:
        mean=pitch_aligned_average(x,prior,prosody,mask,freq)
        x=torch.lerp(x,mean,temporal*low*voiced)
    if harmonic:
        # A broad correction envelope can alter timbre without moving the
        # fine low-band peaks of the prior as much. Never smooth the prior.
        for _ in range(3):
            left=torch.cat((x[...,:1],x[...,:-1]),-1)
            right=torch.cat((x[...,1:],x[...,-1:]),-1)
            x=torch.lerp(x,(left+2*x+right)/4,(harmonic/3)*low*voiced)
    return x*mask[...,None]


@torch.no_grad()
def sample_harmonic(flow, config, prior, hidden, prosody, mask, steps=8,
                    generator=None, temporal=0., harmonic=0.):
    """Midpoint ODE with pitch-aware velocity constraints at both stages."""
    if steps<1:
        raise ValueError('steps must be positive')
    if temporal==0 and harmonic==0:
        return flow.sample(prior,hidden,prosody,mask,steps,generator)
    freq=mel_centers(config,prior.device)
    if not bool((freq[1:]>freq[:-1]).all()):
        raise ValueError('Mel bin centers must be strictly increasing')
    def constraint(v):
        return constrain_velocity(v,prior,prosody,mask,freq,temporal,harmonic)
    source=flow.source(prior,mask,generator)
    x=prior+constraint(source-prior)
    dt=1./steps
    for i in range(steps):
        t=x.new_full((len(x),),i*dt)
        k1=constraint(flow(x,t,prior,hidden,prosody,mask))
        k2=constraint(flow(x+.5*dt*k1,t+.5*dt,prior,hidden,prosody,mask))
        x=(x+dt*k2)*mask[...,None]
    return x
