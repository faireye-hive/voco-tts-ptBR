"""Training-only Acoustic V4 losses. No inference parameters or new features."""
import math
import torch
from .losses import mel_filterbank


def mel_centers(c, device=None):
    fb=mel_filterbank(c.sample_rate,c.n_fft,c.n_mels).to(device)
    return torch.fft.rfftfreq(c.n_fft,1/c.sample_rate,device=device)[fb.argmax(1)]


def band_weights(freq, boost=1.):
    # The original 3/3/2/1/1 proposal at boost=3.
    w=torch.where(freq<2000,boost,torch.where(freq<4000,(1+boost)/2,1.))
    return w/w.mean()


def frame_mean(x, mask):
    """Per-utterance masked mean over time; x [B,T], mask [B,T]."""
    mask=mask.to(x.dtype)
    return (x*mask).sum(1)/mask.sum(1).clamp_min(1)


def weighted_mel_terms(mel,target,mask,scale,freq,boost):
    # Keep the original V3 reduction over valid frames. Normalize each set of
    # channel weights, including adjacent-bin derivative weights.
    e=(mel.float()-target.float())/scale
    mask=mask.bool()
    w=band_weights(freq,boost).to(e)
    wf=(w[:-1]+w[1:])/2
    wf=wf/wf.mean()
    def term(x,m,weights):
        v=(x.abs()*weights).mean(-1)
        return (v*m).sum()/m.sum().clamp_min(1)
    return torch.stack((
        term(e,mask,w),
        term(e.diff(dim=1),mask[:,1:]&mask[:,:-1],w),
        term(e.diff(dim=-1),mask,wf),
        term(e.diff(n=2,dim=1),mask[:,2:]&mask[:,1:-1]&mask[:,:-2],w),
    ))


def lowband_terms(mel,target,mask,scale,freq):
    """Per-utterance low-band energy, centered shape and local contrast errors.
    Input is natural-log power Mel. Match the target, not arbitrary roughness.
    """
    p,t=mel.float(),target.float()
    mask=mask.bool()
    energies,shapes=[],[]
    for lo,hi in ((0,500),(500,1000),(1000,2000),(2000,4000)):
        band=(freq>=lo)&(freq<hi)
        if not bool(band.any()):
            continue
        x,y=p[...,band],t[...,band]
        a,b=x.logsumexp(-1),y.logsumexp(-1)
        energies.append(frame_mean((a-b).abs()/scale,mask))
        shapes.append(frame_mean(((x-a[...,None])-(y-b[...,None])).abs().mean(-1)/scale,mask))
    if not energies:
        raise ValueError("No Mel bands below 4 kHz")
    p,t=p[...,freq<4000],t[...,freq<4000]
    if p.shape[-1]<2:
        raise ValueError("Need at least two low-frequency Mel bins")
    f=frame_mean((p.diff(dim=-1).abs()-t.diff(dim=-1).abs()).abs().mean(-1)/scale,mask)
    tm=mask[:,1:]&mask[:,:-1]
    d=frame_mean((p.diff(dim=1).abs()-t.diff(dim=1).abs()).abs().mean(-1)/scale,tm)
    return torch.stack((torch.stack(energies).mean(0),torch.stack(shapes).mean(0),.5*(f+d)),1)


def prosody_terms(pred,target,mask,trust):
    """Match target F0 velocity/acceleration only on trusted voiced runs.
    Voicing uses probabilities (not a nondifferentiable threshold).
    """
    p,t=pred.float(),target.float()
    mask=mask.bool()
    trusted=mask&(trust>=.5)&(t[...,1]>.5)
    e=p[...,0]-t[...,0]
    v1=trusted[:,1:]&trusted[:,:-1]
    v2=trusted[:,2:]&trusted[:,1:-1]&trusted[:,:-2]
    delta=frame_mean(e.diff(dim=1).abs(),v1)
    accel=frame_mean(e.diff(n=2,dim=1).abs(),v2)
    voice_error=p[...,1].sigmoid()-t[...,1]
    vm=mask[:,1:]&mask[:,:-1]
    voice=frame_mean(voice_error.diff(dim=1).abs(),vm)
    energy=frame_mean((p[...,2]-t[...,2]).diff(dim=1).abs(),vm)
    return torch.stack((delta,accel,voice,energy),1)


def sample_weights(mae,threshold,floor):
    """Bounded downweighting, never automatic deletion from high MAE alone."""
    if threshold is None or floor==1.:
        return torch.ones_like(mae)
    return (threshold/mae.detach().clamp_min(1e-8)).clamp(min=floor,max=1.)


def extra_terms(mel,p,batch,mask,c,freq):
    return torch.cat((lowband_terms(mel,batch["mel"],mask,c.mel_scale,freq),
                      prosody_terms(p,batch["prosody"],mask,batch["pitch_trusted"])),1)


@torch.no_grad()
def update_ema(ema,model,decay,updates):
    d=min(decay,(1+updates)/(10+updates))
    for e,p in zip(ema.parameters(),model.parameters()):
        e.mul_(d).add_(p.detach(),alpha=1-d)
    # Copy buffers, e.g. fixed masks.
    for e,p in zip(ema.buffers(),model.buffers()):
        e.copy_(p)
