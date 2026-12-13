"""Standalone TTS: learned text/duration/prosody and direct Mel flow from scratch.

No Acoustic instance, old Mel decoder, or pretrained acoustic weights.
Only external frozen vocoder is required at waveform synthesis.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .model import Stack, Predictor, length_mask
from .text import PHONE_IDS
from .acoustic_flow_direct import DirectMelFlow
from .flow_energy import mel_energy_weights, sample_energy


def average(x,mask):
    mask=mask.to(x.dtype)
    return (x*mask).sum()/mask.sum().clamp_min(1.)


class FlowTTSScratch(nn.Module):
    def __init__(self,config,width=208,layers=8):
        super().__init__()
        c=self.config=config
        self.tokens=nn.Embedding(c.vocab_size,c.channels,padding_idx=0)
        self.stress=nn.Embedding(3,c.channels)
        self.voices=nn.Embedding(len(c.speakers),c.channels)
        self.encoder=Stack(c,c.encoder_layers)
        self.duration=Predictor(c,2)
        self.frame_voices=nn.Embedding(len(c.speakers),c.channels)
        self.frame_position=nn.Linear(3,c.channels)
        self.prosody_stack=Stack(c,c.prosody_layers)
        self.prosody_head=nn.Linear(c.channels,3)
        self.flow=DirectMelFlow(c,width,layers)
        phone=torch.zeros(c.vocab_size,dtype=torch.bool);phone[sorted(PHONE_IDS)]=True
        self.register_buffer('phone_tokens',phone,persistent=False)
        self.register_buffer('energy_weights',mel_energy_weights(c,'cpu'),persistent=False)
        # Safe text-only previews before duration learning. No imported weights.
        nn.init.normal_(self.duration.out.weight,std=.01)
        with torch.no_grad():
            self.duration.out.bias.copy_(torch.tensor([math.log1p(5.),0.]))
        nn.init.normal_(self.prosody_head.weight,std=.01)
        nn.init.zeros_(self.prosody_head.bias)

    def encode(self,tokens,stress,lengths,speakers):
        if tokens.shape!=stress.shape or tokens.ndim!=2 or tokens.shape[1]>self.config.max_tokens:
            raise ValueError('Invalid text inputs')
        mask=length_mask(lengths,tokens.shape[1])
        h=self.tokens(tokens)+self.stress(stress)+self.voices(speakers)[:,None]
        return self.encoder(h*mask[...,None],mask),mask

    def expand(self,h,durations,tm,speakers):
        if durations.shape!=tm.shape or (durations<0).any() or (durations[~tm]!=0).any():
            raise ValueError('Invalid durations')
        n=durations.sum(1)
        if (n<1).any() or (n>self.config.max_frames).any():
            raise ValueError('Invalid frame count; split long input')
        frame=torch.arange(int(n.max()),device=h.device)[None].expand(len(h),-1).contiguous()
        ends=durations.cumsum(1)
        idx=torch.searchsorted(ends,frame,right=True).clamp(max=durations.shape[1]-1)
        owned=durations.gather(1,idx).clamp_min(1)
        offset=frame-(ends.gather(1,idx)-durations.gather(1,idx))
        rel=(offset.to(h.dtype)+.5)/owned
        pos=torch.stack((rel,1-rel,torch.log1p(owned.to(h.dtype))/4),-1)
        mask=frame<n[:,None]
        frames=h.gather(1,idx[...,None].expand(-1,-1,h.shape[-1]))
        return (frames+self.frame_position(pos)+self.frame_voices(speakers)[:,None])*mask[...,None],mask,n

    def predict_durations(self,d,tm,tokens):
        lengths=torch.expm1(d[...,0].clamp(0,math.log1p(100))).round().long().clamp_min(1)
        present=self.phone_tokens[tokens] | (d[...,1]>0)
        return lengths*tm*present

    def prosody_condition(self,p,hard=False):
        pitch=p[...,0].clamp(math.log(self.config.f0_min/self.config.pitch_reference_hz),
                             math.log(self.config.f0_max/self.config.pitch_reference_hz))
        voice=(p[...,1]>0).to(p.dtype) if hard else p[...,1].sigmoid()
        return torch.stack((pitch,voice,p[...,2].clamp(-4.5,3.)),dim=-1)

    def conditioned(self,tokens,stress,lengths,speakers,durations=None):
        h,tm=self.encode(tokens,stress,lengths,speakers)
        d=self.duration(h,tm)
        if durations is None:durations=self.predict_durations(d,tm,tokens)
        frames,mask,n=self.expand(h,durations,tm,speakers)
        hidden=self.prosody_stack(frames,mask)
        p=self.prosody_head(hidden)*mask[...,None]
        return hidden,p,mask,n,d,tm

    def loss(self,batch,teacher=.5,energy_weight=.15,continuity_weight=.1,generator=None):
        if not 0<=teacher<=1 or min(energy_weight,continuity_weight)<0:raise ValueError('Invalid loss configuration')
        h,p,mask,n,d,tm=self.conditioned(batch['tokens'],batch['stress'],batch['token_lengths'],batch['speakers'],batch['durations'])
        assert torch.equal(n,batch['frame_lengths'])
        c=self.config; real=batch['prosody']
        pred=self.prosody_condition(p)
        choose=torch.rand(len(h),device=h.device,generator=generator)<teacher
        cond=torch.where(choose[:,None,None],real,pred)
        target=(batch['mel']-c.mel_mean)/c.mel_scale
        x0=self.flow.source(h,mask,generator)
        t=torch.rand(len(h),device=h.device,generator=generator)
        x=torch.lerp(x0,target*mask[...,None],t[:,None,None])
        v=self.flow(x,t,h,cond,mask)
        velocity=average((v-(target*mask[...,None]-x0)).square().mean(-1),mask)
        endpoint=x+(1-t[:,None,None])*v
        # Match actual target energy and changes, rather than arbitrarily flattening speech.
        en=lambda m: torch.logsumexp(m*c.mel_scale+c.mel_mean+self.energy_weights,-1)/c.mel_scale
        residual=en(endpoint)-en(target)
        mel_energy=average(residual.abs(),mask)
        adjacency=mask[:,1:]&mask[:,:-1]
        mel_cont=average(residual.diff(dim=1).abs(),adjacency)
        present=batch['durations']>0
        dur=average((d[...,0]-torch.log1p(batch['durations'].float())).square(),tm&present)
        pauses=tm&~self.phone_tokens[batch['tokens']]
        pause=average(F.binary_cross_entropy_with_logits(d[...,1],present.float(),reduction='none'),pauses)
        # Cumulative boundaries use soft pause occurrence during training.
        expected=torch.expm1(d[...,0].clamp(0.,math.log1p(100))).clamp_min(1.)
        expected=expected*torch.where(self.phone_tokens[batch['tokens']],torch.ones_like(expected),d[...,1].sigmoid())*tm
        boundary=average(((expected-batch['durations']).cumsum(1)/n[:,None]).abs(),tm)
        trust=batch['pitch_trusted']
        pitch=average((p[...,0]-real[...,0]).abs(),mask*(trust+.1*(1-trust)))
        voice=average(F.binary_cross_entropy_with_logits(p[...,1],real[...,1],reduction='none'),mask)
        energy=average((p[...,2]-real[...,2]).abs(),mask)
        energy_delta=average((p[...,2]-real[...,2]).diff(dim=1).abs(),adjacency)
        prosody=2*pitch+voice+energy+.2*energy_delta
        total=velocity+dur+pause+.5*boundary+prosody+energy_weight*mel_energy+continuity_weight*mel_cont
        return total,{'flow':velocity.detach(),'duration':dur.detach(),'prosody':prosody.detach(),
                      'mel_energy':mel_energy.detach(),'mel_continuity':mel_cont.detach()}

    @torch.no_grad()
    def synthesize_features(self,tokens,stress,lengths,speakers,steps=8,generator=None,durations=None,
                            tracking=0.,continuity=0.):
        h,p,mask,n,_,_=self.conditioned(tokens,stress,lengths,speakers,durations)
        cond=self.prosody_condition(p,hard=True)
        if tracking or continuity:
            x=sample_energy(self.flow,self.config,h,cond,mask,steps,generator,tracking,continuity)
        else:x=self.flow.sample(h,cond,mask,steps,generator)
        return x*self.config.mel_scale+self.config.mel_mean,cond[...,:2],n
