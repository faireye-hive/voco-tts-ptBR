"""Direct text-conditioned rectified flow; no predicted Mel prior."""
import math
import torch
from torch import nn
from .modular import Acoustic
from .acoustic_flow import FlowBlock


class DirectMelFlow(nn.Module):
    """Generate normalized log-Mel from Gaussian noise, conditioned on text/prosody."""
    def __init__(self, config, width=208, layers=8):
        super().__init__()
        if min(width,layers)<1:
            raise ValueError('Invalid decoder size')
        self.n_mels=config.n_mels
        self.input=nn.Linear(config.n_mels+config.channels+3,width)
        self.time=nn.Sequential(nn.Linear(16,width),nn.SiLU(),nn.Linear(width,width))
        self.blocks=nn.ModuleList(FlowBlock(width,2**(i%4)) for i in range(layers))
        self.out=nn.Linear(width,config.n_mels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x,t,hidden,prosody,mask):
        valid=mask[...,None]
        a=t[:,None]*(2*math.pi*torch.arange(1,9,device=x.device,dtype=x.dtype))
        temb=self.time(torch.cat((a.sin(),a.cos()),-1))
        h=(self.input(torch.cat((x,hidden,prosody),-1))+temb[:,None])*valid
        for block in self.blocks:
            h=block(h,valid)
        # A skip term removes part of the Gaussian state; the learned network
        # predicts the remaining velocity. No Mel is obtained from the old decoder.
        return (self.out(h)-x)*valid

    def source(self,hidden,mask,generator=None):
        return torch.randn((*hidden.shape[:2],self.n_mels),device=hidden.device,dtype=hidden.dtype,
                           generator=generator)*mask[...,None]

    def loss(self,target,hidden,prosody,mask,generator=None):
        x0=self.source(hidden,mask,generator)
        t=torch.rand(len(target),device=target.device,generator=generator)
        target=target*mask[...,None]
        x=torch.lerp(x0,target,t[:,None,None])
        v=self(x,t,hidden,prosody,mask)
        err=(v-(target-x0)).square().mean(-1)
        return ((err*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()

    @torch.no_grad()
    def sample(self,hidden,prosody,mask,steps=8,generator=None):
        if steps<1: raise ValueError('steps must be positive')
        x=self.source(hidden,mask,generator)
        dt=1./steps
        for i in range(steps):
            t=x.new_full((len(x),),i*dt)
            v=self(x,t,hidden,prosody,mask)
            v_mid=self(x+.5*dt*v,t+.5*dt,hidden,prosody,mask)
            x=(x+dt*v_mid)*mask[...,None]
        return x


class AcousticFlowDirect(nn.Module):
    """Reuse encoder/duration/prosody weights, permanently remove legacy Mel decoder.

    The passed Acoustic is consumed as a frontend (the caller must not reuse
    it as a baseline). The original checkpoint file is not changed.
    """
    def __init__(self,acoustic,width=208,layers=8):
        super().__init__()
        self.config=acoustic.config
        for name in ('acoustic_stack','mel_head','prosody_projection'):
            delattr(acoustic,name)
        self.frontend=acoustic.requires_grad_(False).eval()
        self.flow=DirectMelFlow(self.config,width,layers)

    def train(self,mode=True):
        super().train(mode)
        self.frontend.eval()
        return self

    @torch.no_grad()
    def conditioning(self,tokens,stress,lengths,speakers,durations=None):
        a=self.frontend
        h,tm=a.encode(tokens,stress,lengths,speakers)
        if durations is None:
            durations=a.predict_durations(h,tm,tokens)
        frames,mask,n=a.expand(h,durations,tm,speakers)
        h,p=a.predict_prosody(frames,mask)
        p=a.hard_prosody(p.float())
        return h,p,mask,n

    def training_loss(self,batch):
        h,p,mask,_=self.conditioning(batch['tokens'],batch['stress'],batch['token_lengths'],batch['speakers'],batch['durations'])
        return self.flow.loss((batch['mel']-self.config.mel_mean)/self.config.mel_scale,h,p,mask)

    @torch.no_grad()
    def synthesize_features(self,tokens,stress,lengths,speakers,steps=8,generator=None,durations=None):
        h,p,mask,n=self.conditioning(tokens,stress,lengths,speakers,durations)
        x=self.flow.sample(h,p,mask,steps,generator)
        return x*self.config.mel_scale+self.config.mel_mean,p[...,:2],n
