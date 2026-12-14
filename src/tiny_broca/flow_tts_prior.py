"""Learned conditional Mel prior + small residual Flow, jointly trained.

No legacy Acoustic Mel decoder; the optional warm start copies only the
standalone Scratch text/duration/prosody frontend.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .flow_tts_scratch import FlowTTSScratch,average
from .acoustic_flow import FlowBlock,MelFlow


class LearnedMelPrior(nn.Module):
    def __init__(self,config,width=192,layers=2):
        super().__init__()
        self.input=nn.Linear(config.channels+3,width)
        self.blocks=nn.ModuleList(FlowBlock(width,2**i) for i in range(layers))
        self.out=nn.Linear(width,config.n_mels)
    def forward(self,h,p,mask):
        valid=mask[...,None]
        y=self.input(torch.cat((h,p),-1))*valid
        for block in self.blocks:y=block(y,valid)
        return self.out(y)*valid


class FlowTTSPrior(FlowTTSScratch):
    """Text-conditioned learned prior anchors pronunciation and acoustic content."""
    def __init__(self,config,width=160,layers=6,prior_width=192,prior_layers=2,noise_std=.05):
        super().__init__(config,width,layers)
        self.prior=LearnedMelPrior(config,prior_width,prior_layers)
        self.flow=MelFlow(config,width,layers,noise_std)

    def initialize_frontend(self,state):
        """Copy learned Scratch frontend only, with strict key/shape checks."""
        expected={k for k in self.state_dict() if not k.startswith(('prior.','flow.'))}
        source={k:v for k,v in state.items() if not k.startswith('flow.')}
        if set(source)!=expected:raise ValueError('Scratch frontend does not match')
        missing,unexpected=self.load_state_dict(source,strict=False)
        if unexpected or set(missing)!={k for k in self.state_dict() if k.startswith(('prior.','flow.'))}:
            raise ValueError('Unexpected frontend load')

    def loss(self,batch,teacher=0.,energy_weight=.15,continuity_weight=.1,prior_weight=2.,generator=None):
        if not 0<=teacher<=1 or min(energy_weight,continuity_weight,prior_weight)<0:raise ValueError('Invalid loss')
        h,p,mask,n,d,tm=self.conditioned(batch['tokens'],batch['stress'],batch['token_lengths'],batch['speakers'],batch['durations'])
        assert torch.equal(n,batch['frame_lengths'])
        c=self.config;real=batch['prosody'];pred=self.prosody_condition(p)
        choose=torch.rand(len(h),device=h.device,generator=generator)<teacher
        cond=torch.where(choose[:,None,None],real,pred)
        target=(batch['mel']-c.mel_mean)/c.mel_scale
        mu=self.prior(h,cond,mask)
        adjacency=mask[:,1:]&mask[:,:-1]
        error=mu-target
        prior_l1=average(error.abs().mean(-1),mask)
        prior_dt=average(error.diff(dim=1).abs().mean(-1),adjacency)
        prior_df=average(error.diff(dim=2).abs().mean(-1),mask)
        prior_loss=prior_l1+.25*prior_dt+.15*prior_df
        # Detach conditional source so Flow cannot reduce its target by
        # moving the prior. Prior has explicit supervision in the same update.
        anchor=mu.detach()
        x0=self.flow.source(anchor,mask,generator)
        t=torch.rand(len(h),device=h.device,generator=generator)
        x=torch.lerp(x0,target*mask[...,None],t[:,None,None])
        v=self.flow(x,t,anchor,h,cond,mask)
        velocity=average((v-(target*mask[...,None]-x0)).square().mean(-1),mask)
        endpoint=x+(1-t[:,None,None])*v
        endpoint_err=endpoint-target
        endpoint_l1=average(endpoint_err.abs().mean(-1),mask)
        # Match spectral and temporal residuals rather than arbitrary smoothing.
        detail=average(endpoint_err.diff(dim=2).abs().mean(-1),mask)
        en=lambda m:torch.logsumexp(m*c.mel_scale+c.mel_mean+self.energy_weights,-1)/c.mel_scale
        residual=en(endpoint)-en(target)
        mel_energy=average(residual.abs(),mask)
        mel_cont=average(residual.diff(dim=1).abs(),adjacency)
        present=batch['durations']>0
        dur=average((d[...,0]-torch.log1p(batch['durations'].float())).square(),tm&present)
        pauses=tm&~self.phone_tokens[batch['tokens']]
        pause=average(F.binary_cross_entropy_with_logits(d[...,1],present.float(),reduction='none'),pauses)
        expected=torch.expm1(d[...,0].clamp(0.,math.log1p(100))).clamp_min(1.)
        expected=expected*torch.where(self.phone_tokens[batch['tokens']],torch.ones_like(expected),d[...,1].sigmoid())*tm
        boundary=average(((expected-batch['durations']).cumsum(1)/n[:,None]).abs(),tm)
        trust=batch['pitch_trusted']
        pitch=average((p[...,0]-real[...,0]).abs(),mask*(trust+.1*(1-trust)))
        voice=average(F.binary_cross_entropy_with_logits(p[...,1],real[...,1],reduction='none'),mask)
        energy=average((p[...,2]-real[...,2]).abs(),mask)
        energy_delta=average((p[...,2]-real[...,2]).diff(dim=1).abs(),adjacency)
        prosody=2*pitch+voice+energy+.2*energy_delta
        total=prior_weight*prior_loss+velocity+.25*endpoint_l1+.1*detail+dur+pause+.5*boundary+prosody+energy_weight*mel_energy+continuity_weight*mel_cont
        return total,dict(prior=prior_l1.detach(),flow=velocity.detach(),endpoint=endpoint_l1.detach(),duration=dur.detach(),
                          prosody=prosody.detach(),mel_energy=mel_energy.detach(),mel_continuity=mel_cont.detach())

    @torch.no_grad()
    def synthesize_features(self,tokens,stress,lengths,speakers,steps=8,generator=None,durations=None,prior_only=False):
        h,p,mask,n,_,_=self.conditioned(tokens,stress,lengths,speakers,durations)
        cond=self.prosody_condition(p,hard=True)
        mu=self.prior(h,cond,mask)
        x=mu if prior_only else self.flow.sample(mu,h,cond,mask,steps,generator)
        return x*self.config.mel_scale+self.config.mel_mean,cond[...,:2],n
