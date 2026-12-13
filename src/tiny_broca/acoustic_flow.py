"""Conditional rectified flow decoder for Mel; keeps legacy Acoustic intact."""
import math
import torch
from torch import nn
from .modular import Acoustic


class FlowBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 5, padding=2*dilation,
                              dilation=dilation, groups=width)
        self.mix = nn.Sequential(nn.Linear(width, 2*width), nn.SiLU(),
                                 nn.Linear(2*width, width))

    def forward(self, x, mask):
        y = self.norm(x) * mask
        y = self.conv(y.transpose(1, 2)).transpose(1, 2) * mask
        return (x + self.mix(y)) * mask


class MelFlow(nn.Module):
    """Predict velocity along x(t)=(1-t)*source+t*target in normalized Mel space.

    Source is the pretrained Mel prior plus Gaussian noise, conditional on
    the same frame-level hidden states and prosody used by the legacy decoder.
    This is a stochastic ODE decoder, not a single-pass residual Postnet.
    """
    def __init__(self, config, width=128, layers=6, noise_std=.3):
        super().__init__()
        if width < 1 or layers < 1 or noise_std <= 0:
            raise ValueError("Invalid flow size/noise")
        self.noise_std = noise_std
        self.input = nn.Linear(2*config.n_mels+config.channels+3, width)
        self.time = nn.Sequential(nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(FlowBlock(width, 2**(i%4)) for i in range(layers))
        self.out = nn.Linear(width, config.n_mels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, prior, hidden, prosody, mask):
        mask = mask[..., None]
        angles = t[:,None] * (2*math.pi*torch.arange(1,9,device=x.device))
        temb = self.time(torch.cat((angles.sin(),angles.cos()),dim=-1))
        h = (self.input(torch.cat((x,prior,hidden,prosody),-1))+temb[:,None])*mask
        for block in self.blocks:
            h = block(h,mask)
        return self.out(h)*mask

    def source(self, prior, mask, generator=None):
        noise = torch.randn(prior.shape, device=prior.device, dtype=prior.dtype, generator=generator)
        return (prior+self.noise_std*noise)*mask[...,None]

    def loss(self, target, prior, hidden, prosody, mask, generator=None):
        x0 = self.source(prior,mask,generator)
        t = torch.rand((len(target),),device=target.device,generator=generator)
        target = target*mask[...,None]
        xt = torch.lerp(x0,target,t[:,None,None])
        pred = self(xt,t,prior,hidden,prosody,mask)
        err = (pred-(target-x0)).square().mean(-1)
        return ((err*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()

    @torch.no_grad()
    def sample(self, prior, hidden, prosody, mask, steps=8, generator=None):
        if steps < 1:
            raise ValueError("steps must be positive")
        x = self.source(prior,mask,generator)
        dt = 1./steps
        for i in range(steps):
            t = x.new_full((len(x),), i*dt)
            k1 = self(x,t,prior,hidden,prosody,mask)
            k2 = self(x+.5*dt*k1,t+.5*dt,prior,hidden,prosody,mask)
            x = (x+dt*k2)*mask[...,None]
        return x


class AcousticFlow(nn.Module):
    """Warm-start the entire prior; freeze it for an isolated first experiment."""
    def __init__(self, config, width=128, layers=6, noise_std=.3):
        super().__init__()
        self.config = config
        self.prior = Acoustic(config).requires_grad_(False).eval()
        self.flow = MelFlow(config,width,layers,noise_std)

    def train(self, mode=True):
        super().train(mode)
        self.prior.eval()
        return self

    @torch.no_grad()
    def conditioning(self, tokens, stress, lengths, speakers, durations=None, real_prosody=None):
        a = self.prior
        h, tm = a.encode(tokens,stress,lengths,speakers)
        if durations is None:
            durations = a.predict_durations(h,tm,tokens)
        frames, mask, n = a.expand(h,durations,tm,speakers)
        h, pred = a.predict_prosody(frames,mask)
        p = a.hard_prosody(pred.float()) if real_prosody is None else real_prosody
        dec = a.decode(h,p.to(h.dtype),mask)
        prior = a.mel_head(dec).float()*mask[...,None]
        return prior,h,p.float(),mask,n

    def training_loss(self, batch):
        c = self.config
        prior,h,p,mask,_ = self.conditioning(batch['tokens'],batch['stress'],batch['token_lengths'],
                batch['speakers'],batch['durations'])
        target = (batch['mel'].float()-c.mel_mean)/c.mel_scale
        return self.flow.loss(target,prior,h,p,mask)

    @torch.no_grad()
    def synthesize_features(self,tokens,stress,lengths,speakers,steps=8,generator=None,
                            durations=None,real_prosody=None):
        prior,h,p,mask,n = self.conditioning(tokens,stress,lengths,speakers,durations,real_prosody)
        result = self.flow.sample(prior,h,p,mask,steps,generator)
        return result*self.config.mel_scale+self.config.mel_mean,p[...,:2],n
