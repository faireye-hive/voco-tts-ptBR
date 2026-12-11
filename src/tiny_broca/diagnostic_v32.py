"""Small controlled memorization experiments; no changes to production cache."""
import torch
from torch import nn
from torch.nn import functional as F
from .modular import Acoustic
from .train_modular_v3 import acoustic_loss, crop, local_contrast_loss
from .losses import generator_gan_loss


class RefinedAcoustic(Acoustic):
    """Zero-initialized residual: starts exactly at the pretrained acoustic output."""
    def __init__(self, c):
        super().__init__(c)
        self.refiner = nn.Sequential(nn.Conv1d(c.n_mels, 64, 5, padding=2),
            nn.GELU(), nn.Conv1d(64, 64, 5, padding=2), nn.GELU(),
            nn.Conv1d(64, c.n_mels, 3, padding=1))
        nn.init.zeros_(self.refiner[-1].weight)
        nn.init.zeros_(self.refiner[-1].bias)

    def refine(self, mel, mask):
        x=(mel-self.config.mel_mean)/self.config.mel_scale
        x=x*mask.unsqueeze(-1)
        correction=self.refiner(x.transpose(1,2)).transpose(1,2)
        return mel+correction*mask.unsqueeze(-1)*self.config.mel_scale

    def forward(self,batch,teacher_probability=1.):
        mel,p,d,fm,tm=super().forward(batch,teacher_probability)
        return self.refine(mel,fm),p,d,fm,tm

    @torch.no_grad()
    def synthesize_features(self,*args,**kwargs):
        mel,p,n=super().synthesize_features(*args,**kwargs)
        mask=torch.arange(mel.shape[1],device=mel.device)[None,:]<n[:,None]
        return self.refine(mel,mask),p,n


def objective(model,vocoder,spectral,batch,c,mode,critic=None,target_ratio=.5):
    # Batch size one: no padded audio enters the frozen discriminator.
    base,parts,mel,p,fm=acoustic_loss(model,batch,c,0.)
    if mode=="baseline":
        return base,{"base":float(base.detach()),"mel_mae":float(parts[0].detach()*c.mel_scale)}
    if mode not in ("adaptive","feature","residual"):
        raise ValueError("Unknown experiment mode")
    if mode=="feature" and critic is None:
        raise ValueError("Feature mode requires a trained frozen discriminator")
    frames=int(batch["frame_lengths"][0])
    size=min(128,frames)
    context=32
    start=int(torch.randint(frames-size+1,(1,),device=mel.device))
    # Use oracle pitch for the audio guidance to isolate the Mel error.
    pitch=batch["prosody"][0,:,:2].detach()
    m,pitch,real=crop(mel[0],pitch,batch["wave"][0],frames,start,size,context,c.hop)
    wave=vocoder(m[None].float(),pitch[None].float())[:,context*c.hop:(context+size)*c.hop]
    real=real[None].float()
    lengths=torch.tensor([real.shape[-1]],device=mel.device)
    stft,am=spectral(wave,real,lengths)
    audio=.25*stft+.5*am
    fm_loss=mel.new_zeros(())
    if mode=="feature":
        with torch.no_grad():
            real_features=critic(real)
        _,fm_loss=generator_gan_loss(real_features,critic(wave))
        audio=audio+fm_loss
    g,=torch.autograd.grad(audio,mel,retain_graph=True)
    ref,=torch.autograd.grad(base,mel,retain_graph=True)
    if not torch.isfinite(g).all() or not torch.isfinite(ref).all():
        raise FloatingPointError("Nonfinite guidance gradient")
    gn=g.norm().detach()
    rn=ref.norm().detach()
    # Instantaneous capped coefficient; detached, not learned. No claim of GradNorm.
    weight=(target_ratio*rn/gn.clamp_min(1e-12)).clamp(0.,1.)
    contrast=local_contrast_loss(mel,batch["mel"],fm,c.mel_scale)
    loss=base+weight*audio
    return loss,{"base":float(base.detach()),"mel_mae":float(parts[0].detach()*c.mel_scale),
                 "stft":float(stft.detach()),"audio_mel":float(am.detach()),
                 "feature":float(fm_loss.detach()),"contrast":float(contrast.detach()),
                 "audio_weight":float(weight),"ratio":float(gn/rn.clamp_min(1e-12)),
                 "weighted_ratio":float(weight*gn/rn.clamp_min(1e-12))}


@torch.no_grad()
def compare(model,vocoder,b,c):
    mel,p,_,_,_=model(b,0.)
    oracle=b["prosody"][...,:2]
    pred=model.hard_prosody(p)[...,:2]
    teacher_mel,*_=model(b,1.)
    m,q,n=model.synthesize_features(b["tokens"],b["stress"],b["token_lengths"],b["speakers"])
    return {"Original":b["wave"][0],"A_real":vocoder(b["mel"],oracle)[0],
            "B_pred_mel_real_pitch":vocoder(mel,oracle)[0],
            "C_pred_mel_pred_pitch":vocoder(mel,pred)[0],
            "D_full":vocoder(m,q,n)[0],
            "E_teacher_prosody":vocoder(teacher_mel,oracle)[0]},mel
