import copy
import unittest
from types import SimpleNamespace
import torch
from tiny_broca.modular import MelVocoder
from tiny_broca.acoustic_v4_losses import (
    mel_centers, band_weights, weighted_mel_terms, lowband_terms,
    prosody_terms, sample_weights, update_ema,
)
from tiny_broca.train_modular_v4 import enhanced_mel_loss, guided_audio_loss, PowerSpectralLoss


class AcousticV4Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.c=SimpleNamespace(sample_rate=24000,n_fft=1024,n_mels=80,hop=256,mel_mean=-7.,mel_scale=5.)
        self.freq=mel_centers(self.c)

    def test_normalized_weights_and_control(self):
        w=band_weights(self.freq,3.)
        torch.testing.assert_close(w.mean(),torch.tensor(1.))
        self.assertGreater(float(w[self.freq<2000].mean()),float(w[self.freq>=4000].mean()))
        m=torch.randn(2,8,80)
        t=torch.randn_like(m)
        mask=torch.arange(8)[None]<torch.tensor([[8],[5]])
        torch.testing.assert_close(weighted_mel_terms(m,t,mask,5.,self.freq,1.),enhanced_mel_loss(m,t,mask,5.))
        low=torch.zeros_like(m)
        high=torch.zeros_like(m)
        low[...,int(torch.where(self.freq<2000)[0][0])]=1.
        high[...,int(torch.where(self.freq>=4000)[0][0])]=1.
        zero=torch.zeros_like(m)
        a=weighted_mel_terms(low,zero,mask,5.,self.freq,3.)[0]
        b=weighted_mel_terms(high,zero,mask,5.,self.freq,3.)[0]
        self.assertGreater(float(a),float(b))

    def test_lowband_identity_high_band_and_padding(self):
        t=torch.randn(1,8,80)
        mask=torch.arange(8)[None]<5
        m=t.clone()
        m[...,self.freq>=4000]+=4.
        m[:,5:]+=10.
        torch.testing.assert_close(lowband_terms(m,t,mask,5.,self.freq),torch.zeros(1,3))
        m=t.clone()
        m[...,self.freq<4000]+=1.
        m.requires_grad_()
        loss=lowband_terms(m,t,mask,5.,self.freq).sum()
        self.assertGreater(float(loss),0.)
        loss.backward()
        self.assertTrue(torch.isfinite(m.grad).all())
        self.assertEqual(float(m.grad[...,self.freq>=4000].abs().sum()),0.)
        self.assertEqual(float(m.grad[:,5:].abs().sum()),0.)

    def test_pitch_trust_and_silence(self):
        t=torch.zeros(1,6,3)
        t[...,1]=1.
        p=t.clone()
        p[...,1]=8.
        p[...,0]=torch.tensor([0.,1.,0.,1.,0.,1.])
        p.requires_grad_()
        mask=torch.ones(1,6,dtype=torch.bool)
        trusted=torch.ones(1,6)
        a=prosody_terms(p,t,mask,trusted)
        self.assertGreater(float(a[0,0]),0.)
        self.assertGreater(float(a[0,1]),0.)
        b=prosody_terms(p,t,mask,torch.zeros_like(trusted))
        torch.testing.assert_close(b[0,:2],torch.zeros(2))
        a.sum().backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        one=prosody_terms(p[:,:1],t[:,:1],mask[:,:1],trusted[:,:1])
        self.assertTrue(torch.isfinite(one).all())

    def test_adaptive_weights_and_ema(self):
        e=torch.tensor([.5,1.,4.,100.])
        torch.testing.assert_close(sample_weights(e,None,.25),torch.ones_like(e))
        torch.testing.assert_close(sample_weights(e,2.,.25),torch.tensor([1.,1.,.5,.25]))
        torch.testing.assert_close(sample_weights(e,2.,1.),torch.ones_like(e))
        net=torch.nn.Linear(2,1)
        ema=copy.deepcopy(net).requires_grad_(False)
        old=ema.weight.detach().clone()
        with torch.no_grad():
            net.weight.add_(1.)
        update_ema(ema,net,.995,100)
        self.assertTrue(torch.all(ema.weight>old))
        self.assertTrue(torch.all(ema.weight<net.weight))
        self.assertFalse(ema.weight.requires_grad)

    def test_frozen_vocoder_gradient(self):
        voc=MelVocoder(self.c,dim=16,layers=2,mult=2).eval().requires_grad_(False)
        spectral=PowerSpectralLoss(24000)
        mel=(torch.randn(1,24,80)-7.).requires_grad_()
        pitch=torch.zeros(1,24,2,requires_grad=True)
        b={"frame_lengths":torch.tensor([24]),"wave":torch.randn(1,24*256)*.05}
        stft,am=guided_audio_loss(voc,spectral,mel,pitch,b,self.c,16,32,True)
        (.25*stft+.5*am).backward()
        self.assertTrue(torch.isfinite(mel.grad).all())
        self.assertGreater(float(mel.grad.abs().sum()),0.)
        self.assertIsNone(pitch.grad)
        self.assertTrue(all(p.grad is None for p in voc.parameters()))


if __name__=="__main__":
    unittest.main()
