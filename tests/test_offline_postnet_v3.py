import unittest
from types import SimpleNamespace
import torch

from tiny_broca.modular import MelVocoder
from tiny_broca.train_modular import PowerSpectralLoss
from tiny_broca.offline_postnet import (
    LowPostnet, Guard, lr_at, band_freq, band_terms, detail_loss,
    trimmed_mean, crop_batch, audio_objective,
)


class PostnetV3Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.c=SimpleNamespace(sample_rate=24000,n_fft=1024,n_mels=80,
                               hop=256,mel_mean=-5.,mel_scale=5.)

    def test_identity_and_high_bands(self):
        net=LowPostnet(self.c,55)
        mel=torch.randn(1,24,80)
        pitch=torch.zeros(1,24,2)
        self.assertTrue(torch.equal(net(mel,pitch),mel))
        with torch.no_grad():
            net.out.bias.fill_(1.)
        out=net(mel,pitch)
        self.assertTrue(torch.equal(out[...,55:],mel[...,55:]))
        self.assertTrue(torch.equal(net(mel,pitch,0.),mel))
        self.assertTrue(torch.allclose(net(mel,pitch,.5),mel+.5*(out-mel),atol=1e-6))

    def test_schedule_and_guard(self):
        self.assertAlmostEqual(lr_at(0,.0003,100,3000),.000003)
        self.assertAlmostEqual(lr_at(100,.0003,100,3000),.0003)
        self.assertAlmostEqual(lr_at(3000,.0003,100,3000),.00003)
        self.assertEqual(lr_at(5000,.0003,100,3000),lr_at(3000,.0003,100,3000))
        g=Guard(10,4.,1)
        self.assertTrue(g.ok(1.))
        g.h.append(1.)
        self.assertFalse(g.ok(100.))
        self.assertFalse(g.ok(float('nan')))

    def test_cutoff_and_detail(self):
        sp=PowerSpectralLoss(24000)
        freq=band_freq(self.c,sp)
        target=torch.randn(1,20,80)
        pred=target.clone()
        pred[...,freq>=3000]+=1.
        e,s=band_terms(pred,target,freq,3000,5.)
        self.assertEqual(float(e+s),0.)
        e,s=band_terms(pred,target,freq,6000,5.)
        self.assertGreater(float(e+s),0.)
        self.assertEqual(float(detail_loss(target,target)),0.)

    def test_trim_and_short_crop(self):
        x=torch.tensor([1.,2.,3.,9.],requires_grad=True)
        loss,dropped=trimmed_mean(x,0.)
        self.assertEqual(dropped,0)
        self.assertEqual(float(loss),3.75)
        loss,dropped=trimmed_mean(x,.25)
        self.assertEqual(dropped,1)
        self.assertEqual(float(loss),2.)
        q=dict(predicted=torch.randn(12,80),pp=torch.zeros(12,2),
               real=torch.randn(12,80),wave=torch.randn(12*256))
        m,p,r,w,n=crop_batch([q],0,42,2,96,32,256)
        self.assertEqual(n,12)
        self.assertEqual(tuple(m.shape),(2,76,80))
        self.assertEqual(tuple(w.shape),(2,12*256))
        self.assertTrue(torch.equal(w[0],q['wave']))

    def test_audio_gradient_through_frozen_vocoder(self):
        net=LowPostnet(self.c,55)
        voc=MelVocoder(self.c,dim=16,layers=1,mult=2).eval().requires_grad_(False)
        sp=PowerSpectralLoss(24000)
        m=torch.randn(1,48,80)-5
        p=torch.zeros(1,48,2)
        with torch.no_grad():
            target=voc(m+.2,p)[:,16*256:32*256]
        loss=audio_objective(voc,sp,net(m,p),p,target,16,16,256)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(bool(torch.isfinite(net.out.weight.grad).all()))
        self.assertGreater(float(net.out.weight.grad.abs().max()),0.)
        self.assertTrue(all(v.grad is None for v in voc.parameters()))


if __name__=='__main__':
    unittest.main()
