import unittest
from types import SimpleNamespace
import torch
from tiny_broca.train_modular_v33 import ArtifactLoss, curriculum, conditioning
from tiny_broca.modular import MelVocoder


class V33Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.c=SimpleNamespace(sample_rate=24000,hop=256,n_fft=1024,
                               n_mels=80,mel_mean=-7.,mel_scale=5.)

    def test_curriculum(self):
        a=curriculum(0,1500,"cpu",4096)
        self.assertTrue(bool((a>=.75).all()))
        b=curriculum(1500,1500,"cpu",4096)
        self.assertTrue(bool(((b>=0)&(b<=1)).all()))
        self.assertGreater(float((b==0).float().mean()),.3)
        self.assertGreater(float((b==1).float().mean()),.2)

    def test_identical_clean_wave(self):
        real=torch.randn(2,2048)*.05
        metrics=ArtifactLoss(self.c)(real,real)
        for name,value in metrics.items():
            self.assertAlmostEqual(float(value),0.,places=6,msg=name)

    def test_impulse_and_gradient(self):
        real=torch.zeros(1,2048)
        fake=real.clone()
        fake[0,1000]=1.1
        fake[0,1004]=.5  # non-flat spectrum; a single impulse alone has flat magnitude
        fake.requires_grad_(True)
        metrics=ArtifactLoss(self.c)(fake,real)
        for name in ("peak","overshoot","energy","high","contrast"):
            self.assertGreater(float(metrics[name].detach()),0.,name)
        sum(metrics.values()).backward()
        self.assertTrue(bool(torch.isfinite(fake.grad).all()))
        self.assertGreater(float(fake.grad.abs().max()),0.)

    def test_vocoder_backward(self):
        voc=MelVocoder(self.c,dim=16,layers=1,mult=2)
        m=torch.randn(1,24,80)-7
        p=torch.zeros(1,24,2)
        f=voc(m,p)
        self.assertEqual(f.shape,(1,24*256))
        y=torch.randn_like(f)*.05
        loss=sum(ArtifactLoss(self.c)(f,y).values())
        loss.backward()
        self.assertTrue(bool(torch.isfinite(voc.head.weight.grad).all()))
        self.assertGreater(float(voc.head.weight.grad.abs().max()),0.)

    def test_paired_conditioning(self):
        class Stub(torch.nn.Module):
            def forward(self,b,prob):
                mel=b["mel"]+2
                mask=torch.ones_like(mel[:,:,0],dtype=torch.bool)
                return mel,torch.ones_like(b["prosody"]),None,mask,None
            def hard_prosody(self,p):
                return p
        b={"mel":torch.zeros(2,20,80),"prosody":torch.zeros(2,20,3),
           "frame_lengths":torch.tensor([20,20]),"wave":torch.randn(2,20*256)}
        m,p,w=conditioning(Stub(),b,self.c,16,32,torch.tensor([1.,0.]),
                           torch.tensor([False,True]),True)
        self.assertEqual(m.shape,(2,80,80))
        self.assertTrue(bool((m[0]==0).all()))
        self.assertTrue(bool((m[1]==2).all()))
        self.assertTrue(bool((p[0]==0).all()))
        self.assertTrue(bool((p[1]==1).all()))
        self.assertTrue(torch.equal(w,b["wave"][:,2*256:18*256]))

if __name__=="__main__": unittest.main()
