import unittest
import torch
from tiny_broca.config import Config
from tiny_broca.modular import Acoustic
from tiny_broca.acoustic_flow_direct import AcousticFlowDirect, DirectMelFlow

class DirectFlowTests(unittest.TestCase):
    def test_loss_sample_mask(self):
        c=Config(speakers=('M1',))
        f=DirectMelFlow(c,32,2)
        h=torch.rand(2,10,c.channels); p=torch.rand(2,10,3)
        mask=torch.arange(10)[None]<torch.tensor([10,6])[:,None]
        y=torch.randn(2,10,c.n_mels)
        a=f.loss(y,h,p,mask,torch.Generator().manual_seed(1))
        y[~mask]=1e5
        b=f.loss(y,h,p,mask,torch.Generator().manual_seed(1))
        torch.testing.assert_close(a,b)
        a.backward()
        self.assertTrue(all(x.grad is not None and x.grad.isfinite().all() for x in f.parameters()))
        x=f.sample(h,p,mask,4,torch.Generator().manual_seed(42))
        z=f.sample(h,p,mask,4,torch.Generator().manual_seed(42))
        torch.testing.assert_close(x,z)
        self.assertTrue((x[~mask]==0).all())
    def test_removes_mel_decoder(self):
        c=Config(speakers=('M1',))
        a=AcousticFlowDirect(Acoustic(c),32,2).train()
        for name in ('acoustic_stack','mel_head','prosody_projection'):
            self.assertFalse(hasattr(a.frontend,name))
        self.assertFalse(a.frontend.training)
        self.assertTrue(all(not p.requires_grad for p in a.frontend.parameters()))
