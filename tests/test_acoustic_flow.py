import unittest
import torch
from tiny_broca.config import Config
from tiny_broca.acoustic_flow import MelFlow, AcousticFlow

class FlowTests(unittest.TestCase):
    def test_mask_and_grad(self):
        torch.manual_seed(5)
        c=Config(speakers=('M1',))
        f=MelFlow(c,32,2)
        prior=torch.randn(2,12,80)
        h=torch.randn(2,12,c.channels)
        p=torch.randn(2,12,3)
        mask=torch.arange(12)[None]<torch.tensor([12,7])[:,None]
        target=torch.randn_like(prior)
        loss=f.loss(target,prior,h,p,mask,torch.Generator().manual_seed(12))
        target[~mask]=1e5
        other=f.loss(target,prior,h,p,mask,torch.Generator().manual_seed(12))
        torch.testing.assert_close(loss,other)
        loss.backward()
        self.assertTrue(all(x.grad is not None and x.grad.isfinite().all() for x in f.parameters()))
        y=f.sample(prior,h,p,mask,4,torch.Generator().manual_seed(42))
        z=f.sample(prior,h,p,mask,4,torch.Generator().manual_seed(42))
        torch.testing.assert_close(y,z)
        self.assertTrue((y[~mask]==0).all())
        self.assertTrue(y.isfinite().all())

    def test_integrator(self):
        c=Config(speakers=('M1',))
        f=MelFlow(c,16,1)
        prior=torch.zeros(1,5,80)
        h=torch.zeros(1,5,c.channels); p=torch.zeros(1,5,3)
        mask=torch.ones(1,5,dtype=torch.bool)
        with torch.no_grad(): f.out.bias.fill_(2.)
        src=f.source(prior,mask,torch.Generator().manual_seed(8))
        y=f.sample(prior,h,p,mask,4,torch.Generator().manual_seed(8))
        torch.testing.assert_close(y,src+2,atol=1e-6,rtol=1e-6)

    def test_freezes_prior(self):
        a=AcousticFlow(Config(speakers=('M1',)),32,2)
        a.train()
        self.assertFalse(a.prior.training)
        self.assertTrue(a.flow.training)
        self.assertTrue(all(not p.requires_grad for p in a.prior.parameters()))
