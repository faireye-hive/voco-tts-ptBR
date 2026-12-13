import unittest
import torch
from tiny_broca.flow_harmonic import constrain_velocity

class HarmonicConstraintTests(unittest.TestCase):
    def test_identity_and_mask(self):
        torch.manual_seed(42)
        x=torch.randn(2,10,12); prior=torch.randn_like(x)
        p=torch.zeros(2,10,3); p[...,1]=1
        p[:,4,1]=0
        mask=torch.arange(10)[None]<torch.tensor([10,7])[:,None]
        freq=torch.linspace(60,5000,12)
        torch.testing.assert_close(constrain_velocity(x,prior,p,mask,freq),x*mask[...,None])
        y=constrain_velocity(x,prior,p,mask,freq,.8,.8)
        self.assertTrue(y.isfinite().all())
        torch.testing.assert_close(y[:,4],x[:,4])
        self.assertTrue((y[~mask]==0).all())
        torch.testing.assert_close(y[...,freq>=3000],(x*mask[...,None])[...,freq>=3000])

    def test_constant_correction(self):
        x=torch.ones(1,7,12); prior=torch.randn_like(x); p=torch.zeros(1,7,3);p[...,1]=1
        mask=torch.ones(1,7,dtype=torch.bool); freq=torch.linspace(60,5000,12)
        torch.testing.assert_close(constrain_velocity(x,prior,p,mask,freq,.9,.9),x)
