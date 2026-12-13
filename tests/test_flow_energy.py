import unittest
import torch
from tiny_broca.config import Config
from tiny_broca.acoustic_flow_direct import DirectMelFlow
from tiny_broca.flow_energy import energy_correction,mel_energy_weights,sample_energy

class EnergyGuidanceTests(unittest.TestCase):
    def test_zero_control_exact(self):
        c=Config(speakers=('M1',))
        f=DirectMelFlow(c,32,2)
        h=torch.randn(1,7,c.channels);p=torch.zeros(1,7,3)
        mask=torch.ones(1,7,dtype=torch.bool)
        a=f.sample(h,p,mask,4,torch.Generator().manual_seed(1))
        b=sample_energy(f,c,h,p,mask,4,torch.Generator().manual_seed(1),tracking=0,continuity=0)
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_spectral_shape_and_quiet(self):
        c=Config(speakers=('M1',))
        x=torch.randn(1,10,c.n_mels);p=torch.zeros(1,10,3)
        p[:,6:8,2]=-4.;mask=torch.arange(10)[None]<9
        weights=mel_energy_weights(c,x.device)
        d=energy_correction(x,p,mask,c,weights,.4,.8,4.)
        self.assertTrue(d.isfinite().all())
        self.assertTrue((d[:,6:8]<=0).all())
        self.assertTrue((d[:,9:]==0).all())
        torch.testing.assert_close((x+d).diff(dim=-1),x.diff(dim=-1),atol=1e-6,rtol=1e-5)
    def test_flat_energy_no_change(self):
        c=Config(speakers=('M1',));x=torch.zeros(1,9,c.n_mels);p=torch.zeros(1,9,3)
        mask=torch.ones(1,9,dtype=torch.bool)
        d=energy_correction(x,p,mask,c,mel_energy_weights(c,x.device))
        torch.testing.assert_close(d,torch.zeros_like(d),atol=1e-6,rtol=0)
