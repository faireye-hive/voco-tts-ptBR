import unittest
import torch
from tiny_broca.config import Config
from tiny_broca.modular import Acoustic, MelVocoder, count_parameters
from tiny_broca.train_modular import StepBatches, crop, PowerSpectralLoss

class ModularTests(unittest.TestCase):
    def test_budget(self):
        c=Config(speakers=("M1",))
        a,v=Acoustic(c),MelVocoder(c)
        self.assertTrue(4_000_000 < count_parameters(a) < 5_000_000)
        self.assertTrue(3_300_000 < count_parameters(v) < 3_800_000)
        self.assertTrue(7_500_000 < count_parameters(a)+count_parameters(v) < 8_500_000)

    def test_wave_and_backward(self):
        c=Config(speakers=("M1",))
        model=MelVocoder(c,dim=32,layers=2)
        mel=torch.randn(2,16,c.n_mels)
        pitch=torch.zeros(2,16,2)
        wave=model(mel,pitch)
        self.assertEqual(tuple(wave.shape),(2,16*c.hop))
        self.assertTrue(torch.isfinite(wave).all())
        stft,m=PowerSpectralLoss(c.sample_rate)(wave,torch.randn_like(wave),torch.tensor([16*c.hop]*2))
        (stft+m).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_sampler_resume(self):
        a=list(StepBatches(24,3,0,2,42,0,9))
        b=list(StepBatches(24,3,1,2,42,0,9))
        for x,y in zip(a,b):
            self.assertFalse(set(i for i,_ in x)&set(i for i,_ in y))
        self.assertEqual(a[5:],list(StepBatches(24,3,0,2,42,5,9)))

    def test_crop(self):
        mel=torch.arange(10).float()[:,None]
        pitch=mel.clone()
        wave=torch.arange(20).float()
        m,p,w=crop(mel,pitch,wave,10,1,4,2,2)
        self.assertEqual(m[:,0].tolist(),[0,0,1,2,3,4,5,6])
        self.assertEqual(w.tolist(),list(range(2,10)))

if __name__=="__main__":
    unittest.main()
