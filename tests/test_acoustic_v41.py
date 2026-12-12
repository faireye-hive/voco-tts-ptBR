import unittest
import torch
from tiny_broca.acoustic_v41_schedule import (
    teacher_probability,audio_ramp_at,active_threshold,weighted_audio_terms
)
from tiny_broca.train_modular_v41 import PowerSpectralLoss


class ScratchV41Tests(unittest.TestCase):
    def test_curriculum_boundaries(self):
        self.assertEqual(teacher_probability(0,3000,7000),1.)
        self.assertEqual(teacher_probability(2999,3000,7000),1.)
        self.assertGreater(teacher_probability(3000,3000,7000),0.)
        self.assertEqual(teacher_probability(9999,3000,7000),0.)
        self.assertEqual(teacher_probability(0,0,0),0.)
        self.assertEqual(audio_ramp_at(9999,10000,20000),0.)
        self.assertAlmostEqual(audio_ramp_at(10000,10000,20000),1/20000)
        self.assertEqual(audio_ramp_at(29999,10000,20000),1.)
        self.assertIsNone(active_threshold(9999,10000,2.))
        self.assertEqual(active_threshold(10000,10000,2.),2.)

    def test_weighted_spectral_matches_original(self):
        torch.set_num_threads(2)
        torch.manual_seed(21)
        spectral=PowerSpectralLoss(24000)
        p=(torch.randn(3,4096)*.05).requires_grad_()
        t=torch.randn_like(p)*.05
        lengths=torch.full((3,),4096,dtype=torch.long)
        expected=spectral(p,t,lengths)
        actual=weighted_audio_terms(spectral,p,t,torch.ones(3))
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        w=torch.tensor([1.,.5,.25])
        per=[spectral(p[i:i+1],t[i:i+1],lengths[i:i+1]) for i in range(3)]
        expected=tuple((torch.stack([x[k] for x in per])*w).mean() for k in range(2))
        actual=weighted_audio_terms(spectral,p,t,w)
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        sum(actual).backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(float(p.grad.abs().sum()),0.)


if __name__=="__main__":
    unittest.main()
