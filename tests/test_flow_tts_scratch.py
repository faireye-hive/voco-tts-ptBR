import unittest
import torch
from tiny_broca.config import Config
from tiny_broca.flow_tts_scratch import FlowTTSScratch
from tiny_broca.text import phonemize

class ScratchFlowTests(unittest.TestCase):
    def test_joint_gradients_and_synthesis(self):
        torch.manual_seed(2)
        c=Config(speakers=('M1',),channels=32,heads=4,feedforward=64,predictor_channels=32,encoder_layers=1,prosody_layers=1,acoustic_layers=1)
        a=FlowTTSScratch(c,32,2)
        ph=phonemize('Bom dia.')
        tok=torch.tensor([ph.ids]);stress=torch.tensor([ph.stress]);length=torch.tensor([len(ph)])
        d=torch.full_like(tok,2);n=d.sum(1)
        pros=torch.zeros(1,int(n[0]),3);pros[...,1]=1
        batch=dict(tokens=tok,stress=stress,token_lengths=length,speakers=torch.tensor([0]),durations=d,frame_lengths=n,
                   prosody=pros,mel=torch.randn(1,int(n[0]),80),pitch_trusted=torch.ones(1,int(n[0])))
        loss,_=a.loss(batch,teacher=0.,generator=torch.Generator().manual_seed(5));loss.backward()
        for prefix in ('encoder','duration','prosody_stack','flow'):
            params=[p for name,p in a.named_parameters() if name.startswith(prefix)]
            self.assertTrue(params and all(p.grad is not None and p.grad.isfinite().all() for p in params))
        self.assertFalse(hasattr(a,'acoustic_stack'));self.assertFalse(hasattr(a,'mel_head'))
        a.eval()
        args=(tok,stress,length,torch.tensor([0]))
        m,p,n=a.synthesize_features(*args,steps=2,generator=torch.Generator().manual_seed(3))
        self.assertEqual(m.shape[1],int(n[0]));self.assertTrue(m.isfinite().all());self.assertTrue(p.isfinite().all())
