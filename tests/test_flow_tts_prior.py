import unittest
import torch
from tiny_broca.config import Config
from tiny_broca.flow_tts_scratch import FlowTTSScratch
from tiny_broca.flow_tts_prior import FlowTTSPrior
from tiny_broca.text import phonemize

class PriorFlowTests(unittest.TestCase):
    def test_joint_training_and_warmstart(self):
        torch.manual_seed(2)
        c=Config(speakers=('M1',),channels=32,heads=4,feedforward=64,predictor_channels=32,encoder_layers=1,prosody_layers=1,acoustic_layers=1)
        a=FlowTTSPrior(c,32,2,32,1,.05);old=FlowTTSScratch(c,32,2)
        before=a.prior.out.weight.detach().clone()
        a.initialize_frontend(old.state_dict())
        torch.testing.assert_close(a.encoder.norm.weight,old.encoder.norm.weight)
        torch.testing.assert_close(a.prior.out.weight,before)
        ph=phonemize('Bom dia.');tok=torch.tensor([ph.ids]);stress=torch.tensor([ph.stress]);length=torch.tensor([len(ph)])
        d=torch.full_like(tok,2);n=d.sum(1);pros=torch.zeros(1,int(n[0]),3);pros[...,1]=1
        b=dict(tokens=tok,stress=stress,token_lengths=length,speakers=torch.tensor([0]),durations=d,frame_lengths=n,
               prosody=pros,mel=torch.randn(1,int(n[0]),80),pitch_trusted=torch.ones(1,int(n[0])))
        value,parts=a.loss(b);value.backward()
        for prefix in ('prior','flow','encoder','duration','prosody_stack'):
            ps=[p for k,p in a.named_parameters() if k.startswith(prefix)]
            self.assertTrue(ps and all(p.grad is not None and p.grad.isfinite().all() for p in ps))
        a.eval();args=(tok,stress,length,torch.tensor([0]))
        mu,p,n=a.synthesize_features(*args,prior_only=True)
        y,q,m=a.synthesize_features(*args,steps=4,generator=torch.Generator().manual_seed(3))
        self.assertEqual(mu.shape,y.shape);self.assertTrue(torch.equal(p,q));self.assertTrue(torch.equal(n,m))
        self.assertTrue(y.isfinite().all())
