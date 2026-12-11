import unittest
from types import SimpleNamespace

import torch
from tiny_broca.modular import MelVocoder
from tiny_broca.train_modular_v3 import (
    PowerSpectralLoss, guided_audio_loss, local_contrast_loss, crop,
    safe_update, outlier_threshold,
)


class GuidedAudioTests(unittest.TestCase):
    def test_frozen_vocoder_passes_gradients_to_mel(self):
        torch.manual_seed(7)
        c = SimpleNamespace(n_mels=80, n_fft=1024, hop=256,
                            sample_rate=24000, mel_mean=-7., mel_scale=5.)
        voc = MelVocoder(c, dim=16, layers=2, mult=2).eval().requires_grad_(False)
        spectral = PowerSpectralLoss(c.sample_rate)
        mel = (torch.randn(1, 24, 80) - 7.).requires_grad_()
        pitch = torch.zeros(1, 24, 2, requires_grad=True)
        batch = {"frame_lengths": torch.tensor([24]),
                 "wave": torch.randn(1, 24*c.hop)*.05}
        original = {k: v.clone() for k,v in voc.state_dict().items()}
        stft, am = guided_audio_loss(voc, spectral, mel, pitch, batch, c, 16, 32, True)
        loss = .25*stft + .5*am
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(mel.grad).all())
        self.assertGreater(mel.grad.abs().sum().item(), 0.)
        self.assertIsNone(pitch.grad)
        self.assertTrue(all(p.grad is None for p in voc.parameters()))
        for k,v in voc.state_dict().items():
            torch.testing.assert_close(v, original[k])

    def test_crop_alignment_at_start_middle_end(self):
        hop, frames, size, context = 4, 24, 16, 32
        mel = torch.arange(frames).float().unsqueeze(-1)
        pitch = mel.repeat(1, 2)
        wave = torch.arange(frames*hop).float()
        for start in (0, 4, 8):
            m,p,w = crop(mel,pitch,wave,frames,start,size,context,hop)
            self.assertEqual(m.shape[0],size+2*context)
            torch.testing.assert_close(m[context:context+size],mel[start:start+size])
            torch.testing.assert_close(p[context:context+size],pitch[start:start+size])
            torch.testing.assert_close(w,wave[start*hop:(start+size)*hop])
            self.assertEqual(w.numel(),size*hop)

    def test_invalid_gradient_does_not_change_weights(self):
        model=torch.nn.Linear(2,1,bias=False)
        opt=torch.optim.AdamW(model.parameters(),lr=.01)
        scaler=torch.amp.GradScaler("cuda",enabled=False)
        before=model.weight.detach().clone()
        # finite forward, deliberately invalid backward
        out=model(torch.ones(1,2))
        out.register_hook(lambda g: g*float("inf"))
        norm,ok=safe_update(out.sum(),opt,model,scaler,torch.device("cpu"))
        self.assertFalse(ok)
        self.assertFalse(torch.isfinite(norm))
        torch.testing.assert_close(model.weight,before)
        self.assertEqual(len(opt.state),0)
        # Retry same sample with healthy backward.
        norm,ok=safe_update(model(torch.ones(1,2)).sum(),opt,model,scaler,torch.device("cpu"))
        self.assertTrue(ok)
        self.assertTrue(torch.isfinite(norm))
        self.assertFalse(torch.equal(model.weight,before))

    def test_high_finite_gradient_is_not_discarded(self):
        model=torch.nn.Linear(2,1,bias=False)
        opt=torch.optim.AdamW(model.parameters(),lr=.01)
        scaler=torch.amp.GradScaler("cuda",enabled=False)
        before=model.weight.detach().clone()
        norm,ok=safe_update(10000*model(torch.ones(1,2)).sum(),opt,model,scaler,torch.device("cpu"))
        self.assertTrue(ok)
        self.assertGreater(norm.item(),10.)
        self.assertLessEqual(model.weight.grad.norm().item(),10.001)
        self.assertFalse(torch.equal(model.weight,before))

    def test_rolling_outlier_threshold(self):
        self.assertIsNone(outlier_threshold([1.]*63))
        self.assertEqual(outlier_threshold([1.]*64),2.)
        self.assertEqual(outlier_threshold([1.]*63+[100.]),2.)
        self.assertGreater(outlier_threshold([1.,3.]*32),4.)

    def test_contrast_ignores_padding(self):
        a = torch.randn(1, 6, 80, requires_grad=True)
        b = torch.randn_like(a)
        mask = torch.tensor([[True,True,True,False,False,False]])
        x = local_contrast_loss(a,b,mask,5.)
        y = local_contrast_loss(a[:,:3],b[:,:3],mask[:,:3],5.)
        torch.testing.assert_close(x,y)
        x.backward()
        self.assertEqual(a.grad[:,3:].abs().sum().item(),0.)

    def test_contrast_matches_identical(self):
        x = torch.randn(2,4,80)
        self.assertEqual(local_contrast_loss(x,x,torch.ones(2,4,dtype=torch.bool),5.).item(),0.)


if __name__ == "__main__":
    unittest.main()
