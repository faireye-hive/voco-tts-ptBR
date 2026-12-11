import unittest
import torch
from tiny_broca.train_modular_v2 import enhanced_mel_loss


class EnhancedMelTests(unittest.TestCase):
    def test_identical_is_zero(self):
        x = torch.randn(2, 6, 80, requires_grad=True)
        mask = torch.ones(2, 6, dtype=torch.bool)
        result = enhanced_mel_loss(x, x.detach(), mask, 2.)
        torch.testing.assert_close(result, torch.zeros(4))
        result.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_padding_has_no_effect(self):
        x = torch.randn(1, 6, 80, requires_grad=True)
        y = torch.randn_like(x)
        mask = torch.tensor([[True, True, True, False, False, False]])
        a = enhanced_mel_loss(x, y, mask, 1.)
        b = enhanced_mel_loss(x[:, :3], y[:, :3], mask[:, :3], 1.)
        torch.testing.assert_close(a, b)
        a.sum().backward()
        self.assertEqual(x.grad[:, 3:].abs().sum().item(), 0.)

    def test_short_sequences(self):
        for n in (1, 2):
            x = torch.randn(1, n, 80, requires_grad=True)
            y = torch.zeros_like(x)
            m = torch.ones(1, n, dtype=torch.bool)
            z = enhanced_mel_loss(x, y, m, 1.)
            self.assertTrue(torch.isfinite(z).all())
            self.assertEqual(z[3].item(), 0.)
            if n == 1:
                self.assertEqual(z[1].item(), 0.)
            z.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_linear_error(self):
        x = torch.tensor([[[0.,1.],[1.,2.],[2.,3.]]])
        y = torch.zeros_like(x)
        m = torch.ones(1,3,dtype=torch.bool)
        torch.testing.assert_close(enhanced_mel_loss(x,y,m,2.),
                                   torch.tensor([.75,.5,.5,0.]))

    def test_missing_variation_penalized(self):
        y = torch.tensor([[[0., 1.], [2., 0.], [0., 1.]]])
        x = torch.full_like(y, y.mean().item()).requires_grad_()
        z = enhanced_mel_loss(x,y,torch.ones(1,3,dtype=torch.bool),1.)
        self.assertTrue((z[1:]>0).all())
        z.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
