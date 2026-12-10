import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from tiny_broca.config import Config
from tiny_broca.model import TinyBroca
from tiny_broca.train import sync_gradients


def gradient_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        model = nn.ParameterList([nn.Parameter(torch.ones(2)) for _ in range(3)])
        model[0].grad = torch.full_like(model[0], float(rank + 1))
        if rank == 0:
            model[1].grad = torch.full_like(model[1], 4.)
        sync_gradients(model)
        torch.testing.assert_close(model[0].grad, torch.full_like(model[0], 1.5))
        torch.testing.assert_close(model[1].grad, torch.full_like(model[1], 2.))
        assert model[2].grad is None
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        opt.step()
        torch.testing.assert_close(model[0], torch.full_like(model[0], .85))
        torch.testing.assert_close(model[1], torch.full_like(model[1], .8))
        torch.testing.assert_close(model[2], torch.ones_like(model[2]))
    finally:
        dist.destroy_process_group()


class DualGpuTests(unittest.TestCase):
    def test_inference_budget(self):
        base = Config(speakers=("M1",))
        cfg = Config(speakers=("M1",), channels=256, feedforward=840, predictor_channels=192)
        self.assertEqual(base.acoustic_fingerprint, cfg.acoustic_fingerprint)
        count = sum(p.numel() for p in TinyBroca(cfg).parameters())
        self.assertTrue(7_900_000 <= count <= 8_100_000, count)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_two_rank_gradient_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp) / "rendezvous").as_uri()
            mp.spawn(gradient_worker, args=(rendezvous,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
