import unittest
import torch
from tiny_broca.quality_scan import signal_metrics,text_flags,rank_rows
from tiny_broca.train_modular_v3 import AnnotationView

class QualityTests(unittest.TestCase):
    def test_metrics(self):
        x=torch.cat((torch.zeros(256*20),torch.full((256*20,),.5)))
        m=signal_metrics(x,256)
        self.assertEqual(m["clip_fraction"],0.)
        self.assertLess(m["quiet_to_active_db"],-100)
        self.assertAlmostEqual(m["peak"],.5)
        self.assertEqual(signal_metrics(torch.ones(256),256)["clip_fraction"],1.)

    def test_text_flags(self):
        self.assertTrue(text_flags("fui na a farmácia"))
        self.assertTrue(text_flags("fui à a praça"))
        self.assertFalse(text_flags("fui à praça"))

    def test_ties_and_errors(self):
        rows=[dict(id=str(i),mel_mae=1.,clip_fraction=0.,rms=.1,text_flag=False) for i in range(3)]
        ranked=rank_rows(rows+[dict(id="broken",error="bad file")])
        self.assertEqual(ranked[0]["id"],"broken")
        self.assertEqual(ranked[1]["clip_fraction_percentile"],.5)
        self.assertEqual(ranked[2]["review_score"],.5)

    def test_filter_only_explicit(self):
        class Base:
            rows=[dict(id="a",speaker="M1",frames=200),dict(id="b",speaker="M1",frames=200),dict(id="c",speaker="M1",frames=20)]
        self.assertEqual(AnnotationView(Base(),128,excluded=["a"]).ids,[1])
        self.assertEqual(AnnotationView(Base(),128).ids,[0,1])

if __name__=="__main__": unittest.main()
