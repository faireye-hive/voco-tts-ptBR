import unittest
from tiny_broca.quality_auto import classify, select

def row(i, **changes):
    r=dict(id=str(i),rms=.1,clip_fraction=0.,dc_offset=0.,mel_mae=1.,
           mel_mae_percentile=.99,quiet_rms=.001,quiet_rms_percentile=.5,
           quiet_to_active_db=-40.,quiet_to_active_db_percentile=.5,text_flag=False)
    r.update(changes)
    return r

class AutoQualityTests(unittest.TestCase):
    def test_difficult_clean_is_kept(self):
        self.assertEqual(classify(row(0))[0],"keep")
    def test_combined_evidence(self):
        self.assertEqual(classify(row(0,quiet_rms_percentile=.99,
            quiet_to_active_db_percentile=.99,quiet_to_active_db=-15.))[0],"suspect")
    def test_hard_defects(self):
        self.assertEqual(classify(row(0,rms=0.))[0],"hard")
        self.assertEqual(classify(row(0,clip_fraction=.02))[0],"hard")
    def test_caps(self):
        rows=[row(i,text_flag=(i<10)) for i in range(100)]
        selected,deferred=select(rows)
        self.assertEqual(len(selected),2)
        self.assertEqual(len(deferred),8)
    def test_mass_failure_aborts(self):
        rows=[row(i,rms=0. if i<6 else .1) for i in range(100)]
        with self.assertRaises(ValueError):
            select(rows)

if __name__=="__main__": unittest.main()
