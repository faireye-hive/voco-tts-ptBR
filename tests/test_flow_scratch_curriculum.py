import importlib.util,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('scratch_curriculum_trainer',Path(__file__).resolve().parents[1]/'scripts/train_flow_tts_scratch_kaggle.py')
trainer=importlib.util.module_from_spec(spec);spec.loader.exec_module(trainer)
quality_pools,phase_for_step,batch_indices=trainer.quality_pools,trainer.phase_for_step,trainer.batch_indices

class CurriculumTests(unittest.TestCase):
    def test_phase_and_rejections(self):
        rows=[dict(id=k,speaker='M1') for k in 'abcd']+[dict(id='x',speaker='F1')]
        scores=[dict(id=k,status=v) for k,v in zip('abcd',['keep','suspect','reject','hard'])]
        quality=dict(train_manifest_sha256='manifest',scan_identity={'cache_ready':'ready'},rejected_ids=['c','d'])
        broad,clean=quality_pools(rows,scores,quality,'manifest','ready')
        self.assertEqual(broad,[0,1]);self.assertEqual(clean,[0])
        self.assertEqual(phase_for_step(19,20),'keep+suspect')
        self.assertEqual(phase_for_step(20,20),'keep')
        for step in range(20,30):
            self.assertEqual(batch_indices(clean,[20,30,40,50,60],4,2,0,42,step),[0]*4)
        with self.assertRaises(ValueError):
            quality_pools(rows,scores[:-1],quality,'manifest','ready')
        with self.assertRaises(ValueError):
            quality_pools(rows,scores,quality,'wrong','ready')
    def test_deterministic_rank_draw(self):
        indices=list(range(40));lengths=list(range(40))
        for rank in (0,1):
            x=batch_indices(indices,lengths,4,2,rank,42,123)
            self.assertEqual(len(x),4)
            self.assertEqual(x,batch_indices(indices,lengths,4,2,rank,42,123))
