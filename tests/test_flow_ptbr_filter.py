import importlib.util
import unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('ptbr_trainer',Path(__file__).resolve().parents[1]/'scripts/train_flow_tts_scratch_ptbr.py')
trainer=importlib.util.module_from_spec(spec);spec.loader.exec_module(trainer)
class AccentPoolTests(unittest.TestCase):
    def test_strict(self):
        rows=[{'id':x} for x in 'abcd']
        accents=[dict(id='a',accent_status='pt_br',pt_br=.99,pt_pt=.01),
                 dict(id='b',accent_status='pt_pt',pt_br=.01,pt_pt=.99),
                 dict(id='c',accent_status='uncertain',pt_br=.5,pt_pt=.5)]
        chosen,counts=trainer.accent_pool(rows,[0,1,2],accents)
        self.assertEqual(chosen,[0])
        self.assertEqual(counts,{'pt_br':1,'pt_pt':1,'uncertain':1})
        with self.assertRaises(ValueError):trainer.accent_pool(rows,[0,1,2],accents[:-1])
        bad=[dict(r) for r in accents];bad[0]['pt_br']=.4;bad[0]['pt_pt']=.6
        with self.assertRaises(ValueError):trainer.accent_pool(rows,[0,1,2],bad)

    def test_recipe_migration_only_known_hash(self):
        name='train_flow_tts_scratch_ptbr.py'
        old={'lr':.0001,'accent_sha':'a','code_hashes':{name:trainer.LEGACY_PTBR_HASH,'data.py':'x'}}
        new={'lr':.0001,'accent_sha':'a','code_hashes':{name:'new','data.py':'x'}}
        self.assertTrue(trainer.recipe_compatible(old,new))
        self.assertFalse(trainer.recipe_compatible(old,{**new,'lr':.00005}))
        self.assertFalse(trainer.recipe_compatible(old,{**new,'accent_sha':'b'}))
        self.assertFalse(trainer.recipe_compatible({**old,'code_hashes':{name:'unknown','data.py':'x'}},new))
