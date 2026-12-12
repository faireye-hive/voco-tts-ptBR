import json
import tempfile
import unittest
from pathlib import Path
import torch
from tiny_broca.journal import file_hash
from tiny_broca.quality_neural import classify, finite_scores, DNS, build


def sample(id="good",**kw):
    return {"id":id,"text":"Teste","frames":200,"seconds":2.,
            "rms":.08,"clip_fraction":0.,"dc_offset":0.,"quiet_to_active_db":-40.,
            "dns_p808":4.,"dns_sig":4.,"dns_bak":4.,"dns_ovrl":4.,**kw}


class NeuralQualityTests(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(classify(sample())[0],"keep")
        self.assertEqual(classify(sample(dns_sig=2.6))[0],"reject")
        self.assertEqual(classify(sample(dns_bak=3.1),True)[0],"suspect")
        self.assertEqual(classify(sample(dns_bak=3.1,quiet_to_active_db=-20.),True)[0],"reject")
        self.assertEqual(classify(sample(dns_bak=3.1,quiet_to_active_db=-20.),False)[0],"suspect")
        self.assertEqual(classify(sample(clip_fraction=.02))[0],"hard")
        self.assertEqual(classify(sample(nis_mos=2.5))[0],"reject")

    def test_model_output_validation(self):
        self.assertEqual(finite_scores(torch.tensor([1.,2.,3.,4.]),DNS)["dns_ovrl"],4.)
        with self.assertRaises(RuntimeError):
            finite_scores(torch.tensor([1.,2.,3.,float("nan")]),DNS)
        with self.assertRaises(RuntimeError):
            finite_scores(torch.tensor([1.,2.]),DNS)

    def test_complete_scan_and_cap(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            cache=root/"cache"
            (cache/"annotations").mkdir(parents=True)
            manifest=cache/"annotations/train.jsonl"
            rows=[{"id":str(i),"speaker":"M1","frames":200} for i in range(10)]
            manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
            h=file_hash(manifest)
            (cache/"ready.json").write_text(json.dumps({"hashes":{"annotations/train.jsonl":h}}))
            scan=root/"scan"
            scan.mkdir()
            ident={"manifest":h,"speaker":"M1","cache_ready":file_hash(cache/"ready.json"),"nisqa":False,"shards":1}
            path=scan/"shard-000.json"
            recs=[sample(str(i),dns_sig=2. if i==0 else 4.) for i in range(10)]
            def write(records):
                path.write_text(json.dumps({"identity":ident,"shard":0,"limit":0,"records":records}))
            out=root/"filter"
            write(recs[:-1])
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                build(cache,scan,out)
            write(recs)
            result=build(cache,scan,out,max_fraction=.2)
            self.assertEqual(result["rejected_ids"],["0"])
            self.assertEqual(result["train_manifest_sha256"],h)
            self.assertTrue((out/"scores.parquet").is_file())
            with self.assertRaisesRegex(ValueError,"safety cap"):
                build(cache,scan,out,max_fraction=.05)
            self.assertFalse((out/"quality_filter.json").exists())
            self.assertTrue((out/"scores.csv").exists())


if __name__=="__main__":
    unittest.main()
