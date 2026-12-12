import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import torch
from torch import nn
from tiny_broca.quality_neural_v21 import Scorer,migrate,_pool,validate_snapshot


class FakeSession:
    def __init__(self,batch):
        self.batch=batch
        self.calls=[]
    def get_inputs(self):
        from types import SimpleNamespace
        return [SimpleNamespace(shape=[self.batch,4])]
    def run(self,_,inputs):
        x=inputs["input_1"]
        self.calls.append(len(x))
        return [x.sum(axis=1,keepdims=True)]


class V21Tests(unittest.TestCase):
    def test_fixed_and_dynamic_onnx(self):
        s=Scorer.__new__(Scorer)
        x=np.arange(12,dtype=np.float32).reshape(3,4)
        fixed=FakeSession(1)
        dynamic=FakeSession("batch")
        np.testing.assert_array_equal(s._run(fixed,x),s._run(dynamic,x))
        self.assertEqual(fixed.calls,[1,1,1])
        self.assertEqual(dynamic.calls,[3])
        fixed_two=FakeSession(2)
        np.testing.assert_array_equal(s._run(fixed_two,x),s._run(dynamic,x))
        self.assertEqual(fixed_two.calls,[2,2])

    def test_attention_pool_matches_reference(self):
        # Distinct sequence and channel dimensions reproduce the reported bug.
        torch.manual_seed(42)
        layer=nn.Module()
        layer.linear1=nn.Linear(12,8)
        layer.linear2=nn.Linear(8,1)
        layer.linear3=nn.Linear(12,1)
        layer.dropout=nn.Dropout(0.0)
        layer.activation=nn.ReLU()
        layer.eval()
        x=torch.randn(16,101,12)
        lengths=torch.tensor([101-i*3 for i in range(16)])
        with torch.inference_mode():
            expected=[]
            for row,n in zip(x,lengths):
                valid=row[:int(n)]
                logits=layer.linear2(layer.activation(layer.linear1(valid)))
                weights=logits.softmax(dim=0)
                expected.append(layer.linear3((weights*valid).sum(dim=0)))
            expected=torch.stack(expected)
            result=_pool(layer,x,lengths)
            self.assertEqual(result.shape,(16,1))
            torch.testing.assert_close(result,expected,atol=1e-6,rtol=1e-5)
            # Padded frames must never contribute to the pooled result.
            mask=torch.arange(x.shape[1])[None,:]>=lengths[:,None]
            changed=x.clone()
            changed[mask]=1000
            torch.testing.assert_close(_pool(layer,changed,lengths),expected,atol=1e-6,rtol=1e-5)
            if torch.cuda.is_available():
                result_gpu=_pool(layer.cuda(),x.cuda(),lengths).cpu()
                torch.testing.assert_close(result_gpu,expected,atol=1e-5,rtol=1e-4)

    def test_repartition_and_resume(self):
        rows=[{"id":str(i),"frames":100+i,"text":f"row {i}"} for i in range(8)]
        metric_keys=("dns_p808","dns_sig","dns_bak","dns_ovrl","nis_mos",
                     "nis_noise","nis_discontinuity","nis_coloration","nis_loudness")
        records={str(i):{"id":str(i),"frames":100+i,"text":f"row {i}","rms":.1,
                         **{key:3.0+i/10 for key in metric_keys}} for i in (0,1,3,6)}
        ident={"shards":3}
        with TemporaryDirectory() as d:
            out=Path(d)
            with patch("tiny_broca.quality_neural_v21.load_legacy",return_value=({},records)),patch("tiny_broca.quality_neural_v21.expected_rows",return_value=("hash",rows)):
                migrate(Path("."),[],out,ident)
                p=out/"shard-000.json"
                data=json.loads(p.read_text())
                self.assertEqual([r["id"] for r in data["records"]],["0","3","6"])
                p=out/"shard-002.json"
                data=json.loads(p.read_text())
                data["records"].append({"id":"2","frames":102,"text":"row 2","rms":.1,
                    **{key:4.0 for key in metric_keys}})
                p.write_text(json.dumps(data))
                migrate(Path("."),[],out,ident)
                combined=[r for p in out.glob("shard-*.json") for r in json.loads(p.read_text())["records"]]
                self.assertEqual({r["id"] for r in combined},set(records)|{"2"})
                for r in combined:
                    if r["id"] in records:self.assertEqual(r,records[r["id"]])

    def test_snapshot_validates_assignment_content_and_scores(self):
        ident={"shards":2}
        rows=[{"id":"a","frames":10,"text":"um"},{"id":"b","frames":12,"text":"dois"}]
        record={"id":"a","frames":10,"text":"um","rms":.1,
                **{key:3.0 for key in ("dns_p808","dns_sig","dns_bak","dns_ovrl",
                                       "nis_mos","nis_noise","nis_discontinuity",
                                       "nis_coloration","nis_loudness")}}
        snapshot={"identity":ident,"shard":0,"limit":0,"records":[record]}
        self.assertIs(validate_snapshot(snapshot,0,ident,rows),snapshot)
        for bad in (
            {**snapshot,"records":[{**record,"text":"changed"}]},
            {**snapshot,"records":[{**record,"frames":99}]},
            {**snapshot,"records":[{**record,"nis_mos":float("nan")}]},
            {**snapshot,"records":[record,record]},
        ):
            with self.assertRaises(ValueError):
                validate_snapshot(bad,0,ident,rows)


if __name__=="__main__":
    unittest.main()
