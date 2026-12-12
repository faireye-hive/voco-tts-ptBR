import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from tiny_broca.quality_neural_v21 import Scorer,migrate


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

    def test_repartition_and_resume(self):
        rows=[{"id":str(i)} for i in range(8)]
        records={str(i):{"id":str(i),"dns_sig":3.0+i/10} for i in (0,1,3,6)}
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
                data["records"].append({"id":"2","dns_sig":4.0})
                p.write_text(json.dumps(data))
                migrate(Path("."),[],out,ident)
                combined=[r for p in out.glob("shard-*.json") for r in json.loads(p.read_text())["records"]]
                self.assertEqual({r["id"] for r in combined},set(records)|{"2"})
                for r in combined:
                    if r["id"] in records:self.assertEqual(r,records[r["id"]])


if __name__=="__main__":
    unittest.main()
