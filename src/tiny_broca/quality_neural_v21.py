"""Faster quality audit; TorchMetrics 1.7.4 reference preprocessing retained.

DNSMOS windows are evaluated in batches when ONNX supports it. NISQA batches
contain individually segmented utterances with true lengths, not padded audio.
The two GPU-only forward adaptations keep CPU lengths for pack_padded_sequence
and construct attention masks on the tensor's device.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from .quality_neural import DNS,NIS,identity,expected_rows,finite_scores,classify
from .quality_scan import save_json,signal_metrics
from .journal import file_hash
from .modular import config_from_cache
from .data import AnnotatedDataset

OLD_SCANNER="58db64c8c852c3f650f6f391323aa35b4c8dc4b82f3622024695f88669fd9b20"
SCORE_KEYS=DNS+NIS


def make_identity(cache,shards,backend,batch,threads):
    import importlib.metadata as md
    import onnxruntime as ort
    if md.version("torchmetrics")!="1.7.4" or md.version("librosa")!="0.11.0":
        raise RuntimeError("V2.1 requires TorchMetrics 1.7.4 and librosa 0.11.0")
    # The legacy identity function requires the CPU package metadata even
    # when ONNX CUDA is installed instead. Construct equivalent fields.
    manifest,_=expected_rows(cache)
    ready=json.loads((cache/"ready.json").read_text())
    return {"manifest":manifest,"feature_manifest":ready["hashes"]["features/train.jsonl"],
        "cache_ready":file_hash(cache/"ready.json"),"speaker":"M1","nisqa":True,
        "shards":shards,"dns_personalized":False,"scanner":file_hash(Path(__file__)),
        "signal_scanner":file_hash(Path(__file__).with_name("quality_scan.py")),
        "legacy_scanner":file_hash(Path(__file__).with_name("quality_neural.py")),
        "versions":{"torch":torch.__version__,"torchmetrics":md.version("torchmetrics"),
                    "librosa":md.version("librosa"),"onnxruntime":ort.__version__},
        "backend":backend,"batch":batch,"threads":threads,"implementation":"quality-v21"}


def dataset(cache):
    ready=json.loads((cache/"ready.json").read_text())
    if file_hash(cache/"features/train.jsonl")!=ready["hashes"]["features/train.jsonl"]:
        raise ValueError("Feature manifest hash mismatch")
    cfg=config_from_cache(ready["identity"]["config"])
    ds=AnnotatedDataset(cache/"annotations/train.jsonl",cfg,acoustic_root=cache/"features",cache=False)
    return cfg,ds,{str(r["id"]):i for i,r in enumerate(ds.rows)}


def _attention(self,src,n_wins):
    mask=torch.arange(src.shape[0],device=src.device)[None,:]<n_wins.to(src.device)[:,None]
    src2=self.self_attn(src,src,src,key_padding_mask=~mask)[0]
    src=self.norm1(src+self.dropout1(src2))
    src2=self.linear2(self.dropout(self.activation(self.linear1(src))))
    return self.norm2(src+self.dropout2(src2)),n_wins


def _pool(self,x,n_wins):
    att=self.linear2(self.dropout(self.activation(self.linear1(x)))).transpose(2,1)
    mask=torch.arange(att.shape[2],device=x.device)[None,:]<n_wins.to(x.device)[:,None]
    att=att.masked_fill(~mask.unsqueeze(1),float("-inf"))
    # Attention weights [B,1,T] pool the original features [B,T,C].
    weights=torch.softmax(att,dim=2)
    return self.linear3(torch.bmm(weights,x).squeeze(1))


class Scorer:
    def __init__(self,device="cpu",threads=2,dns_cuda=False):
        import importlib
        import onnxruntime as ort
        self.d=importlib.import_module("torchmetrics.functional.audio.dnsmos")
        self.n=importlib.import_module("torchmetrics.functional.audio.nisqa")
        self.device=torch.device(device)
        self.dns_device=self.device if dns_cuda else torch.device("cpu")
        if dns_cuda and (self.device.type!="cuda" or "CUDAExecutionProvider" not in ort.get_available_providers()):
            raise RuntimeError("DNSMOS CUDA requested but CUDAExecutionProvider unavailable")
        if self.device.type=="cuda":
            torch.cuda.set_device(self.device)
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        torch.set_num_threads(threads)
        # Load/download sequentially in benchmark before worker launch.
        self.sig=self.d._cached_load_session(f"{self.d.DNSMOS_DIR}/DNSMOS/sig_bak_ovr.onnx",self.dns_device,threads)
        self.p808=self.d._cached_load_session(f"{self.d.DNSMOS_DIR}/DNSMOS/model_v8.onnx",self.dns_device,threads)
        if dns_cuda and any("CUDAExecutionProvider" not in x.get_providers() for x in (self.sig,self.p808)):
            raise RuntimeError("ONNX failed to activate CUDA")
        self.model,self.args=self.n._load_nisqa_model()
        self.model.eval().to(self.device)
        if self.device.type=="cuda":
            for mod in self.model.modules():
                if isinstance(mod,self.n._SelfAttentionLayer):
                    mod.forward=MethodType(_attention,mod)
                elif isinstance(mod,self.n._PoolAttFF):
                    mod.forward=MethodType(_pool,mod)

    def _run(self,session,x):
        # Some published ONNX graphs have a fixed batch=1.
        dim=session.get_inputs()[0].shape[0]
        if isinstance(dim,int) and dim==1:
            return np.concatenate([session.run(None,{"input_1":z[None]})[0] for z in x],axis=0)
        if isinstance(dim,int) and dim!=len(x):
            raise RuntimeError(f"Unsupported fixed ONNX batch {dim}")
        return session.run(None,{"input_1":x})[0]

    def dns_batch(self,waves,sr):
        d=self.d
        segments=[]; owners=[]
        for i,w in enumerate(waves):
            audio=w.cpu().numpy()
            if sr!=d.SAMPLING_RATE:
                audio=d.librosa.resample(audio,orig_sr=sr,target_sr=d.SAMPLING_RATE)
            length=int(d.INPUT_LENGTH*d.SAMPLING_RATE)
            while audio.shape[-1]<length: audio=np.concatenate((audio,audio))
            hops=int(np.floor(audio.shape[-1]/d.SAMPLING_RATE)-d.INPUT_LENGTH)+1
            count=0
            for k in range(hops):
                seg=audio[int(k*d.SAMPLING_RATE):int((k+d.INPUT_LENGTH)*d.SAMPLING_RATE)]
                if len(seg)<length: continue
                segments.append(seg.astype("float32"));owners.append(i);count+=1
            if not count: raise RuntimeError("Reference DNSMOS produced no valid windows")
        result=[[] for _ in waves]
        # Bound ONNX memory, preserve the reference per-window preprocessing.
        for start in range(0,len(segments),16):
            x=np.stack(segments[start:start+16])
            # Per-window preprocessing avoids changing librosa reduction order.
            m=np.concatenate([d._audio_melspec(z[None,:-160]) for z in x],axis=0).astype("float32")
            pred=d._polyfit_val(np.concatenate([self._run(self.p808,m),self._run(self.sig,x)],axis=-1,dtype="float64"),False)
            for owner,row in zip(owners[start:start+16],pred):
                result[owner].append(row)
        return torch.from_numpy(np.stack([np.mean(x,axis=0) for x in result]))

    def nis_batch(self,waves,sr):
        windows=[];lengths=[]
        for w in waves:
            mel=self.n._get_librosa_melspec(w.cpu().numpy()[None],sr,self.args)
            x,n=self.n._segment_specs(torch.from_numpy(mel),self.args)
            n=int(n);windows.append(x[0,:n]);lengths.append(n)
        # Only feature windows are padded. The model masks all padded windows.
        padded=torch.nn.utils.rnn.pad_sequence(windows,batch_first=True).to(self.device)
        with torch.inference_mode():
            return self.model(padded,torch.tensor(lengths,dtype=torch.long)).cpu()

    def __call__(self,waves,sr):
        if not waves: return []
        dns=self.dns_batch(waves,sr)
        nis=self.nis_batch(waves,sr)
        return [{**finite_scores(a,DNS),**finite_scores(b,NIS)} for a,b in zip(dns,nis)]


def load_legacy(cache,paths):
    manifest,rows=expected_rows(cache)
    want={str(r["id"]):r for r in rows}
    snapshots=[json.loads(Path(p).read_text()) for p in paths]
    old=snapshots[0]["identity"]
    ready=json.loads((cache/"ready.json").read_text())
    if (old["manifest"]!=manifest or old["cache_ready"]!=file_hash(cache/"ready.json")
        or old["feature_manifest"]!=ready["hashes"]["features/train.jsonl"]
        or old["scanner"]!=OLD_SCANNER or old["speaker"]!="M1" or not old["nisqa"]
        or old["dns_personalized"] or old["versions"]["torchmetrics"]!="1.7.4"
        or old["versions"]["librosa"]!="0.11.0"
        or old["signal_scanner"]!=file_hash(Path(__file__).with_name("quality_scan.py"))):
        raise ValueError("Legacy snapshot incompatible with V2.1")
    if len(snapshots)!=old["shards"] or {s["shard"] for s in snapshots}!=set(range(old["shards"])):
        raise ValueError("Need all legacy shards (partial records allowed)")
    records={}
    for s in snapshots:
        if s["identity"]!=old or s["limit"]: raise ValueError("Mixed snapshot identities")
        assigned={str(r["id"]) for r in rows[s["shard"]::old["shards"]]}
        for r in s["records"]:
            key=r["id"]
            if key not in assigned or key in records or int(r["frames"])!=want[key]["frames"] or r["text"]!=str(want[key].get("text","")):
                raise ValueError("Invalid legacy record ID/text/frames")
            if r["rms"]>=1e-5 and not all(k in r and math.isfinite(r[k]) for k in SCORE_KEYS):
                raise ValueError("Incomplete legacy neural scores")
            records[key]=r
    return old,records


def migrate(cache,paths,output,ident):
    old,records=load_legacy(cache,paths)
    _,rows=expected_rows(cache)
    output.mkdir(parents=True,exist_ok=True)
    for shard in range(ident["shards"]):
        assigned=[str(r["id"]) for r in rows[shard::ident["shards"]]]
        path=output/f"shard-{shard:03d}.json"
        header={"identity":ident,"shard":shard,"limit":0}
        if path.exists():
            current=json.loads(path.read_text())
            if any(current[k]!=v for k,v in header.items()): raise ValueError("V2.1 identity changed")
            byid={r["id"]:r for r in current["records"]}
            if len(byid)!=len(current["records"]) or not set(byid)<=set(assigned):
                raise ValueError("Invalid V2.1 snapshot")
        else: byid={}
        for key in assigned:
            if key in records:
                if key in byid and byid[key]!=records[key]: raise ValueError("Migration conflicts with existing score")
                byid[key]=records[key]
        save_json(path,{**header,"records":[byid[k] for k in assigned if k in byid]})
    print("Imported legacy scores without recalculating:",len(records),flush=True)


def benchmark(cache,paths,device,threads,batch,dns_cuda=False,n=24,tolerance=.03):
    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dns
    from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment as nis
    cfg,ds,lookup=dataset(cache)
    _,records=load_legacy(cache,paths)
    ranked=sorted((r for r in records.values() if r["rms"]>=1e-5),key=lambda r:(r["seconds"],r["id"]))
    if not ranked: raise ValueError("No scored legacy audio")
    picks={r["id"]:r for r in [ranked[i] for i in np.linspace(0,len(ranked)-1,min(n,len(ranked))).round().astype(int)]}
    # Include poor and high quality scores as well as duration quantiles.
    picks.update({r["id"]:r for k in ("dns_ovrl","nis_mos") for r in
                  sorted(ranked,key=lambda r:r[k])[:3]+sorted(ranked,key=lambda r:r[k])[-3:]})
    chosen=list(picks.values())
    waves=[ds[lookup[r["id"]]]["wave"].float().contiguous() for r in chosen]
    torch.set_num_threads(threads)
    def reference(w):
        return {**finite_scores(dns(w,fs=cfg.sample_rate,personalized=False,device="cpu",num_threads=threads),DNS),
                **finite_scores(nis(w,fs=cfg.sample_rate),NIS)}
    reference(waves[0])
    t=time.perf_counter()
    refs=[reference(w) for w in waves]
    oldtime=time.perf_counter()-t
    fast=Scorer(device,threads,dns_cuda)
    fast(waves[:min(batch,len(waves))],cfg.sample_rate)
    t=time.perf_counter()
    result=[]
    for i in range(0,len(waves),batch): result.extend(fast(waves[i:i+batch],cfg.sample_rate))
    if fast.device.type=="cuda": torch.cuda.synchronize(fast.device)
    newtime=time.perf_counter()-t
    err={k:max(abs(a[k]-b[k]) for a,b in zip(refs,result)) for k in SCORE_KEYS}
    history={k:max(abs(a[k]-b[k]) for a,b in zip(chosen,result)) for k in SCORE_KEYS}
    flips=sum(classify(a,True)[0]!=classify({**a,**b},True)[0] or
              classify(a,False)[0]!=classify({**a,**b},False)[0] for a,b in zip(chosen,result))
    report={"samples":len(waves),"reference_seconds":oldtime,"fast_seconds":newtime,
        "speedup":oldtime/newtime,"max_delta_reference":err,"max_delta_legacy":history,
        "classification_flips":flips,"tolerance":tolerance}
    print(json.dumps(report,indent=2),flush=True)
    if max(*err.values(),*history.values())>tolerance or flips:
        raise RuntimeError("Parity gate failed; retain V2 or use CPU reference settings")
    return report


def scan(cache,output,ident,shard,device,dns_cuda=False):
    cfg,ds,lookup=dataset(cache)
    _,rows=expected_rows(cache)
    assigned=rows[shard::ident["shards"]]
    header={"identity":ident,"shard":shard,"limit":0}
    path=output/f"shard-{shard:03d}.json"
    old=json.loads(path.read_text())
    if any(old[k]!=v for k,v in header.items()): raise ValueError("Snapshot mismatch")
    records=old["records"]
    done={r["id"] for r in records}
    if len(done)!=len(records) or not done<={str(r["id"]) for r in assigned}: raise ValueError("Invalid snapshot")
    remaining=[r for r in assigned if str(r["id"]) not in done]
    scorer=Scorer(device,ident["threads"],dns_cuda)
    batch=ident["batch"]
    t=time.monotonic();initial=len(records);last=initial
    for i in range(0,len(remaining),batch):
        group=remaining[i:i+batch]
        out=[];waves=[];indices=[]
        for row in group:
            wave=ds[lookup[str(row["id"])]]["wave"].float().contiguous()
            rec={"id":str(row["id"]),"text":str(row.get("text","")),"frames":int(row["frames"]),
                 "seconds":wave.numel()/cfg.sample_rate,**signal_metrics(wave,cfg.hop)}
            if rec["rms"]>=1e-5: indices.append(len(out));waves.append(wave)
            out.append(rec)
        for j,score in zip(indices,scorer(waves,cfg.sample_rate)): out[j].update(score)
        records.extend(out)
        if len(records)-last>=50 or i+batch>=len(remaining):
            save_json(path,{**header,"records":records})
            last=len(records)
            rate=(last-initial)/max(time.monotonic()-t,1e-6)
            print(f"Shard {shard}: {last}/{len(assigned)} | {rate:.2f} audio/s | ETA {(len(assigned)-last)/rate/60:.1f} min",flush=True)
    print(f"Shard {shard}: {len(records)}/{len(assigned)} complete",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--identity",type=Path,required=True)
    p.add_argument("--shard",type=int,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--dns-cuda",action="store_true")
    a=p.parse_args()
    ident=json.loads(a.identity.read_text())
    expected=make_identity(a.cache,ident["shards"],ident["backend"],ident["batch"],ident["threads"])
    if any(ident[k]!=v for k,v in expected.items()): raise ValueError("Runtime identity changed")
    scan(a.cache,a.output,ident,a.shard,a.device,a.dns_cuda)


if __name__=="__main__":
    main()
