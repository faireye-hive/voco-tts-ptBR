"""Neural corpus quality scoring and reversible training-only quarantine.

Run scan in independent shards, then build from complete snapshots. Models are
inference-only and never used by the TTS trainer. No Whisper rerun.
"""
import argparse
import csv
import importlib.metadata as md
import json
import math
from collections import Counter
from pathlib import Path

from .journal import file_hash
from .quality_scan import read_rows, save_json, signal_metrics

POLICY="neural-quality-v2"
DNS=("dns_p808","dns_sig","dns_bak","dns_ovrl")
NIS=("nis_mos","nis_noise","nis_discontinuity","nis_coloration","nis_loudness")
DEFAULT_CUTOFFS={"dns_ovrl":2.5,"dns_sig":2.8,"dns_bak":2.8,"nis_mos":2.8}


def expected_rows(cache):
    manifest=cache/"annotations/train.jsonl"
    ready=json.loads((cache/"ready.json").read_text())
    h=file_hash(manifest)
    if ready["hashes"]["annotations/train.jsonl"]!=h:
        raise ValueError("Training manifest hash mismatch")
    rows=[r for r in read_rows(manifest) if r["speaker"]=="M1"]
    if not rows or len({str(r["id"]) for r in rows})!=len(rows):
        raise ValueError("Empty or duplicate M1 manifest")
    return h,rows


def identity(cache,nisqa,shards):
    h,_=expected_rows(cache)
    ready=json.loads((cache/"ready.json").read_text())
    return {"manifest":h,"feature_manifest":ready["hashes"]["features/train.jsonl"],
            "cache_ready":file_hash(cache/"ready.json"),"speaker":"M1",
            "scanner":file_hash(Path(__file__)),"signal_scanner":file_hash(Path(__file__).with_name("quality_scan.py")),
            "nisqa":nisqa,"shards":shards,"dns_personalized":False,
            "versions":{p:md.version(p) for p in ("torch","torchmetrics","librosa","onnxruntime")}}


def finite_scores(values,names):
    values=values.detach().cpu().reshape(-1).tolist()
    if len(values)!=len(names) or not all(math.isfinite(v) for v in values):
        raise RuntimeError("Quality model returned invalid scores; stop rather than reject audio")
    return dict(zip(names,map(float,values)))


def scan(cache,output,shard=0,shards=1,threads=2,nisqa=False,limit=0,save_every=50):
    import torch
    from .data import AnnotatedDataset
    from .modular import config_from_cache
    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dns
    if nisqa:
        from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment as nis
    if not 0<=shard<shards or min(threads,save_every)<1 or limit<0:
        raise ValueError("Invalid shard/threads/limit")
    torch.set_num_threads(threads)
    ident=identity(cache,nisqa,shards)
    manifest_hash,rows=expected_rows(cache)
    ready=json.loads((cache/"ready.json").read_text())
    if file_hash(cache/"features/train.jsonl")!=ident["feature_manifest"]:
        raise ValueError("Feature manifest hash mismatch")
    c=config_from_cache(ready["identity"]["config"])
    ds=AnnotatedDataset(cache/"annotations/train.jsonl",c,acoustic_root=cache/"features",cache=False)
    lookup={str(r["id"]):i for i,r in enumerate(ds.rows)}
    assigned=rows[shard::shards]
    if limit: assigned=assigned[:limit]
    expected={str(r["id"]) for r in assigned}
    output.mkdir(parents=True,exist_ok=True)
    path=output/f"shard-{shard:03d}.json"
    header={"identity":ident,"shard":shard,"limit":limit}
    records=[]
    if path.exists():
        old=json.loads(path.read_text())
        if any(old.get(k)!=v for k,v in header.items()):
            raise ValueError("Snapshot identity changed: choose new output directory")
        records=old["records"]
    done={r["id"] for r in records}
    if len(done)!=len(records) or not done<=expected:
        raise ValueError("Unexpected or duplicate snapshot IDs")
    def snapshot():
        save_json(path,{**header,"records":records})
    with torch.inference_mode():
        for row in assigned:
            key=str(row["id"])
            if key in done: continue
            # I/O, alignment or model errors abort; never silently label a
            # failed inference or a broken mount as a bad audio sample.
            sample=ds[lookup[key]]
            wave=sample["wave"].float().contiguous()
            rec={"id":key,"text":str(row.get("text","")),"frames":int(row["frames"]),
                 "seconds":wave.numel()/c.sample_rate}
            rec.update(signal_metrics(wave,c.hop))
            # Near-silent files are objectively unusable; skip neural model.
            if rec["rms"]>=1e-5:
                rec.update(finite_scores(dns(wave,fs=c.sample_rate,personalized=False,
                    device="cpu",num_threads=threads,cache_session=True),DNS))
                if nisqa:
                    rec.update(finite_scores(nis(wave,fs=c.sample_rate),NIS))
            records.append(rec)
            done.add(key)
            if len(records)%save_every==0:
                snapshot()
                print(f"Shard {shard}: {len(records)}/{len(assigned)}",flush=True)
    snapshot()
    print(f"Shard {shard}: {len(records)}/{len(assigned)} complete",flush=True)


def classify(r,strict=False,cutoffs=None):
    """Hard signal defects and absolute neural thresholds; no forced percentile quota."""
    if r["rms"]<1e-5: return "hard",["near_silent"]
    if r["clip_fraction"]>=.01: return "hard",["severe_clipping"]
    if r["dc_offset"]>=.01 and r["dc_offset"]>=.15*r["rms"]:
        return "hard",["large_dc_offset"]
    # Score dimensions are correlated; do not treat them as independent votes.
    cuts=DEFAULT_CUTOFFS if cutoffs is None else cutoffs
    severe=[]
    if r["dns_ovrl"]<cuts["dns_ovrl"]: severe.append("dns_overall_severe")
    if r["dns_sig"]<cuts["dns_sig"]: severe.append("dns_voice_severe")
    if r["dns_bak"]<cuts["dns_bak"]: severe.append("dns_background_severe")
    if r.get("nis_mos",5.)<cuts["nis_mos"]: severe.append("nisqa_severe")
    if severe: return "reject",severe
    soft=[]
    if r["dns_ovrl"]<3.2: soft.append("dns_overall_low")
    if r["dns_sig"]<3.5: soft.append("dns_voice_low")
    if r["dns_bak"]<3.5: soft.append("dns_background_low")
    if r.get("nis_mos",5.)<3.5: soft.append("nisqa_low")
    if r["clip_fraction"]>=.001: soft.append("clipping")
    if r["quiet_to_active_db"]>=-25.: soft.append("elevated_floor_proxy")
    # Strict excludes moderate model scores only when accompanied by
    # additional evidence (not two correlated DNSMOS dimensions alone).
    dns_low=any(x.startswith("dns_") for x in soft)
    support=any(x in soft for x in ("nisqa_low","clipping","elevated_floor_proxy"))
    if strict and dns_low and support: return "reject",soft
    return ("suspect" if soft else "keep"),soft


def build(cache,scan_dir,output,base_filter=None,strict=False,max_fraction=.20,dns_ovrl=2.5,dns_sig=2.8,dns_bak=2.8,nis_mos=2.8):
    import pandas as pd
    cuts={"dns_ovrl":dns_ovrl,"dns_sig":dns_sig,"dns_bak":dns_bak,"nis_mos":nis_mos}
    if any(not math.isfinite(v) or not 1<=v<=5 for v in cuts.values()):
        raise ValueError("Cutoffs must be between 1 and 5")
    if not 0<max_fraction<=1:
        raise ValueError("max_fraction must be in (0,1]")
    manifest,rows=expected_rows(cache)
    expected={str(r["id"]) for r in rows}
    files=sorted(scan_dir.glob("shard-*.json"))
    if not files: raise ValueError("No snapshots")
    data=[json.loads(p.read_text()) for p in files]
    ident=data[0]["identity"]
    if ident["manifest"]!=manifest or ident["speaker"]!="M1" or ident["cache_ready"]!=file_hash(cache/"ready.json"):
        raise ValueError("Wrong dataset")
    if len(data)!=ident["shards"] or {x["shard"] for x in data}!=set(range(ident["shards"])):
        raise ValueError("All shards are required")
    records=[]
    for x in data:
        if x["identity"]!=ident or x["limit"]:
            raise ValueError("Mixed identities or incomplete smoke scan")
        ids=[r["id"] for r in x["records"]]
        want={str(r["id"]) for r in rows[x["shard"]::ident["shards"]]}
        if set(ids)!=want or len(ids)!=len(want):
            raise ValueError(f"Incomplete shard {x['shard']}: {len(ids)}/{len(want)}")
        records.extend(x["records"])
    base=set()
    if base_filter:
        old=json.loads(base_filter.read_text())
        if old["train_manifest_sha256"]!=manifest: raise ValueError("Wrong base filter")
        base=set(old["rejected_ids"])
        if not base<=expected: raise ValueError("Unknown base IDs")
    report=[]
    for r in records:
        if r["rms"]>=1e-5:
            keys=DNS+(NIS if ident["nisqa"] else ())
            if not all(k in r and math.isfinite(r[k]) for k in keys):
                raise ValueError("Missing or invalid neural score")
        status,reasons=classify(r,strict,cuts)
        if r["id"] in base:
            status="hard" if status=="hard" else "reject"
            reasons=sorted(set(reasons+["existing_filter"]))
        report.append({**r,"status":status,"reasons":";".join(reasons)})
    rejected=sorted(r["id"] for r in report if r["status"] in ("hard","reject"))
    output.mkdir(parents=True,exist_ok=True)
    # Invalidate a stale export if a different build is attempted here.
    (output/"quality_filter.json").unlink(missing_ok=True)
    report.sort(key=lambda r:(0 if r["status"] in ("hard","reject") else 1 if r["status"]=="suspect" else 2,
                              r.get("dns_ovrl",0.),r["id"]))
    df=pd.DataFrame(report)
    df.to_parquet(output/"scores.parquet",index=False)
    df.to_csv(output/"scores.csv",index=False)
    eligible={str(r["id"]) for r in rows if r["frames"]>=128}
    summary={"total":len(expected),"rejected":len(rejected),"kept":len(expected)-len(rejected),
        "eligible_128_frames":len(eligible),"eligible_rejected":len(eligible&set(rejected)),
        "suspects":sum(r["status"]=="suspect" for r in report),"existing_filter":len(base),
        "strict":strict,"cutoffs":cuts,"max_fraction":max_fraction,"reasons":dict(Counter(k for r in report if r["status"] in ("hard","reject") for k in r["reasons"].split(";") if k))}
    save_json(output/"summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    # Report is always available, but do not export an unexpectedly large
    # quarantine without an explicit cap increase. No quota is filled.
    if len(rejected)>math.floor(len(expected)*max_fraction) or len(eligible&set(rejected))>math.floor(len(eligible)*max_fraction):
        raise ValueError("Quarantine exceeds safety cap. Review report before deliberately increasing cap.")
    payload={"train_manifest_sha256":manifest,"rejected_ids":rejected,
             "policy":POLICY,"strict":strict,"cutoffs":cuts,"max_fraction":max_fraction,
             "scan_identity":ident,"base_filter_sha256":file_hash(base_filter) if base_filter else None}
    save_json(output/"quality_filter.json",payload)
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("scan")
    a.add_argument("--cache",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--shard",type=int,default=0)
    a.add_argument("--shards",type=int,default=1)
    a.add_argument("--threads",type=int,default=2)
    a.add_argument("--nisqa",action="store_true")
    a.add_argument("--limit",type=int,default=0)
    a.add_argument("--save-every",type=int,default=50)
    b=sub.add_parser("build")
    b.add_argument("--cache",type=Path,required=True)
    b.add_argument("--scan-dir",type=Path,required=True)
    b.add_argument("--output",type=Path,required=True)
    b.add_argument("--base-filter",type=Path)
    b.add_argument("--strict",action="store_true")
    b.add_argument("--max-fraction",type=float,default=.20)
    for key,value in DEFAULT_CUTOFFS.items():
        b.add_argument("--"+key.replace("_","-"),type=float,default=value)
    args=vars(p.parse_args())
    mode=args.pop("mode")
    (scan if mode=="scan" else build)(**args)


if __name__=="__main__":
    main()
