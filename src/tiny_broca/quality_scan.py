"""Read-only training-corpus audit. Scores are review hints, not noise labels."""
import argparse
import csv
import json
import math
from pathlib import Path

import torch
from .data import AnnotatedDataset, collate
from .journal import file_hash
from .modular import Acoustic, config_from_cache
from .train_modular_v3 import load_model

def signal_metrics(wave, hop):
    x=wave.float().reshape(-1,hop)
    rms=x.square().mean(-1).sqrt()
    q=torch.quantile(rms,torch.tensor([.1,.95],device=x.device))
    floor=float(q[0])
    active=float(q[1])
    return {"rms":float(wave.float().square().mean().sqrt()),
            "peak":float(wave.abs().max()),
            "clip_fraction":float((wave.abs()>=.999).float().mean()),
            "quiet_to_active_db":20*math.log10(max(floor,1e-8)/max(active,1e-8)),
            "quiet_rms":floor,"active_rms":active,
            "dc_offset":float(wave.float().mean().abs())}

def text_flags(text):
    import re
    return bool(re.search(r"\b(?:na a|no o|à a|ao o|da a|do o|de de)\b",text.lower()))

def rank_rows(rows):
    # Rank independent proxies within the corpus; a single unusual metric
    # can trigger review. Noise ratio is NOT SNR and cannot prove corruption.
    good=[r for r in rows if "error" not in r]
    keys=("mel_mae","quiet_to_active_db","quiet_rms","clip_fraction","dc_offset")
    for r in good: r["review_score"]=0.
    for key in keys:
        subset=[r for r in good if r.get(key) is not None]
        subset.sort(key=lambda r:r[key])
        # Equal values receive the same percentile (important for zero clipping).
        i=0
        while i<len(subset):
            j=i+1
            while j<len(subset) and subset[j][key]==subset[i][key]: j+=1
            percentile=(i+j-1)/2/max(len(subset)-1,1)
            for r in subset[i:j]:
                r[key+"_percentile"]=percentile
                r["review_score"]=max(r["review_score"],percentile)
            i=j
    for r in rows:
        if "error" in r: r["review_score"]=2.
        elif r["text_flag"] or r["rms"]<1e-5: r["review_score"]=max(1.,r["review_score"])
    return sorted(rows,key=lambda r:(-r["review_score"],-r.get("mel_mae",0.),r["id"]))

def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]

def save_json(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def scan(cache,checkpoint,output,device="cpu",speaker="M1",limit=0):
    torch.set_num_threads(2)
    output.mkdir(parents=True,exist_ok=True)
    ready=json.loads((cache/"ready.json").read_text())
    c=config_from_cache(ready["identity"]["config"])
    manifest=cache/"annotations/train.jsonl"
    assert file_hash(manifest)==ready["hashes"]["annotations/train.jsonl"]
    ds=AnnotatedDataset(manifest,c,acoustic_root=cache/"features",cache=False)
    identity={"manifest":file_hash(manifest),"checkpoint":file_hash(checkpoint),
              "scanner":file_hash(Path(__file__)),"speaker":speaker}
    meta=output/"scan_identity.json"
    journal=output/"scan.jsonl"
    if meta.exists():
        if json.loads(meta.read_text())!=identity: raise ValueError("Scan identity changed; choose a new output")
    else:
        if journal.exists(): raise ValueError("Journal without identity")
        save_json(meta,identity)
    # A power loss may leave a partial last record. Repair only that record.
    rows=[]
    if journal.exists():
        lines=journal.read_bytes().splitlines(keepends=True)
        for i,line in enumerate(lines):
            try: rows.append(json.loads(line))
            except (ValueError,UnicodeError):
                if i!=len(lines)-1: raise
                journal.write_bytes(b"".join(lines[:i]))
        if lines and journal.stat().st_size and not journal.read_bytes().endswith(b"\n"):
            with journal.open("ab") as f: f.write(b"\n")
    done={r["id"] for r in rows}
    if len(done)!=len(rows): raise ValueError("Duplicate journal IDs")
    ids=[i for i,r in enumerate(ds.rows) if r["speaker"]==speaker]
    if limit: ids=ids[:limit]
    model=Acoustic(c).to(device).eval()
    load_model(checkpoint,"acoustic",model,c)
    with journal.open("a",encoding="utf-8") as f,torch.inference_mode():
        for i in ids:
            row=ds.rows[i]; ident=str(row["id"])
            if ident in done: continue
            record={"id":ident,"text":str(row.get("text","")),"frames":row["frames"],
                    "text_flag":text_flags(str(row.get("text","")))}
            try:
                sample=ds[i]
                record.update(signal_metrics(sample["wave"],c.hop))
            except (ValueError,FileNotFoundError,OSError) as e:
                record["error"]=str(e)
            if "error" not in record:
                b=collate([sample],device)
                pred,_,_,mask,_=model(b,0.)
                mae=((pred-b["mel"]).abs().mean(-1)*mask).sum()/mask.sum().clamp_min(1)
                if not torch.isfinite(mae): raise RuntimeError("Nonfinite model output; stop scan")
                record["mel_mae"]=float(mae)
            f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n"); f.flush()
            rows.append(record);done.add(ident)
            if len(done)%100==0: print("Scanned",len(done),"/",len(ids),flush=True)
    ranked=rank_rows(rows)
    save_json(output/"ranked.json",ranked)
    fields=sorted({k for row in ranked for k in row})
    with (output/"ranked.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(ranked)
    print("Audit complete",len(rows),"records; original cache unchanged",flush=True)
    return ranked

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--speaker",default="M1")
    p.add_argument("--limit",type=int,default=0,help="0 scans all training rows")
    a=p.parse_args()
    if a.limit<0: p.error("limit must be nonnegative")
    scan(a.cache,a.checkpoint,a.output,a.device,a.speaker,a.limit)
if __name__=="__main__": main()
