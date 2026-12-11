"""Deterministic, conservative training-only quarantine from a complete quality scan."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from .journal import file_hash
from .quality_scan import read_rows, save_json

POLICY="auto-quarantine-v1"


def classify(row):
    """Return (severity, reasons). Soft proxies do not establish actual noise."""
    if "error" in row:
        return "hard", ["unreadable_or_invalid_features"]
    reasons=[]
    if row["rms"]<1e-5:
        reasons.append("near_silent")
    if row["clip_fraction"]>=.01:
        reasons.append("severe_clipping")
    if row["dc_offset"]>=.01 and row["dc_offset"]>=.15*row["rms"]:
        reasons.append("large_dc_offset")
    if reasons:
        return "hard",reasons
    high_mae=row["mel_mae_percentile"]>=.95
    high_floor=(row["quiet_rms_percentile"]>=.95 and
                row["quiet_to_active_db_percentile"]>=.90 and
                row["quiet_to_active_db"]>=-25.)
    elevated_clip=row["clip_fraction"]>=.001
    if high_mae and high_floor: reasons.append("high_mel_error_and_elevated_floor")
    if high_mae and elevated_clip: reasons.append("high_mel_error_and_clipping")
    if high_mae and row["text_flag"]: reasons.append("high_mel_error_and_text_flag")
    return ("suspect" if reasons else "keep"),reasons


def select(rows,max_soft_fraction=.02,max_total_fraction=.05):
    if not 0<=max_soft_fraction<=max_total_fraction<=.20:
        raise ValueError("Require 0 <= soft cap <= total cap <= 20%")
    hard=[]; soft=[]; kept=[]
    for row in rows:
        severity,reasons=classify(row)
        item={"id":str(row["id"]),"severity":severity,"reasons":reasons,
              "mel_mae":row.get("mel_mae"),"quiet_to_active_db":row.get("quiet_to_active_db"),
              "quiet_rms":row.get("quiet_rms"),"clip_fraction":row.get("clip_fraction")}
        if severity=="hard": hard.append(item)
        elif severity=="suspect": soft.append(item)
        else: kept.append(item)
    total_cap=math.floor(len(rows)*max_total_fraction)
    soft_cap=math.floor(len(rows)*max_soft_fraction)
    if len(hard)>total_cap:
        raise ValueError(f"{len(hard)} severe candidates exceed cap {total_cap}; inspect scan/cache integrity before training")
    soft.sort(key=lambda r:(-len(r["reasons"]),-r["mel_mae"],r["id"]))
    selected=soft[:min(soft_cap,total_cap-len(hard))]
    return hard+selected,soft[len(selected):]


def build(cache,scan_dir,output,max_soft_fraction=.02,max_total_fraction=.05):
    manifest=cache/"annotations/train.jsonl"
    manifest_hash=file_hash(manifest)
    ready=json.loads((cache/"ready.json").read_text())
    if ready["hashes"]["annotations/train.jsonl"]!=manifest_hash:
        raise ValueError("Training manifest hash mismatch")
    identity=json.loads((scan_dir/"scan_identity.json").read_text())
    if identity.get("manifest")!=manifest_hash or identity.get("speaker")!="M1":
        raise ValueError("Scan does not belong to this M1 training manifest")
    rows=json.loads((scan_dir/"ranked.json").read_text())
    expected={str(r["id"]) for r in read_rows(manifest) if r["speaker"]=="M1"}
    observed=[str(r["id"]) for r in rows]
    if len(set(observed))!=len(observed) or set(observed)!=expected or not expected:
        raise ValueError(f"Complete scan required: {len(set(observed))}/{len(expected)} unique training IDs")
    rejected,deferred=select(rows,max_soft_fraction,max_total_fraction)
    output.mkdir(parents=True,exist_ok=True)
    payload={"train_manifest_sha256":manifest_hash,"rejected_ids":sorted(r["id"] for r in rejected),
             "policy":POLICY,"max_soft_fraction":max_soft_fraction,"max_total_fraction":max_total_fraction,
             "scan_identity":identity,"ranked_sha256":file_hash(scan_dir/"ranked.json")}
    summary={"total":len(rows),"quarantined":len(rejected),"kept":len(rows)-len(rejected),
             "deferred_suspects":len(deferred),
             "reasons":dict(Counter(reason for r in rejected for reason in r["reasons"])),
             "policy":POLICY}
    save_json(output/"quality_filter.json",payload)
    save_json(output/"auto_summary.json",summary)
    with (output/"auto_quarantine.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["id","severity","reasons","mel_mae","quiet_to_active_db","quiet_rms","clip_fraction"])
        writer.writeheader()
        for r in rejected: writer.writerow({**r,"reasons":";".join(r["reasons"])})
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--scan-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--max-soft-fraction",type=float,default=.02)
    p.add_argument("--max-total-fraction",type=float,default=.05)
    a=p.parse_args()
    build(a.cache,a.scan_dir,a.output,a.max_soft_fraction,a.max_total_fraction)

if __name__=="__main__":
    main()
