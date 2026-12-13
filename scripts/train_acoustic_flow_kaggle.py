"""Kaggle conditional Mel flow trainer: frozen prior/vocoder, one or two GPUs."""
import argparse, hashlib, json, os, time
from datetime import timedelta
from pathlib import Path
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from tiny_broca.acoustic_flow import AcousticFlow
from tiny_broca.data import AnnotatedDataset, collate
from tiny_broca.modular import config_from_cache, MelVocoder
from tiny_broca.train_modular_v41 import load_model
from tiny_broca.train import check_leakage
from tiny_broca.text import frontend_fingerprint, phonemize
from tiny_broca.journal import file_hash
import soundfile as sf

class Objective(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, batch):
        return self.model.training_loss(batch)

def atomic_save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "acoustic", "vocoder", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--quality-filter", type=Path)
    p.add_argument("--init-flow", type=Path)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--seconds", type=int, default=3600)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-limit", type=int, default=16)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--noise-std", type=float, default=.05)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ode-steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if min(a.steps,a.seconds,a.batch,a.save_every,a.eval_limit,a.width,a.layers,a.ode_steps)<1 or a.lr<=0 or a.noise_std<=0:
        p.error("Invalid recipe")
    rank, local, world = (int(os.environ.get(k,d)) for k,d in (("RANK","0"),("LOCAL_RANK","0"),("WORLD_SIZE","1")))
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU accelerator")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world>1:
        dist.init_process_group("nccl",timeout=timedelta(minutes=20))
    def barrier():
        if world>1: dist.barrier()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    ready=json.loads((a.cache/"ready.json").read_text())
    if ready["identity"]["frontend"]!=frontend_fingerprint():
        raise ValueError("Frontend mismatch")
    c=config_from_cache(ready["identity"]["config"])
    feat,ann=a.cache/"features",a.cache/"annotations"
    for split in ("train","validation"):
        for f in (feat/f"{split}.jsonl",ann/f"{split}.jsonl"):
            if file_hash(f)!=ready["hashes"][str(f.relative_to(a.cache))]:
                raise ValueError(f"Manifest hash mismatch: {f}")
    tr=AnnotatedDataset(ann/"train.jsonl",c,acoustic_root=feat,cache=False)
    va=AnnotatedDataset(ann/"validation.jsonl",c,acoustic_root=feat,cache=False)
    check_leakage(tr,va)
    if tr.annotation!=va.annotation: raise ValueError("Annotation mismatch")
    excluded=set()
    if a.quality_filter:
        q=json.loads(a.quality_filter.read_text())
        if q["train_manifest_sha256"]!=file_hash(ann/"train.jsonl"):
            raise ValueError("Quality filter belongs to another manifest")
        ids=q["rejected_ids"]
        if not isinstance(ids,list) or any(not isinstance(x,str) for x in ids) or len(set(ids))!=len(ids):
            raise ValueError("Invalid quality filter")
        excluded=set(ids)
        if excluded-{str(r["id"]) for r in tr.rows if r["speaker"]=="M1"}:
            raise ValueError("Unknown rejected IDs")
    train=[i for i,r in enumerate(tr.rows) if r["speaker"]=="M1" and str(r["id"]) not in excluded]
    val=[i for i,r in enumerate(va.rows) if r["speaker"]=="M1"]
    if not train or not val: raise ValueError("Empty M1 split")
    val=[val[j*len(val)//min(a.eval_limit,len(val))] for j in range(min(a.eval_limit,len(val)))]
    recipe=dict(cache_hashes=ready["hashes"],acoustic_sha=file_hash(a.acoustic),vocoder_sha=file_hash(a.vocoder),
                filter_sha=file_hash(a.quality_filter) if a.quality_filter else None,
                init_sha=file_hash(a.init_flow) if a.init_flow else None,
                code_hashes={str(f.name):file_hash(f) for f in [Path(__file__),Path(__file__).resolve().parents[1]/"src/tiny_broca/acoustic_flow.py",Path(__file__).resolve().parents[1]/"src/tiny_broca/modular.py",Path(__file__).resolve().parents[1]/"src/tiny_broca/data.py"]},
                width=a.width,layers=a.layers,noise_std=a.noise_std,batch=a.batch,world=world,lr=a.lr,seed=a.seed,
                ode_steps=a.ode_steps,save_every=a.save_every,eval_ids=[str(va.rows[i]["id"]) for i in val])
    model=AcousticFlow(c,a.width,a.layers,a.noise_std)
    load_model(a.acoustic,"acoustic",model.prior,c)
    if a.init_flow and not a.resume:
        init=torch.load(a.init_flow,map_location="cpu",weights_only=True)
        ir=init["recipe"]
        if init["format"]!="mel-flow-v1" or init["config"]!=c.to_dict() or any(ir[k]!=recipe[k] for k in ("width","layers","noise_std","acoustic_sha","vocoder_sha")):
            raise ValueError("Incompatible pilot; use matching frozen weights and flow settings")
        model.flow.load_state_dict(init["flow"])
    model.to(device)
    opt=torch.optim.AdamW(model.flow.parameters(),lr=a.lr)
    out=a.output
    last=out/"last.pt"
    step=0; best=float("inf")
    if a.resume:
        ck=torch.load(last,map_location="cpu",weights_only=True)
        if ck["format"]!="mel-flow-kaggle-v1" or ck["recipe"]!=recipe or ck["config"]!=c.to_dict():
            raise ValueError("Resume recipe mismatch; use a new run")
        model.flow.load_state_dict(ck["flow"])
        opt.load_state_dict(ck["optimizer"])
        step=int(ck["step"]); best=float(ck["best"])
        del ck
    elif last.exists():
        raise ValueError("Existing run; use --resume or another directory")
    if rank==0:
        out.mkdir(parents=True,exist_ok=True)
        voc=MelVocoder(c)
        load_model(a.vocoder,"vocoder",voc,c)
        voc.to(device).eval().requires_grad_(False)
        print(f"Train M1 {len(train)} | holdout {len(val)} | Flow {sum(x.numel() for x in model.flow.parameters()):,} | GPUs {world} | batch/GPU {a.batch} | step {step}",flush=True)
    objective=Objective(model)
    ddp=DDP(objective,device_ids=[local],broadcast_buffers=False) if world>1 else objective
    def save(path):
        atomic_save(dict(format="mel-flow-kaggle-v1",config=c.to_dict(),recipe=recipe,
                         flow=model.flow.state_dict(),optimizer=opt.state_dict(),step=step,best=best),path)
    @torch.inference_mode()
    def evaluate():
        nonlocal best
        model.eval()
        rows=[]
        for j,i in enumerate(val):
            b=collate([va[i]],device)
            args=(b["tokens"],b["stress"],b["token_lengths"],b["speakers"])
            prior,h,p,mask,n=model.conditioning(*args,b["durations"])
            gen=torch.Generator(device=device).manual_seed(1000+j)
            flow=model.flow.sample(prior,h,p,mask,a.ode_steps,gen)*c.mel_scale+c.mel_mean
            base=prior*c.mel_scale+c.mel_mean
            target=b["mel"]
            rows.append(dict(step=step,id=str(va.rows[i]["id"]),baseline_mel=float((base-target).abs().mean()),flow_mel=float((flow-target).abs().mean())))
            if j<2:
                folder=out/f"holdout_{j+1:02d}"; folder.mkdir(exist_ok=True)
                def wav(name,y):
                    if not torch.isfinite(y).all(): raise RuntimeError("Nonfinite audio")
                    sf.write(folder/f"{name}.wav",y.flatten().cpu().numpy(),c.sample_rate,subtype="FLOAT")
                (folder/"texto.txt").write_text(va.rows[i]["text"],encoding="utf-8")
                if not (folder/"baseline_texto.wav").exists():
                    wav("original",b["wave"])
                    wav("mel_real_pitch_real",voc(target,b["prosody"][...,:2],n))
                    wav("baseline_alinhado",voc(base,p[...,:2],n))
                    bm,bp,bn=model.prior.synthesize_features(*args)
                    wav("baseline_texto",voc(bm,bp,bn))
                wav(f"flow_alinhado_{step:06d}",voc(flow,p[...,:2],n))
                fm,fp,fn=model.synthesize_features(*args,steps=a.ode_steps,generator=torch.Generator(device=device).manual_seed(1000+j))
                wav(f"flow_texto_{step:06d}",voc(fm,fp,fn))
        avg=lambda k:sum(r[k] for r in rows)/len(rows)
        value=avg("flow_mel")
        with (out/"metrics.jsonl").open("a") as f:
            for row in rows: f.write(json.dumps(row)+"\n")
        print(f"[Holdout {step}] baseline L1 {avg('baseline_mel'):.5f} | Flow L1 {value:.5f}",flush=True)
        if value<best:
            best=value; save(out/"best_mel.pt")
        save(last)
        model.train()
    if rank==0 and not a.resume: evaluate()
    barrier()
    start=time.monotonic()
    last_eval=step
    while step<a.steps:
        stop=torch.tensor(int(time.monotonic()-start>=a.seconds) if rank==0 else 0,device=device)
        if world>1: dist.broadcast(stop,0)
        if stop.item(): break
        # Same deterministic pool per update on each rank; fixed batch/GPU.
        # Similar lengths reduce padding; ranks get disjoint positions in the draw.
        rng=torch.Generator().manual_seed(a.seed+step)
        # Sample a random length-local window from the training set.
        pool=torch.randint(len(train),(a.batch*world*4,),generator=rng).tolist()
        pool.sort(key=lambda j:tr.lengths[train[j]])
        total=a.batch*world
        offset=int(torch.randint(len(pool)-total+1,(1,),generator=rng))
        chosen=pool[offset:offset+total][rank::world]
        b=collate([tr[train[j]] for j in chosen],device)
        seed=a.seed+1000003*(step+1)+rank
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        opt.zero_grad(set_to_none=True)
        loss=ddp(b)
        ok=torch.tensor(int(torch.isfinite(loss).item()),device=device)
        if world>1: dist.all_reduce(ok,op=dist.ReduceOp.MIN)
        if not ok.item(): raise RuntimeError("Nonfinite flow loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.flow.parameters(),5,error_if_nonfinite=True)
        opt.step()
        step+=1
        if step%10==0 or step==1:
            v=loss.detach().clone()
            if world>1: dist.all_reduce(v); v/=world
            if rank==0: print(f"Step {step}/{a.steps} | velocity MSE {v.item():.5f} | peak GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GiB",flush=True)
        if step%a.save_every==0:
            if rank==0: evaluate()
            barrier(); last_eval=step
    if rank==0 and step!=last_eval: evaluate()
    barrier()
    if rank==0: print(f"Finished {step} | best holdout L1 {best:.5f}",flush=True)
    if world>1: dist.destroy_process_group()

if __name__=="__main__":
    main()
