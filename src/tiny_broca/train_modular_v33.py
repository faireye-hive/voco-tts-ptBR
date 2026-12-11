"""V3.3: vocoder robustness with paired real/predicted Mel conditioning."""
import argparse
import json
import math
import os
import time
from pathlib import Path
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader

from .modular import Acoustic, MelVocoder, FORMAT, config_from_cache
from .data import AnnotatedDataset, collate
from .train import atomic_save, check_leakage
from .journal import file_hash
from .train_modular import StepBatches, crop, load_model, unwrap, PowerSpectralLoss
from .losses import Discriminators, magnitude, generator_gan_loss


class Selected(Dataset):
    def __init__(self, base, ids, minimum):
        self.base = base
        lookup = {str(r["id"]): i for i,r in enumerate(base.rows)}
        if len(set(ids)) != len(ids) or not set(ids) <= lookup.keys():
            raise ValueError("Invalid selected IDs")
        self.indices = [lookup[s] for s in ids]
        if not self.indices or any(base.rows[i]["speaker"] != "M1" or
                                   base.rows[i]["frames"] < minimum for i in self.indices):
            raise ValueError("Empty or incompatible selection")
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, item):
        return self.base[self.indices[item[0]]]


def cpu_collate(items):
    return collate(items, "cpu")


def curriculum(step, ramp, device, batch):
    # 25% permanent real-Mel anchor. Remaining examples include the current
    # endpoint and intermediate values. By ramp end, 0% real is commonplace.
    floor = max(0., 0.75*(1.-step/max(1,ramp)))
    r = torch.rand(batch,device=device)
    t = torch.rand(batch,device=device)
    alpha = torch.where(r<.25,torch.ones_like(r),
             torch.where(r<.65,torch.full_like(r,floor),floor+(1.-floor)*t))
    return alpha


@torch.no_grad()
def conditioning(ac,b,c,segment,context,alpha,pred_pitch=None,center=False):
    pred,p,_,fm,_=ac(b,0.)
    if not torch.equal(fm.sum(1),b["frame_lengths"]):
        raise ValueError("Duration mismatch")
    real=b["mel"]
    rp=b["prosody"][...,:2]
    pp=ac.hard_prosody(p)[...,:2]
    alpha=alpha.to(real).reshape(-1,1,1)
    mel=real*alpha+pred*(1.-alpha)
    if pred_pitch is None:
        # Real-only anchors use real pitch; some imperfect Mel examples receive
        # predicted pitch/voicing as they will at inference.
        pred_pitch=(torch.rand(len(real),device=real.device)<.5)&(alpha[:,0,0]<.999)
    pitch=torch.where(pred_pitch[:,None,None],pp,rp)
    crops=[]
    for i,t in enumerate(b["frame_lengths"].tolist()):
        start=(t-segment)//2 if center else int(torch.randint(t-segment+1,(1,),device=real.device))
        crops.append(crop(mel[i],pitch[i],b["wave"][i],t,start,segment,context,c.hop))
    return tuple(torch.stack(x) for x in zip(*crops))


class ArtifactLoss(torch.nn.Module):
    """Compare local energy and spectral shape, not blanket treble suppression."""
    def __init__(self,c):
        super().__init__()
        self.hop=c.hop
        self.fft=c.n_fft
        self.register_buffer("window",torch.hann_window(c.n_fft),persistent=False)
        f=torch.fft.rfftfreq(c.n_fft,1/c.sample_rate)
        self.register_buffer("high", (f>=4000)&(f<=min(10000,c.sample_rate/2)),persistent=False)

    def forward(self,fake,real):
        # Shape [B, frequency, time]. Log floor suppresses meaningless
        # contrast gradients in essentially empty spectral bins.
        p=magnitude(fake.float(),self.fft,self.hop,self.window)
        t=magnitude(real.float(),self.fft,self.hop,self.window)
        lp=p.clamp_min(1e-3).log()
        lt=t.clamp_min(1e-3).log()
        contrast=(lp.diff(dim=1)-lt.diff(dim=1)).abs().mean()
        high=(lp[:,self.high]-lt[:,self.high]).abs().mean()
        x=fake.float().reshape(len(fake),-1,self.hop)
        y=real.float().reshape(len(real),-1,self.hop)
        xr=(x.square().mean(-1)+1e-7).sqrt()
        yr=(y.square().mean(-1)+1e-7).sqrt()
        energy=(xr.log()-yr.log()).abs().mean()
        # Per-frame peak envelope: avoid extra impulses even below full scale.
        xp=x.abs().amax(-1)
        yp=y.abs().amax(-1)
        overshoot=F.relu(xp-yp-.03).square().mean()
        # Max over each frame avoids dilution by many quiet samples.
        peak=F.relu(xp-.95).square().mean()
        return {"contrast":contrast,"high":high,"energy":energy,
                "overshoot":overshoot,"peak":peak}


def synth_crop(voc,mel,pitch,segment,context,hop):
    y=voc(mel,pitch)
    return y[:,context*hop:(context+segment)*hop]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","selection","acoustic","vocoder","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--critic",type=Path)
    p.add_argument("--steps",type=int,default=4000)
    p.add_argument("--ramp",type=int,default=1500)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--segment",type=int,default=128)
    p.add_argument("--context",type=int,default=32)
    p.add_argument("--lr",type=float,default=5e-5)
    p.add_argument("--save-every",type=int,default=250)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--seed",type=int,default=20261211)
    p.add_argument("--max-seconds",type=float,default=14400)
    p.add_argument("--stop-file",type=Path)
    p.add_argument("--feature-weight",type=float,default=.5)
    p.add_argument("--contrast-weight",type=float,default=.5)
    p.add_argument("--high-weight",type=float,default=.5)
    p.add_argument("--energy-weight",type=float,default=.5)
    p.add_argument("--overshoot-weight",type=float,default=2.)
    p.add_argument("--peak-weight",type=float,default=5.)
    p.add_argument("--validation-samples",type=int,default=16)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    weights={k:getattr(a,k+"_weight") for k in ("contrast","high","energy","overshoot","peak")}
    if min(a.steps,a.ramp,a.batch,a.save_every,a.validation_samples)<1 or a.context<32 or a.segment<16:
        p.error("Invalid schedule/crop")
    if not math.isfinite(a.lr) or a.lr<=0 or any(not math.isfinite(x) or x<0 for x in [*weights.values(),a.feature_weight]):
        p.error("Invalid weights or LR")
    if a.feature_weight and not a.critic: p.error("Feature matching requires the trained critic checkpoint")
    world,rank,local=(int(os.getenv(k,d)) for k,d in (("WORLD_SIZE","1"),("RANK","0"),("LOCAL_RANK","0")))
    cuda=torch.cuda.is_available()
    device=torch.device(f"cuda:{local}" if cuda else "cpu")
    if cuda: torch.cuda.set_device(local)
    if world>1: dist.init_process_group("nccl" if cuda else "gloo",timeout=timedelta(minutes=20))
    primary=rank==0
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    ready=json.loads((a.cache/"ready.json").read_text())
    from .text import frontend_fingerprint
    if ready["identity"]["frontend"]!=frontend_fingerprint(): raise ValueError("Frontend mismatch")
    c=config_from_cache(ready["identity"]["config"])
    feat,ann=a.cache/"features",a.cache/"annotations"
    for split in ("train","validation"):
        for f in (feat/f"{split}.jsonl",ann/f"{split}.jsonl"):
            if file_hash(f)!=ready["hashes"][str(f.relative_to(a.cache))]:
                raise ValueError("Manifest mismatch")
    tr=AnnotatedDataset(ann/"train.jsonl",c,acoustic_root=feat,cache=False)
    va=AnnotatedDataset(ann/"validation.jsonl",c,acoustic_root=feat,cache=False)
    check_leakage(tr,va)
    if tr.annotation!=va.annotation: raise ValueError("Annotation mismatch")
    selection=json.loads(a.selection.read_text())
    if selection["manifest_hashes"]!={s:file_hash(ann/f"{s}.jsonl") for s in ("train","validation")}:
        raise ValueError("Selection cache mismatch")
    train=Selected(tr,selection["train_ids"],a.segment)
    groups={}
    for name,ids in selection["validation_groups"].items():
        if ids: groups[name]=Selected(va,ids,a.segment)
    if not groups: raise ValueError("No validation examples")
    ac=Acoustic(c).to(device).eval().requires_grad_(False)
    load_model(a.acoustic,"acoustic",ac,c)
    voc=MelVocoder(c).to(device)
    load_model(a.vocoder,"vocoder",voc,c)
    critic=None
    if a.feature_weight:
        state=torch.load(a.critic,map_location="cpu",weights_only=True)
        init=torch.load(a.vocoder,map_location="cpu",weights_only=True)
        if state["kind"]!="vocoder" or state["config"]!=c.to_dict() or state["step"]!=init["step"]:
            raise ValueError("Incompatible critic checkpoint")
        if state["model"].keys()!=init["model"].keys() or not all(torch.equal(state["model"][k],init["model"][k]) for k in init["model"]):
            raise ValueError("Critic and initial vocoder do not match")
        critic=Discriminators().to(device).eval().requires_grad_(False)
        critic.load_state_dict(state["critic"])
        del state,init
    spectral=PowerSpectralLoss(c.sample_rate).to(device)
    artifacts=ArtifactLoss(c).to(device)
    model=DDP(voc,device_ids=[local] if cuda else None,broadcast_buffers=False) if world>1 else voc
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,betas=(.8,.99))
    recipe={"cache_hashes":ready["hashes"],"config":c.to_dict(),"world":world,
            "selection":file_hash(a.selection),"acoustic":file_hash(a.acoustic),
            "vocoder":file_hash(a.vocoder),"critic":file_hash(a.critic) if a.critic else None,
            "lr":a.lr,"ramp":a.ramp,"batch":a.batch,"segment":a.segment,"context":a.context,
            "seed":a.seed,"feature_weight":a.feature_weight,"weights":weights,
            "validation_samples":a.validation_samples,
            "code":{n:file_hash(Path(__file__).with_name(n)) for n in
                    ("train_modular_v33.py","train_modular.py","modular.py","model.py","losses.py","data.py","config.py")}}
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    last=out/"last.pt"
    step=0
    best={}
    if a.resume:
        state=torch.load(last,map_location="cpu",weights_only=True)
        if state["recipe"]!=recipe: raise ValueError("Recipe changed; use a new run")
        voc.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step=int(state["step"])
        best=state["best"]
        if primary:
            for label,info in best.items():
                archive=out/f"best_{label}_{info['step']:06d}.pt"
                if not archive.exists(): raise FileNotFoundError(archive)
                portable=torch.load(archive,map_location="cpu",weights_only=True)
                if portable["step"]!=info["step"]: raise ValueError("Best archive mismatch")
                atomic_save(portable,out/f"best_{label}.pt")
        del state
    elif last.exists(): raise FileExistsError("Use --resume")
    if step>a.steps: raise ValueError("Target less than current step")
    if primary: print(json.dumps({"train":len(train),"validation":{k:len(v) for k,v in groups.items()},"world":world,"step":step,"weights":weights}),flush=True)

    @torch.no_grad()
    def validate(at):
        voc.eval()
        reports={}
        for name,ds in groups.items():
            ids=torch.linspace(0,len(ds)-1,min(a.validation_samples,len(ds))).round().long().tolist()
            for label,alpha,pp in (("real",1.,False),("mix75",.75,False),("pred_real_pitch",0.,False),("pred",0.,True)):
                values=[]
                for i in ids:
                    b=collate([ds[(i,0)]],device)
                    m,p,y=conditioning(ac,b,c,a.segment,a.context,torch.tensor([alpha],device=device),torch.tensor([pp],device=device),True)
                    f=synth_crop(voc,m,p,a.segment,a.context,c.hop)
                    lengths=torch.full((len(y),),y.shape[-1],device=device,dtype=torch.long)
                    st,ml=spectral(f,y,lengths)
                    ext=artifacts(f,y)
                    values.append({"stft":float(st),"audio_mel":float(ml),**{k:float(v) for k,v in ext.items()},
                                   "max_peak":float(f.abs().max()),"above_one":int((f.abs()>1.).sum())})
                report={k:sum(v[k] for v in values)/len(values) for k in values[0]}
                report["max_peak"]=max(v["max_peak"] for v in values)
                report["above_one"]=sum(v["above_one"] for v in values)
                reports[f"{name}/{label}"]=report
        voc.train()
        record={"step":at,"validation":reports}
        print(json.dumps(record,allow_nan=False),flush=True)
        with (out/"metrics.jsonl").open("a") as f: f.write(json.dumps(record,allow_nan=False)+"\n")
        return reports

    def save(at,report):
        # Track best separately for fully predicted and real conditioning.
        portable={"format":FORMAT,"kind":"vocoder","config":c.to_dict(),"step":at,"model":voc.state_dict()}
        for label in ("pred","real"):
            score=sum(v["audio_mel"] for k,v in report.items() if k.endswith("/"+label))/len(groups)
            if label not in best or score<best[label]["score"]:
                best[label]={"step":at,"score":score}
                atomic_save(portable,out/f"best_{label}_{at:06d}.pt")
                atomic_save(portable,out/f"best_{label}.pt")
        atomic_save(portable,out/"vocoder.pt")
        if at%1000==0 or at==a.steps: atomic_save(portable,out/f"vocoder_{at:06d}.pt")
        atomic_save({**portable,"recipe":recipe,"optimizer":opt.state_dict(),"best":best},last)

    if step==0 and not a.resume:
        if primary: save(0,validate(0))
        if world>1: dist.barrier()
    loader=DataLoader(train,batch_sampler=StepBatches(len(train),a.batch,rank,world,a.seed,step,a.steps),
                      num_workers=a.workers,pin_memory=cuda,collate_fn=cpu_collate,
                      persistent_workers=a.workers>0,multiprocessing_context="spawn" if a.workers else None)
    start=time.monotonic()
    start_step=step
    for b in loader:
        torch.manual_seed(a.seed+step*world+rank)
        b={k:v.to(device,non_blocking=True) for k,v in b.items()}
        alpha=curriculum(step,a.ramp,device,len(b["wave"]))
        m,p,y=conditioning(ac,b,c,a.segment,a.context,alpha)
        opt.zero_grad(set_to_none=True)
        f=synth_crop(model,m,p,a.segment,a.context,c.hop)
        lengths=torch.full((len(y),),y.shape[-1],device=device,dtype=torch.long)
        st,ml=spectral(f,y,lengths)
        extra=artifacts(f,y)
        fm=f.new_zeros(())
        if critic is not None:
            with torch.no_grad(): real_features=critic(y.float())
            _,fm=generator_gan_loss(real_features,critic(f.float()))
        loss=2*st+10*ml+sum(weights[k]*v for k,v in extra.items())+a.feature_weight*fm
        finite=torch.isfinite(loss).to(torch.int32)
        if world>1: dist.all_reduce(finite,op=dist.ReduceOp.MIN)
        if not bool(finite): raise FloatingPointError("Nonfinite loss; previous checkpoint preserved")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        finite=torch.isfinite(norm).to(torch.int32)
        if world>1: dist.all_reduce(finite,op=dist.ReduceOp.MIN)
        if not bool(finite): raise FloatingPointError("Nonfinite gradient; previous checkpoint preserved")
        opt.step()
        step+=1
        stop=(step>=a.steps or time.monotonic()-start>=a.max_seconds or
              (a.stop_file is not None and a.stop_file.exists()))
        flag=torch.tensor(int(stop),device=device)
        if world>1: dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        stop=bool(flag)
        if step%50==0 or stop:
            record={"step":step,"loss":float(loss.detach()),"stft":float(st.detach()),"audio_mel":float(ml.detach()),
                    "feature":float(fm.detach()),"alpha":float(alpha.mean()),"grad_norm":float(norm),
                    "peak":float(f.detach().abs().max()),"steps_per_second":(step-start_step)/max(time.monotonic()-start,1e-6),**{k:float(v.detach()) for k,v in extra.items()}}
            if primary: print(json.dumps(record,allow_nan=False),flush=True)
        if step%a.save_every==0 or stop:
            if primary: save(step,validate(step))
            if world>1: dist.barrier()
        if stop: break
    if world>1: dist.destroy_process_group()

if __name__=="__main__": main()
