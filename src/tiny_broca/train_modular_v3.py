"""V3 acoustic-only training through a frozen vocoder; launch via torchrun."""
import argparse
import hashlib
import json
import math
import os
import time
import subprocess
from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from .modular import Acoustic, MelVocoder, FORMAT, config_from_cache, count_parameters
from .data import AnnotatedDataset, collate, continuous_pitch
from .losses import Discriminators, SpectralLoss, magnitude, discriminator_loss, generator_gan_loss, masked_mean
from .train import atomic_save, check_leakage, masked_std
from .journal import file_hash

class PowerSpectralLoss(SpectralLoss):
    def log_mel(self, wave):
        fft, hop, _ = self.mel
        mag = magnitude(wave, fft, hop, getattr(self, f"window_{fft}"))
        return (self.filters @ mag.square()).clamp_min(1e-5).log()

def read_rows(path):
    return [json.loads(x) for x in path.read_text().split("\n") if x.strip()]

def crop(mel, pitch, wave, frames, start, size, context, hop):
    ids = torch.arange(start-context, start+size+context, device=mel.device).clamp(0, frames-1)
    return mel[ids], pitch[ids], wave[start*hop:(start+size)*hop]

class RawDataset(Dataset):
    def __init__(self, root, split, c, size, context):
        self.root, self.c, self.size, self.context = root, c, size, context
        meta = json.loads((root/"features.json").read_text())
        if meta["fingerprint"] != c.acoustic_fingerprint:
            raise ValueError("Incompatible feature schema")
        self.rows = [r for r in read_rows(root/f"{split}.jsonl") if r["frames"] >= size]
        if not self.rows:
            raise ValueError("No sufficiently long waveforms")
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, item):
        i, seed = item
        row = self.rows[i]
        p = (self.root/row["path"]).resolve()
        if not p.is_relative_to(self.root.resolve()):
            raise ValueError("Invalid feature path")
        a = torch.load(p, map_location="cpu", weights_only=True)
        t = row["frames"]
        if (a["mel"].shape != (t,self.c.n_mels) or a["prosody"].shape != (t,3)
            or a["wave"].shape != (t*self.c.hop,)
            or not all(torch.isfinite(a[k]).all() for k in ("wave","mel","prosody"))):
            raise ValueError(f"Corrupt cache sample {p}")
        pitch, _ = continuous_pitch(a["prosody"][:,0], a["prosody"][:,1])
        pitch = torch.stack((pitch, a["prosody"][:,1]), -1)
        g = torch.Generator().manual_seed(seed)
        start = int(torch.randint(t-self.size+1, (1,), generator=g))
        return crop(a["mel"], pitch, a["wave"], t, start, self.size, self.context, self.c.hop)

class AnnotationView(Dataset):
    def __init__(self, base, minimum=1, speaker="M1"):
        self.base = base
        self.ids = [i for i,r in enumerate(base.rows) if r["frames"] >= minimum and r["speaker"] == speaker]
        if not self.ids:
            raise ValueError("No selected annotated utterances")
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, item):
        return self.base[self.ids[item[0]]]

class StepBatches:
    """Independent ranks and deterministic resume without duplicated worker RNG state."""
    def __init__(self, n, batch, rank, world, seed, start, end):
        if n < batch*world:
            raise ValueError("Dataset too small for a global batch")
        self.n,self.batch,self.rank,self.world,self.seed,self.start,self.end = n,batch,rank,world,seed,start,end
    def __iter__(self):
        n,b,w = self.n,self.batch,self.world
        steps_per_epoch = n//(b*w)
        epoch = -1
        for step in range(self.start,self.end):
            e, s = divmod(step, steps_per_epoch)
            if e != epoch:
                g = torch.Generator().manual_seed(self.seed+e)
                order = torch.randperm(n,generator=g)
                epoch = e
            offset = (s*w+self.rank)*b
            yield [(int(i), self.seed+step*w*b+self.rank*b+j)
                   for j,i in enumerate(order[offset:offset+b])]
    def __len__(self):
        return self.end-self.start

def acoustic_collate(items):
    return collate(items, "cpu")

def move(batch, device):
    if isinstance(batch,dict):
        return {k:v.to(device, non_blocking=True) for k,v in batch.items()}
    return [x.to(device,non_blocking=True) for x in batch]

def enhanced_mel_loss(mel, target, mask, scale):
    """All terms compare target derivatives, never penalize variation itself."""
    error = (mel.float() - target.float()) / scale
    mask = mask.bool()
    def mean(x, valid):
        return masked_mean(x.abs().mean(-1), valid)
    return torch.stack((
        mean(error, mask),
        mean(error.diff(dim=1), mask[:, 1:] & mask[:, :-1]),
        mean(error.diff(dim=2), mask),
        mean(error.diff(n=2, dim=1), mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]),
    ))


def acoustic_loss(model, batch, c, probability, weights=(5., 1., 1., .25)):
    mel,p,d,fm,tm = model(batch, probability)
    if not torch.equal(fm.sum(1),batch["frame_lengths"]):
        raise ValueError("Duration mismatch")
    target = batch["prosody"]
    present = batch["durations"] > 0
    from .text import PHONE_IDS
    phones = torch.zeros(c.vocab_size,dtype=torch.bool,device=mel.device)
    phones[list(PHONE_IDS)] = True
    pause = tm & ~phones[batch["tokens"]]
    dur = masked_mean((d[...,0]-torch.log1p(batch["durations"].float())).square(),tm & present)
    pau = masked_mean(F.binary_cross_entropy_with_logits(d[...,1],present.float(),reduction="none"),pause)
    trust = batch["pitch_trusted"]
    pitch = masked_mean((p[...,0]-target[...,0]).abs(),fm*(trust+.1*(1-trust)))
    voiced = fm*target[...,1]*trust
    spread = masked_mean((masked_std(p[...,0],voiced)-masked_std(target[...,0],voiced)).abs(),(voiced.sum(1)>=10).float())
    v = masked_mean(F.binary_cross_entropy_with_logits(p[...,1],target[...,1],reduction="none"),fm)
    energy = masked_mean((p[...,2]-target[...,2]).abs(),fm)
    parts = enhanced_mel_loss(mel, batch["mel"], fm, c.mel_scale)
    return dur+pau+2*pitch+2*spread+v+energy+(parts*parts.new_tensor(weights)).sum(), parts, mel, p, fm


def local_contrast_loss(mel, target, mask, scale):
    """Match per-band mean absolute temporal/frequency gradients (not their sign)."""
    def stats(x):
        x=x.float()/scale
        mask_f=mask.float().unsqueeze(-1)
        dt_mask=(mask[:,1:] & mask[:,:-1]).float().unsqueeze(-1)
        dt=(x.diff(dim=1).abs()*dt_mask).sum(1)/dt_mask.sum(1).clamp_min(1)
        df=(x.diff(dim=2).abs()*mask_f).sum(1)/mask_f.sum(1).clamp_min(1)
        return dt,df
    p,t=stats(mel),stats(target)
    return .5*(F.l1_loss(p[0],t[0])+F.l1_loss(p[1],t[1]))


def guided_audio_loss(vocoder, spectral, mel, pitch, batch, c, size, context, deterministic=False, offset=0.5):
    # The mel crop must retain its graph; only the pitch condition is detached.
    # Never wrap the frozen vocoder in no_grad during training.
    items=[]
    for i,t in enumerate(batch["frame_lengths"].tolist()):
        if t<size: raise ValueError("Audio crop exceeds valid utterance")
        start=int((t-size)*offset) if deterministic else int(torch.randint(t-size+1,(1,),device=mel.device))
        items.append(crop(mel[i],pitch[i],batch["wave"][i],t,start,size,context,c.hop))
    m,p,real=tuple(torch.stack(x) for x in zip(*items))
    with torch.autocast(device_type=mel.device.type,enabled=False):
        full=vocoder(m.float(),p.detach().float())
        fake=full[:,context*c.hop:(context+size)*c.hop]
        lengths=torch.full((len(real),),real.shape[-1],device=mel.device,dtype=torch.long)
        stft,audio_mel=spectral(fake.float(),real.float(),lengths)
    return stft,audio_mel


def guided_loss(model, vocoder, spectral, batch, c, args, weights, ramp=1., deterministic=False, verify=False):
    base,parts,mel,p,fm=acoustic_loss(model,batch,c,0.,weights)
    pitch=unwrap(model).hard_prosody(p.detach().float())[...,:2]
    contrast=local_contrast_loss(mel,batch["mel"],fm,c.mel_scale)
    stft,audio_mel=guided_audio_loss(vocoder,spectral,mel,pitch,batch,c,args.segment,args.context,deterministic)
    audio_objective=args.audio_stft_weight*stft+args.audio_mel_weight*audio_mel
    if verify:
        grad,=torch.autograd.grad(audio_objective,mel,retain_graph=True)
        reference,=torch.autograd.grad(base,mel,retain_graph=True)
        ok=torch.isfinite(grad).all() & torch.isfinite(reference).all() & (grad.abs().max()>0)
        if dist.is_initialized():
            flag=ok.to(torch.int32)
            dist.all_reduce(flag,op=dist.ReduceOp.MIN)
            ok=flag.bool()
        if not bool(ok):
            raise RuntimeError("Audio guidance gradient is zero or nonfinite")
        if not dist.is_initialized() or dist.get_rank()==0:
            norm=grad.float().norm()
            refnorm=reference.float().norm()
            print(json.dumps({"audio_guidance_gradient_verified":True,
                              "audio_guidance_gradient_max":float(grad.abs().max()),
                              "audio_gradient_norm":float(norm),
                              "acoustic_mel_gradient_norm":float(refnorm),
                              "audio_to_acoustic_gradient_ratio":float(norm/refnorm.clamp_min(1e-12)),
                              "gradient_ratio_at_current_ramp":float(ramp*norm/refnorm.clamp_min(1e-12))}),flush=True)
    total=base+ramp*(audio_objective+args.contrast_weight*contrast)
    return total,parts,torch.stack((stft,audio_mel,contrast))


def predicted_crops(acoustic, batch, c, size, context, deterministic=False):
    with torch.no_grad():
        mel,p,_,_,_ = acoustic(batch,0.)
        pitch = acoustic.hard_prosody(p)[...,:2]
        items = []
        for i,t in enumerate(batch["frame_lengths"].tolist()):
            start = (t-size)//2 if deterministic else int(torch.randint(t-size+1,(1,),device=mel.device))
            items.append(crop(mel[i],pitch[i],batch["wave"][i],t,start,size,context,c.hop))
    return tuple(torch.stack(x) for x in zip(*items))

def unwrap(m):
    return m.module if isinstance(m,DDP) else m

def load_model(path, kind, model, c):
    state = torch.load(path,map_location="cpu",weights_only=True)
    if state["format"] != FORMAT or state["kind"] != kind or state["config"] != c.to_dict():
        raise ValueError(f"Incompatible {kind} checkpoint")
    model.load_state_dict(state["model"])

LEGACY_REF = "ad1aa90a7c7f1fee9b4306ff1e76042785d10d59"

def check_resume_recipe(old, current, allow_legacy=False):
    if old == current:
        return False
    if not allow_legacy:
        raise ValueError("V3 resume recipe mismatch; use a new run and initialize from weights")
    # Only the verified original revision may migrate. All data, batch,
    # schedule, model configuration and unchanged source hashes must match.
    legacy = dict(current)
    legacy.pop("critic_amp")
    legacy.pop("fused_adamw")
    hashes = dict(current["code_hashes"])
    root = Path(__file__).resolve().parents[2]
    for name in ("train_modular.py", "losses.py"):
        raw = subprocess.check_output(["git", "show", f"{LEGACY_REF}:src/tiny_broca/{name}"], cwd=root)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    legacy["code_hashes"] = hashes
    if old != legacy:
        raise ValueError("Checkpoint is not the verified v1 recipe; refusing unsafe migration")
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["acoustic"],required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,required=True)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--segment",type=int,default=128)
    p.add_argument("--context",type=int,default=32)
    p.add_argument("--lr",type=float,default=5e-4)
    p.add_argument("--schedule-steps",type=int,default=100000)
    p.add_argument("--warmup",type=int,default=500)
    p.add_argument("--gan-start",type=int,default=1000)
    p.add_argument("--teacher-hold",type=int,default=3000)
    p.add_argument("--teacher-ramp",type=int,default=7000)
    p.add_argument("--save-every",type=int,default=1000)
    p.add_argument("--max-seconds",type=float,default=36000)
    p.add_argument("--stop-file",type=Path)
    p.add_argument("--seed",type=int,default=20261210)
    p.add_argument("--amp",action="store_true")
    p.add_argument("--critic-amp",action="store_true")
    p.add_argument("--fused-adamw",action="store_true")
    p.add_argument("--migrate-v1",action="store_true")
    p.add_argument("--benchmark",action="store_true",help="Print timed benchmark; use a separate output directory")
    p.add_argument("--acoustic",type=Path)
    p.add_argument("--vocoder",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--init-acoustic",type=Path)
    p.add_argument("--mel-l1-weight",type=float,default=5.)
    p.add_argument("--mel-time-weight",type=float,default=1.)
    p.add_argument("--mel-freq-weight",type=float,default=1.)
    p.add_argument("--mel-accel-weight",type=float,default=.25)
    p.add_argument("--validation-samples",type=int,default=32)
    p.add_argument("--keep-every",type=int,default=5000)
    p.add_argument("--audio-stft-weight",type=float,default=.25)
    p.add_argument("--audio-mel-weight",type=float,default=.5)
    p.add_argument("--contrast-weight",type=float,default=.0)
    p.add_argument("--audio-ramp",type=int,default=500)
    p.add_argument("--verify-guidance",action="store_true",
                   help="Check gradient of audio losses with respect to mel on first batch")
    args=p.parse_args()
    if not args.vocoder or not args.init_acoustic:
        p.error("V3 requires --init-acoustic and --vocoder")
    if args.context<32 or args.segment<16 or args.audio_ramp<1:
        p.error("V3 requires context >=32, segment >=16 and audio-ramp >=1")
    if any(not math.isfinite(w) or w<0 for w in (args.audio_stft_weight,args.audio_mel_weight,args.contrast_weight)):
        p.error("Invalid audio weights")
    if args.audio_stft_weight+args.audio_mel_weight<=0:
        p.error("Enable at least one audio loss")
    weights=(args.mel_l1_weight,args.mel_time_weight,args.mel_freq_weight,args.mel_accel_weight)
    if any(not math.isfinite(w) or w<0 for w in weights) or weights[0]<=0:
        p.error("Invalid mel weights")
    if args.validation_samples<1 or args.keep_every<1 or args.keep_every%max(1,args.save_every):
        p.error("keep-every must be a positive multiple of save-every")
    if args.migrate_v1:
        p.error("V3 uses new recipes; initialize from model weights, not v1 resume")
    if args.stage=="acoustic" and not args.init_acoustic:
        p.error("V3 acoustic requires --init-acoustic, including on resume")
    if args.init_acoustic and args.stage!="acoustic":
        p.error("--init-acoustic is only for acoustic")
    world,rank,local = (int(os.getenv(k,d)) for k,d in [("WORLD_SIZE","1"),("RANK","0"),("LOCAL_RANK","0")])
    if min(args.steps,args.batch,args.segment,args.save_every,args.schedule_steps)<1 or args.context<2:
        p.error("Invalid steps, batch, segment, context or intervals")
    cuda=torch.cuda.is_available()
    device=torch.device(f"cuda:{local}" if cuda else "cpu")
    if cuda: torch.cuda.set_device(local)
    if world>1: dist.init_process_group("nccl" if cuda else "gloo",timeout=timedelta(minutes=15))
    primary=rank==0
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    ready=json.loads((args.cache/"ready.json").read_text())
    if args.stage != "vocoder":
        from .text import frontend_fingerprint
        if ready["identity"]["frontend"] != frontend_fingerprint():
            raise ValueError("Cached phonemes require matching Portuguese frontend")
    c=config_from_cache(ready["identity"]["config"])
    feat,ann=args.cache/"features",args.cache/"annotations"
    use_acoustic=args.stage!="vocoder"
    for split in ("train","validation"):
        paths=[feat/f"{split}.jsonl"] + ([ann/f"{split}.jsonl"] if use_acoustic else [])
        for f in paths:
            if file_hash(f)!=ready["hashes"][str(f.relative_to(args.cache))]:
                raise ValueError(f"Manifest hash mismatch: {f}")
    if use_acoustic:
        tr=AnnotatedDataset(ann/"train.jsonl",c,acoustic_root=feat,cache=False)
        va=AnnotatedDataset(ann/"validation.jsonl",c,acoustic_root=feat,cache=False)
        check_leakage(tr,va)
        if tr.annotation!=va.annotation: raise ValueError("Annotation mismatch")
        minimum=args.segment
        train,valid=AnnotationView(tr,minimum),AnnotationView(va,minimum)
        collate_fn=acoustic_collate
    else:
        train,valid=[RawDataset(feat,s,c,args.segment,args.context) for s in ("train","validation")]
        collate_fn=None
    kind="acoustic" if args.stage=="acoustic" else "vocoder"
    model=(Acoustic(c) if kind=="acoustic" else MelVocoder(c)).to(device)
    critic=Discriminators().to(device) if kind=="vocoder" else None
    spectral=PowerSpectralLoss(c.sample_rate).to(device) if critic is not None else None
    frozen=None
    if args.stage=="finetune":
        if not args.acoustic or not args.vocoder: p.error("finetune requires both pretrained modules")
        frozen=Acoustic(c).to(device).eval().requires_grad_(False)
        load_model(args.acoustic,"acoustic",frozen,c)
        load_model(args.vocoder,"vocoder",model,c)
    if args.init_acoustic:
        load_model(args.init_acoustic,"acoustic",model,c)
    guide=MelVocoder(c).to(device).eval().requires_grad_(False)
    load_model(args.vocoder,"vocoder",guide,c)
    spectral=PowerSpectralLoss(c.sample_rate).to(device)
    if world>1:
        kwargs={"device_ids":[local]} if cuda else {}
        model=DDP(model,**kwargs,broadcast_buffers=False,gradient_as_bucket_view=True)
        if critic is not None: critic=DDP(critic,**kwargs,broadcast_buffers=False,gradient_as_bucket_view=True)
    fused=args.fused_adamw and cuda
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.8,.99),fused=fused)
    dopt=torch.optim.AdamW(critic.parameters(),lr=args.lr,betas=(.8,.99),fused=fused) if critic is not None else None
    amp=args.amp and cuda
    critic_amp=args.critic_amp and cuda
    scaler=torch.amp.GradScaler("cuda",enabled=amp,init_scale=1024.)
    ds_scaler=torch.amp.GradScaler("cuda",enabled=amp)
    keys=("stage","batch","segment","context","lr","schedule_steps","warmup","gan_start","teacher_hold","teacher_ramp","seed","amp")
    recipe={k:getattr(args,k) for k in keys}
    recipe.update(audio_stft_weight=args.audio_stft_weight,audio_mel_weight=args.audio_mel_weight,
                  contrast_weight=args.contrast_weight,audio_ramp=args.audio_ramp,
                  mel_weights=list(weights),validation_samples=args.validation_samples,
                  init_acoustic_hash=file_hash(args.init_acoustic) if args.init_acoustic else None,
                  critic_amp=args.critic_amp,fused_adamw=args.fused_adamw,
                  world=world,cache_hashes=ready["hashes"],config=c.to_dict(),
                  code_hashes={name:file_hash(Path(__file__).with_name(name)) for name in
                               ("modular.py","train_modular_v3.py","model.py","data.py","losses.py","config.py")},
                  acoustic_hash=file_hash(args.acoustic) if args.acoustic else None,
                  vocoder_hash=file_hash(args.vocoder) if args.vocoder else None)
    out=args.output
    if primary: out.mkdir(parents=True,exist_ok=True)
    if world>1: dist.barrier()
    step=0
    if args.resume:
        state=torch.load(out/"last.pt",map_location="cpu",weights_only=True)
        if state["format"]!=FORMAT or state["kind"]!=kind: raise ValueError("Resume format mismatch")
        migrated=check_resume_recipe(state["recipe"],recipe,args.migrate_v1)
        if migrated and primary:
            print("Verified v1 migration: restoring all model and optimizer states",flush=True)
        unwrap(model).load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        if critic is not None:
            unwrap(critic).load_state_dict(state["critic"])
            dopt.load_state_dict(state["doptimizer"])
            ds_scaler.load_state_dict(state["dscaler"])
        # load_state_dict restores old param-group options as well as moments.
        # Reapply the explicitly selected backend and place fused step counters
        # on the parameter device, preserving their values.
        for optimizer in (opt,dopt):
            if optimizer is None: continue
            for group in optimizer.param_groups:
                group["fused"]=fused
                if fused: group["foreach"]=False
                for parameter in group["params"]:
                    counter=optimizer.state.get(parameter,{}).get("step")
                    if torch.is_tensor(counter):
                        optimizer.state[parameter]["step"]=counter.to(parameter.device if fused else "cpu")
        step=int(state["step"])
    elif (out/"last.pt").exists():
        raise FileExistsError("Use --resume or a new output directory")
    if primary:
        print(json.dumps({"stage":args.stage,"world_size":world,"parameters":count_parameters(unwrap(model)),
                          "train":len(train),"validation":len(valid),"step":step,"amp":amp,"critic_amp":critic_amp,"fused_adamw":fused}),flush=True)
    sampler=StepBatches(len(train),args.batch,rank,world,args.seed,step,args.steps)
    loader=DataLoader(train,batch_sampler=sampler,num_workers=args.workers,pin_memory=cuda,
                      collate_fn=collate_fn,persistent_workers=args.workers>0,
                      multiprocessing_context="spawn" if args.workers else None)
    @torch.no_grad()
    def validate_acoustic(at_step):
        raw=unwrap(model)
        raw.eval()
        ids=torch.linspace(0,len(valid)-1,min(len(valid),args.validation_samples)).round().long().tolist()
        values=[]
        for i in ids:
            vb=move(collate_fn([valid[(i,args.seed+i)]]),device)
            _,parts,mel,p,fm=acoustic_loss(raw,vb,c,0.,weights)
            pitch=raw.hard_prosody(p)[...,:2]
            target=vb["mel"]
            # Same three deterministic crops for predicted and real mel.
            # Use predicted pitch in both: isolates the mel input rather than F0.
            pairs=[]
            for offset in (0.0,0.5,1.0):
                pred=guided_audio_loss(guide,spectral,mel,pitch,vb,c,args.segment,args.context,True,offset)
                oracle=guided_audio_loss(guide,spectral,target,pitch,vb,c,args.segment,args.context,True,offset)
                pairs.append(torch.stack((*pred,*oracle)))
            audio=torch.stack(pairs).mean(0)
            contrast=local_contrast_loss(mel,target,fm,c.mel_scale)
            values.append(torch.cat((parts,audio,contrast.reshape(1))).float())
        mean=torch.stack(values).mean(0)
        if not torch.isfinite(mean).all():
            raise RuntimeError("Nonfinite validation metrics")
        names=("mel","mel_time","mel_freq","mel_accel","audio_stft","audio_mel",
               "oracle_audio_stft","oracle_audio_mel","local_contrast")
        report={"step":at_step,"validation_samples":len(ids),"validation_crops_per_sample":3,
                **{f"validation_{name}":float(x) for name,x in zip(names,mean)}}
        report["validation_audio_stft_gap"]=float(mean[4]-mean[6])
        report["validation_audio_mel_gap"]=float(mean[5]-mean[7])
        print(json.dumps(report),flush=True)
        raw.train()
    if step==0:
        if primary: validate_acoustic(0)
        if world>1: dist.barrier()
    start=time.monotonic()
    initial_step=step
    window_start=start
    window_step=step
    bench_start=None
    updates=0
    skipped=0
    initial_head=unwrap(model).mel_head.weight.detach().clone() if args.verify_guidance else None
    def update(loss, optimizer, module, scale):
        scale.scale(loss).backward()
        scale.unscale_(optimizer)
        norm=nn.utils.clip_grad_norm_(module.parameters(),10,error_if_nonfinite=not amp)
        old=scale.get_scale()
        scale.step(optimizer)
        scale.update()
        return norm, scale.get_scale()>=old
    for batch in loader:
        torch.manual_seed(args.seed+step*world+rank)
        if cuda: torch.cuda.manual_seed(args.seed+step*world+rank)
        batch=move(batch,device)
        if args.benchmark and step==initial_step+10:
            if cuda: torch.cuda.synchronize(device)
            if world>1: dist.barrier()
            bench_start=time.monotonic()
        dl=adv=fm=None
        warm=min(1.,(step+1)/max(1,args.warmup))
        progress=min(1.,max(0.,(step-args.warmup)/max(1,args.schedule_steps-args.warmup)))
        lr=args.lr*warm*(.1+.9*(1+math.cos(math.pi*progress))/2)
        for o in (opt,dopt):
            if o:
                for group in o.param_groups: group["lr"]=lr
        opt.zero_grad(set_to_none=True)
        if kind=="acoustic":
            prob=0.0 if args.init_acoustic else max(0.,1-max(0,step-args.teacher_hold)/max(1,args.teacher_ramp))
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                loss,mel_parts,audio_parts=guided_loss(model,guide,spectral,batch,c,args,weights,
                                                       ramp=min(1.,(step+1)/args.audio_ramp),
                                                       verify=args.verify_guidance and step==initial_step)
                mel_loss=mel_parts[0]
        else:
            mel,pitch,real=predicted_crops(frozen,batch,c,args.segment,args.context) if frozen is not None else batch
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                full=model(mel,pitch)
            fake=full[:,args.context*c.hop:(args.context+args.segment)*c.hop]
            lengths=torch.full((len(real),),real.shape[-1],device=device,dtype=torch.long)
            # Spectral operations remain FP32; cached mel is the input, not recomputed here.
            stft,mel_loss=spectral(fake.float(),real.float(),lengths)
            loss=2*stft+10*mel_loss
            if step>=args.gan_start:
                dopt.zero_grad(set_to_none=True)
                # One DDP forward for both real and fake, then one backward.
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=critic_amp):
                    scores=critic(torch.cat((real,fake.detach()),0).float())
                n=len(real)
                r=[(v[:n],[f[:n] for f in fs]) for v,fs in scores]
                f=[(v[n:],[f[n:] for f in fs]) for v,fs in scores]
                dl=discriminator_loss(r,f)
                update(dl,dopt,critic,ds_scaler)
                raw=unwrap(critic)
                raw.requires_grad_(False)
                try:
                    # Recompute real features after the discriminator update.
                    # Do not reuse stale pre-update features. Disable weight cache
                    # across no_grad/grad forwards and parameter updates.
                    with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=critic_amp,cache_enabled=False):
                        with torch.no_grad(): target=raw(real.float())
                        predicted=raw(fake.float())
                    adv,fm=generator_gan_loss(target,predicted)
                    ramp=min(1.,(step-args.gan_start+1)/1000)
                    loss=loss+ramp*(adv+10*fm)
                    update(loss,opt,model,scaler)
                finally: raw.requires_grad_(True)
            else:
                update(loss,opt,model,scaler)
        if kind=="acoustic":
            # All ranks must make the same decision before DDP backward.
            finite=torch.isfinite(torch.stack((loss.detach().float(),*mel_parts.detach(),*audio_parts.detach()))).all()
            flag=torch.tensor(int(not bool(finite)),device=device)
            if world>1: dist.all_reduce(flag,op=dist.ReduceOp.MAX)
            if flag.item(): raise RuntimeError("Nonfinite acoustic/audio loss")
            grad_norm, applied=update(loss,opt,model,scaler)
            updates+=int(applied)
            skipped+=int(not applied)
            if any(p.grad is not None for p in guide.parameters()):
                raise RuntimeError("Frozen vocoder received parameter gradients")
        step+=1
        stop=(step>=args.steps or time.monotonic()-start>=args.max_seconds or
              (args.stop_file is not None and args.stop_file.exists()))
        flag=torch.tensor(int(stop),device=device)
        if world>1: dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        stop=bool(flag.item())
        if step%50==0 or step%args.save_every==0 or stop:
            metrics=torch.stack([loss.detach().float(),mel_loss.detach().float()]+[x.detach().float() for x in (dl,adv,fm) if x is not None])
            if kind=="acoustic": metrics=torch.cat((metrics,mel_parts[1:].detach().float(),audio_parts.detach().float()))
            if world>1: dist.all_reduce(metrics); metrics/=world
            if cuda: torch.cuda.synchronize(device)
            now=time.monotonic()
            if primary:
                rate=(step-window_step)/max(now-window_start,1e-6)
                record={"step":step,"loss":float(metrics[0]),"mel":float(metrics[1]),"lr":lr,
                        "elapsed":now-start,"steps_per_second":rate,"eta_hours":(args.steps-step)/max(rate,1e-6)/3600,
                        "generator_scale":scaler.get_scale(),"critic_scale":ds_scaler.get_scale()}
                if kind=="acoustic": record.update(mel_time=float(metrics[2]),mel_freq=float(metrics[3]),mel_accel=float(metrics[4]),
                    audio_stft=float(metrics[5]),audio_mel=float(metrics[6]),local_contrast=float(metrics[7]),
                    grad_norm=float(grad_norm) if torch.isfinite(grad_norm) else None,updates=updates,skipped_updates=skipped,audio_ramp=min(1.,step/args.audio_ramp))
                if dl is not None: record.update(discriminator=float(metrics[2]),adversarial=float(metrics[3]),feature_matching=float(metrics[4]))
                if cuda: record["peak_vram_gib"]=torch.cuda.max_memory_allocated(device)/1024**3
                print(json.dumps(record),flush=True)
            window_step,window_start=step,now
        if args.benchmark and stop and bench_start is not None:
            if cuda: torch.cuda.synchronize(device)
            if world>1: dist.barrier()
            if primary:
                duration=time.monotonic()-bench_start
                print(json.dumps({"benchmark_steps":step-initial_step-10,"benchmark_seconds":duration,
                                  "benchmark_steps_per_second":(step-initial_step-10)/max(duration,1e-6)}),flush=True)
        if step%args.save_every==0 or stop:
            if primary:
                raw=unwrap(model)
                validate_acoustic(step)
                state={"format":FORMAT,"kind":kind,"config":c.to_dict(),"recipe":recipe,"step":step,
                       "model":raw.state_dict(),"optimizer":opt.state_dict(),"scaler":scaler.state_dict()}
                if critic is not None:
                    state.update(critic=unwrap(critic).state_dict(),doptimizer=dopt.state_dict(),dscaler=ds_scaler.state_dict())
                atomic_save(state,out/"last.pt")
                portable={k:state[k] for k in ("format","kind","config","step","model")}
                atomic_save(portable,out/f"{kind}.pt")
                if step%args.keep_every==0 or step==args.steps:
                    archive=out/"checkpoints"
                    archive.mkdir(exist_ok=True)
                    path=archive/f"{kind}_{step:06d}.pt"
                    if not path.exists(): atomic_save(portable,path)
                    print("[HISTORICO LOCAL]",path,flush=True)
            if world>1: dist.barrier()
        if stop: break
    if initial_step<args.steps and updates==0:
        raise RuntimeError("No successful acoustic optimizer update")
    if args.verify_guidance:
        delta=(unwrap(model).mel_head.weight.detach()-initial_head).abs().max()
        if not torch.isfinite(delta) or not (delta>0) or updates==0:
            raise RuntimeError("Smoke did not modify acoustic mel head")
        if primary:
            print(json.dumps({"guidance_run_complete":True,"updates":updates,"skipped_updates":skipped,
                              "mel_head_max_weight_change":float(delta)}),flush=True)
    if world>1: dist.destroy_process_group()

if __name__=="__main__": main()
