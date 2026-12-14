"""Distributed joint learned Mel prior + residual Flow, strictly KEEP/PT-BR."""
import argparse,csv,hashlib,json,os,time,copy,math
from datetime import timedelta
from pathlib import Path
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import soundfile as sf
from tiny_broca.flow_tts_prior import FlowTTSPrior
from tiny_broca.data import AnnotatedDataset,collate
from tiny_broca.modular import config_from_cache,MelVocoder
from tiny_broca.train_modular_v41 import load_model
from tiny_broca.train import check_leakage
from tiny_broca.text import frontend_fingerprint
from tiny_broca.journal import file_hash


def quality_pools(rows,scores,quality,manifest_hash,ready_hash):
    if quality['train_manifest_sha256']!=manifest_hash or quality.get('scan_identity',{}).get('cache_ready')!=ready_hash:
        raise ValueError('Quality filter does not belong to this cache/manifest')
    by_id={str(row['id']):row['status'] for row in scores}
    expected={str(row['id']) for row in rows if row['speaker']=='M1'}
    if len(by_id)!=len(scores) or set(by_id)!=expected or set(by_id.values())-{'keep','suspect','reject','hard'}:
        raise ValueError('Scores must cover each M1 ID exactly once with a valid status')
    if set(map(str,quality['rejected_ids']))!={k for k,v in by_id.items() if v in ('reject','hard')}:
        raise ValueError('Scores and quality filter disagree on rejected IDs')
    broad=[i for i,row in enumerate(rows) if row['speaker']=='M1' and by_id[str(row['id'])] in ('keep','suspect')]
    clean=[i for i,row in enumerate(rows) if row['speaker']=='M1' and by_id[str(row['id'])]=='keep']
    if not broad or not clean:raise ValueError('Empty training phase')
    return broad,clean


def accent_pool(rows, keep, accents):
    expected={str(rows[i]['id']) for i in keep}
    by_id={str(row['id']):row for row in accents}
    if len(by_id)!=len(accents) or set(by_id)!=expected:
        raise ValueError('Accent scores must cover every original KEEP id exactly once')
    counts={k:0 for k in ('pt_br','pt_pt','uncertain')}
    for row in accents:
        status=row['accent_status']
        if status not in counts:raise ValueError(f'Invalid accent label: {status}')
        br,pt=float(row['pt_br']),float(row['pt_pt'])
        if not (0<=br<=1 and 0<=pt<=1 and abs(br+pt-1)<1e-4):
            raise ValueError('Invalid accent probabilities')
        if status=='pt_br' and br<.899999 or status=='pt_pt' and pt<.899999:
            raise ValueError('Accent label disagrees with confidence threshold')
        counts[status]+=1
    chosen=[i for i in keep if by_id[str(rows[i]['id'])]['accent_status']=='pt_br']
    if not chosen:raise ValueError('No PT-BR KEEP candidates')
    return chosen,counts

def phase_for_step(step,clean_at):
    return 'keep' if step>=clean_at else 'keep+suspect'


def batch_indices(indices,lengths,batch,world,rank,seed,step):
    # Deterministic per-step global length-local batch, disjoint positions per rank.
    rng=torch.Generator().manual_seed(seed+step)
    total=batch*world
    pool=torch.randint(len(indices),(total*4,),generator=rng).tolist()
    pool.sort(key=lambda j:lengths[indices[j]])
    offset=int(torch.randint(len(pool)-total+1,(1,),generator=rng))
    return [indices[j] for j in pool[offset:offset+total][rank::world]]


def atomic_save(state,path):
    tmp=path.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,path)


class Objective(nn.Module):
    def __init__(self,model,energy,continuity,prior_weight):
        super().__init__();self.model=model;self.energy=energy;self.continuity=continuity;self.prior_weight=prior_weight
    def forward(self,batch,teacher):
        return self.model.loss(batch,teacher,self.energy,self.continuity,self.prior_weight)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','scores','quality-filter','accent-scores','vocoder','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--init-checkpoint',type=Path,required=True)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--clean-at',type=int,default=0)
    p.add_argument('--clean-lr-factor',type=float,default=1.)
    p.add_argument('--seconds',type=int,default=3600)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--save-every',type=int,default=1000)
    p.add_argument('--eval-limit',type=int,default=16)
    p.add_argument('--width',type=int,default=160)
    p.add_argument('--layers',type=int,default=6)
    p.add_argument('--prior-width',type=int,default=192)
    p.add_argument('--prior-layers',type=int,default=2)
    p.add_argument('--prior-weight',type=float,default=2.)
    p.add_argument('--noise-std',type=float,default=.05)
    p.add_argument('--frontend-lr',type=float,default=5e-5)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--lr-override',type=float,help='Reduce effective LR on resume; original recipe stays fixed')
    p.add_argument('--teacher-hold',type=int,default=0)
    p.add_argument('--teacher-ramp',type=int,default=1)
    p.add_argument('--energy-weight',type=float,default=.15)
    p.add_argument('--continuity-weight',type=float,default=.1)
    p.add_argument('--ode-steps',type=int,default=8)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.seconds,a.batch,a.save_every,a.eval_limit,a.width,a.layers,a.prior_width,a.prior_layers,a.ode_steps,a.teacher_ramp,a.threads)<1 or a.clean_at!=0 or min(a.lr,a.frontend_lr,a.noise_std,a.prior_weight)<=0 or not 0<a.clean_lr_factor<=1 or min(a.teacher_hold,a.energy_weight,a.continuity_weight)<0:
        p.error('Invalid recipe')
    if a.lr_override is not None and (not a.resume or not math.isfinite(a.lr_override) or a.lr_override<=0):
        p.error('--lr-override requires --resume and a finite positive LR')
    rank,local,world=(int(os.environ.get(k,d)) for k,d in (('RANK','0'),('LOCAL_RANK','0'),('WORLD_SIZE','1')))
    if a.device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('Enable GPU')
        torch.cuda.set_device(local);device=torch.device('cuda',local)
    else:device=torch.device('cpu')
    if world>1:dist.init_process_group('nccl' if a.device=='cuda' else 'gloo',timeout=timedelta(minutes=20))
    def barrier():
        if world>1:dist.barrier()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    ready_path=a.cache/'ready.json';ready=json.loads(ready_path.read_text())
    if ready['identity']['frontend']!=frontend_fingerprint():raise ValueError('Frontend mismatch')
    c=config_from_cache(ready['identity']['config']);feat=a.cache/'features';ann=a.cache/'annotations'
    for split in ('train','validation'):
        for f in (feat/f'{split}.jsonl',ann/f'{split}.jsonl'):
            if file_hash(f)!=ready['hashes'][str(f.relative_to(a.cache))]:raise ValueError(f'Manifest hash mismatch: {f}')
    tr=AnnotatedDataset(ann/'train.jsonl',c,acoustic_root=feat,cache=False)
    va=AnnotatedDataset(ann/'validation.jsonl',c,acoustic_root=feat,cache=False)
    check_leakage(tr,va)
    if tr.annotation!=va.annotation:raise ValueError('Annotation mismatch')
    with a.scores.open(newline='',encoding='utf-8') as f:scores=list(csv.DictReader(f))
    broad,clean=quality_pools(tr.rows,scores,json.loads(a.quality_filter.read_text()),file_hash(ann/'train.jsonl'),file_hash(ready_path))
    with a.accent_scores.open(newline='',encoding='utf-8') as f:accents=list(csv.DictReader(f))
    clean,accent_counts=accent_pool(tr.rows,clean,accents)
    val=[i for i,r in enumerate(va.rows) if r['speaker']=='M1']
    if not val:raise ValueError('No M1 validation')
    nval=min(a.eval_limit,len(val));val=[val[j*len(val)//nval] for j in range(nval)]
    repo=Path(__file__).resolve().parents[1]
    sources=[Path(__file__)]+[repo/'src/tiny_broca'/f for f in ('flow_tts_prior.py','flow_tts_scratch.py','acoustic_flow_direct.py','acoustic_flow.py','flow_energy.py','model.py','data.py')]
    recipe=dict(cache_hashes=ready['hashes'],ready_sha=file_hash(ready_path),scores_sha=file_hash(a.scores),
                accent_sha=file_hash(a.accent_scores),accent_policy='keep-and-pt_br-strict',
                filter_sha=file_hash(a.quality_filter),vocoder_sha=file_hash(a.vocoder),code_hashes={f.name:file_hash(f) for f in sources},
                width=a.width,layers=a.layers,prior_width=a.prior_width,prior_layers=a.prior_layers,prior_weight=a.prior_weight,noise_std=a.noise_std,
                batch=a.batch,world=world,device=a.device,lr=a.lr,frontend_lr=a.frontend_lr,seed=a.seed,
                clean_at=a.clean_at,clean_lr_factor=a.clean_lr_factor,teacher_hold=a.teacher_hold,teacher_ramp=a.teacher_ramp,
                energy_weight=a.energy_weight,continuity_weight=a.continuity_weight,ode_steps=a.ode_steps,
                eval_ids=[str(va.rows[i]['id']) for i in val])
    # Immutable source checkpoint is verified, never overwritten. A new run
    # begins with its complete trained acoustic state, not random weights.
    initial=torch.load(a.init_checkpoint,map_location='cpu',weights_only=True,mmap=True)
    ir=initial['recipe']
    if initial['format']!='flow-tts-scratch-kaggle-v1' or initial['config']!=c.to_dict():
        raise ValueError('Source must be a compatible Kaggle Scratch checkpoint')
    for key in ('vocoder_sha','ready_sha','scores_sha','filter_sha','accent_sha'):
        if ir[key]!=recipe[key]:
            raise ValueError(f'Source checkpoint mismatch: {key}')
    origin_step=int(initial['step'])+int(ir.get('origin_step',0))
    recipe.update(init_sha=file_hash(a.init_checkpoint),origin_step=origin_step,refinement='learned-prior-ptbr-scratch-frontend')
    model=FlowTTSPrior(c,a.width,a.layers,a.prior_width,a.prior_layers,a.noise_std).to(device)
    if not a.resume:
        model.initialize_frontend(initial['model'])
    del initial
    front=[p for k,p in model.named_parameters() if not k.startswith(('prior.','flow.'))]
    heads=[p for k,p in model.named_parameters() if k.startswith(('prior.','flow.'))]
    opt=torch.optim.AdamW([{'params':front,'lr':a.frontend_lr},{'params':heads,'lr':a.lr}])
    out=a.output;last=out/'last.pt';step=0;best=float('inf')
    effective_lr=a.lr*a.clean_lr_factor
    lr_history=[{'step':0,'lr':effective_lr}]
    if a.resume:
        ck=torch.load(last,map_location='cpu',weights_only=True)
        if ck['format']!='flow-tts-prior-kaggle-v1' or ck['recipe']!=recipe or ck['config']!=c.to_dict():
            raise ValueError('Resume recipe mismatch; preserve your run and use the original settings')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        step=int(ck['step']);best=float(ck['best'])
        effective_lr=float(ck.get('effective_lr',effective_lr))
        lr_history=ck.get('lr_history',lr_history)
        if a.lr_override is not None:
            if a.lr_override>effective_lr:raise ValueError('Override must not increase the current LR')
            if a.lr_override<effective_lr:
                lr_history.append({'step':step,'lr':float(a.lr_override)})
                effective_lr=float(a.lr_override)
        del ck
    elif last.exists():raise ValueError('Run exists; use --resume')
    opt.param_groups[0]['lr']=a.frontend_lr*effective_lr/a.lr
    opt.param_groups[1]['lr']=effective_lr
    if rank==0:
        out.mkdir(parents=True,exist_ok=True)
        voc=MelVocoder(c);load_model(a.vocoder,'vocoder',voc,c)
        voc.to(device).eval().requires_grad_(False)
        print(f'Refinamento KEEP + PT-BR: {len(clean)} | excluídos do KEEP: {accent_counts["pt_pt"]} PT-PT, {accent_counts["uncertain"]} incertos | holdout {len(val)}',flush=True)
        print(f'Frontend: {origin_step} passos herdados | prior e Flow novos | atualizações: {step}',flush=True)
        print(f"LR prior/Flow: {effective_lr} | LR frontend: {opt.param_groups[0]['lr']} | histórico: {lr_history}",flush=True)
        print(f'Acústico refinamento {sum(p.numel() for p in model.parameters()):,} | GPUs/processos {world} | batch/GPU {a.batch} | passo {step}',flush=True)
    objective=Objective(model,a.energy_weight,a.continuity_weight,a.prior_weight)
    wrapped=DDP(objective,device_ids=[local] if a.device=='cuda' else None,broadcast_buffers=False) if world>1 else objective
    def save(path):
        atomic_save(dict(format='flow-tts-prior-kaggle-v1',config=c.to_dict(),recipe=recipe,
                         model=model.state_dict(),optimizer=opt.state_dict(),step=step,best=best,
                         next_phase=phase_for_step(step,a.clean_at),effective_lr=effective_lr,lr_history=lr_history),path)
    @torch.inference_mode()
    def evaluate():
        nonlocal best
        model.eval();rows=[]
        for j,i in enumerate(val):
            sample=va[i];b=collate([sample],device)
            args=(b['tokens'],b['stress'],b['token_lengths'],b['speakers'])
            m,p,n=model.synthesize_features(*args,durations=b['durations'],steps=a.ode_steps,generator=torch.Generator(device=device).manual_seed(1000+j))
            mu,_,_=model.synthesize_features(*args,durations=b['durations'],prior_only=True)
            other,_,_=model.synthesize_features(*args,durations=b['durations'],steps=a.ode_steps,generator=torch.Generator(device=device).manual_seed(2000+j))
            row=dict(step=step,frontend_origin_step=origin_step,id=str(va.rows[i]['id']),mel_l1=float((m-b['mel']).abs().mean()),
                     prior_mel_l1=float((mu-b['mel']).abs().mean()),seed_mel_l1=float((m-other).abs().mean()),effective_lr=effective_lr,next_phase=phase_for_step(step,a.clean_at))
            if j<2:
                folder=out/f'holdout_{j+1:02d}';folder.mkdir(exist_ok=True)
                def wav(name,y):
                    if not torch.isfinite(y).all():raise ValueError('Nonfinite audio')
                    sf.write(folder/f'{name}.wav',y.flatten().cpu().numpy(),c.sample_rate,subtype='FLOAT')
                (folder/'texto.txt').write_text(va.rows[i]['text'],encoding='utf-8')
                if not (folder/'original.wav').exists():
                    wav('original',b['wave']);wav('mel_real_pitch_real',voc(b['mel'],b['prosody'][...,:2],n))
                wav(f'scratch_alinhado_{step:06d}',voc(m,p,n))
                fm,fp,fn=model.synthesize_features(*args,steps=a.ode_steps,generator=torch.Generator(device=device).manual_seed(1000+j))
                wav(f'scratch_texto_{step:06d}',voc(fm,fp,fn))
                pm,pp,pn=model.synthesize_features(*args,prior_only=True)
                wav(f'prior_texto_{step:06d}',voc(pm,pp,pn));row['text_seconds']=int(fn[0])*c.hop/c.sample_rate
            rows.append(row)
        value=sum(row['mel_l1'] for row in rows)/len(rows)
        with (out/'metrics.jsonl').open('a') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
        if value<best:best=value;save(out/'best_mel.pt')
        archive=out/'checkpoints'/f'flow_{step:06d}.pt';archive.parent.mkdir(exist_ok=True)
        save(archive);save(last)
        print(f'[Holdout {step}] Flow L1 {value:.5f} | Prior L1 {sum(r["prior_mel_l1"] for r in rows)/len(rows):.5f} | Seed Δ Mel {sum(r["seed_mel_l1"] for r in rows)/len(rows):.5f}',flush=True)
        model.train()
    if rank==0 and not a.resume:evaluate()
    barrier()
    start=time.monotonic();start_step=step;last_eval=step
    old_phase=None
    while step<a.steps:
        stop=torch.tensor(int(time.monotonic()-start>=a.seconds) if rank==0 else 0,device=device)
        if world>1:dist.broadcast(stop,0)
        if stop.item():break
        phase=phase_for_step(step,a.clean_at)
        indices=clean if phase=='keep' else broad
        lr=effective_lr
        opt.param_groups[0]['lr']=a.frontend_lr*lr/a.lr
        opt.param_groups[1]['lr']=lr
        if rank==0 and phase!=old_phase:print(f'[Currículo] passo {step} | keep+pt_br | {len(indices)} áudios | LR {lr}',flush=True)
        old_phase=phase
        chosen=batch_indices(indices,tr.lengths,a.batch,world,rank,a.seed,step)
        b=collate([tr[i] for i in chosen],device)
        # Deterministic step-specific sampling/dropout/noise on each rank for exact same-device resume.
        seed=a.seed+1000003*(step+1)+rank
        torch.manual_seed(seed)
        if a.device=='cuda':torch.cuda.manual_seed(seed)
        teacher=0.  # Already trained: use predicted prosody during refinement.
        opt.zero_grad(set_to_none=True)
        loss,parts=wrapped(b,teacher)
        ok=torch.tensor(int(torch.isfinite(loss).item()),device=device)
        if world>1:dist.all_reduce(ok,op=dist.ReduceOp.MIN)
        if not ok.item():raise RuntimeError('Nonfinite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step();step+=1
        if step%25==0 or step==1:
            values=torch.stack([loss.detach()]+[parts[k] for k in ('prior','flow','duration','prosody','mel_energy','mel_continuity')])
            if world>1:dist.all_reduce(values);values/=world
            if rank==0:
                rate=(step-start_step)/max(1,time.monotonic()-start)
                print(f'Step {step}/{a.steps} | {phase} | loss {values[0]:.4f} | prior {values[1]:.4f} | flow {values[2]:.4f} | duração {values[3]:.4f} | prosódia {values[4]:.4f} | energia {values[5]:.4f} | continuidade {values[6]:.4f} | {rate:.2f} passos/s',flush=True)
        if step%a.save_every==0 or step==a.clean_at:
            if rank==0:evaluate()
            barrier();last_eval=step
    if rank==0 and step!=last_eval:evaluate()
    barrier()
    if rank==0:print(f'Finished {step} | best {best:.5f}',flush=True)
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
