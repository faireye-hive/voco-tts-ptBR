"""Independent single-device vocoder refinement from a verified portable checkpoint."""
import argparse,csv,hashlib,json,signal,sys,time,os
from pathlib import Path
import torch
import soundfile as sf
from torch.utils.data import DataLoader
from tiny_broca.modular import MelVocoder,FORMAT,config_from_cache
from tiny_broca.train_modular import RawDataset,StepBatches,PowerSpectralLoss,read_rows,load_model
from tiny_broca.train import atomic_save
from tiny_broca.journal import file_hash

def pools(cache,scores_path,accent_path,quality_path,c,segment,context,eval_limit):
    ready_path=cache/'ready.json';ready=json.loads(ready_path.read_text())
    feat=cache/'features';ann=cache/'annotations'
    for f in (feat/'train.jsonl',feat/'validation.jsonl',ann/'train.jsonl'):
        if file_hash(f)!=ready['hashes'][str(f.relative_to(cache))]:raise ValueError(f'Manifest hash mismatch: {f}')
    quality=json.loads(quality_path.read_text())
    if quality['train_manifest_sha256']!=file_hash(ann/'train.jsonl') or quality['scan_identity']['cache_ready']!=file_hash(ready_path):
        raise ValueError('Quality filter belongs to another cache')
    with scores_path.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    scores={str(r['id']):r['status'] for r in rows}
    want={str(r['id']) for r in read_rows(ann/'train.jsonl') if r['speaker']=='M1'}
    if len(scores)!=len(rows) or set(scores)!=want or set(scores.values())-{'keep','suspect','reject','hard'}:raise ValueError('Invalid quality scores')
    if set(map(str,quality['rejected_ids']))!={i for i,s in scores.items() if s in ('reject','hard')}:raise ValueError('Quality rejection mismatch')
    keep={i for i,s in scores.items() if s=='keep'}
    with accent_path.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    accent={str(r['id']):r['accent_status'] for r in rows}
    if len(accent)!=len(rows) or set(accent)!=keep or set(accent.values())-{'pt_br','pt_pt','uncertain'}:raise ValueError('Invalid accent audit')
    allowed={i for i in keep if accent[i]=='pt_br'}
    train=RawDataset(feat,'train',c,segment,context);valid=RawDataset(feat,'validation',c,segment,context)
    train.rows=[r for r in train.rows if r['speaker']=='M1' and str(r['id']) in allowed]
    valid.rows=[r for r in valid.rows if r['speaker']=='M1']
    if not train.rows or not valid.rows:raise ValueError('Empty filtered train or validation')
    if {str(r['id']) for r in train.rows}&{str(r['id']) for r in valid.rows}:raise ValueError('Train/validation overlap')
    count=min(eval_limit,len(valid.rows));eval_indices=[j*len(valid.rows)//count for j in range(count)]
    return train,valid,eval_indices,ready

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','scores','accent','quality','init','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--steps',type=int,default=5000,help='New updates, not accumulated')
    p.add_argument('--batch',type=int,default=4);p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--segment',type=int,default=256);p.add_argument('--context',type=int,default=32)
    p.add_argument('--save-every',type=int,default=500);p.add_argument('--eval-limit',type=int,default=8)
    p.add_argument('--seconds',type=int,default=14000);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--workers',type=int,default=0);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--phase-weight',type=float,default=.5);p.add_argument('--wave-weight',type=float,default=.25)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.batch,a.segment,a.save_every,a.eval_limit,a.seconds,a.threads)<1 or a.context<2 or a.lr<=0 or a.workers<0 or min(a.phase_weight,a.wave_weight)<0:p.error('Invalid recipe')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Enable GPU in Colab')
    device=torch.device(a.device)
    ready=json.loads((a.cache/'ready.json').read_text());c=config_from_cache(ready['identity']['config'])
    source=torch.load(a.init,map_location='cpu',weights_only=True,mmap=True)
    if source['format']!=FORMAT or source['kind']!='vocoder' or source['config']!=c.to_dict():raise ValueError('Source vocoder is incompatible')
    origin=int(source['step'])
    train,valid,indices,ready=pools(a.cache,a.scores,a.accent,a.quality,c,a.segment,a.context,a.eval_limit)
    if len(train)<a.batch:raise ValueError('Batch larger than training pool')
    recipe=dict(origin=origin,initial_sha=file_hash(a.init),ready_sha=file_hash(a.cache/'ready.json'),scores_sha=file_hash(a.scores),
        accent_sha=file_hash(a.accent),quality_sha=file_hash(a.quality),config=c.to_dict(),batch=a.batch,lr=a.lr,segment=a.segment,context=a.context,
        seed=a.seed,phase_weight=a.phase_weight,wave_weight=a.wave_weight,device=a.device,
        training_ids_sha=hashlib.sha256(json.dumps([str(r['id']) for r in train.rows]).encode()).hexdigest(),
        eval_ids=[str(valid.rows[i]['id']) for i in indices],code_sha=file_hash(Path(__file__)))
    model=MelVocoder(c).to(device);model.load_state_dict(source['model']);del source
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,betas=(.8,.99))
    spectral=PowerSpectralLoss(c.sample_rate).to(device);window=torch.hann_window(c.n_fft,device=device)
    out=a.output;out.mkdir(parents=True,exist_ok=True);(out/'checkpoints').mkdir(exist_ok=True);(out/'previews').mkdir(exist_ok=True)
    last=out/'last.pt';step=0;best=float('inf')
    if a.resume:
        ck=torch.load(last,map_location='cpu',weights_only=True)
        if ck['format']!='vocoder-phase-refinement-v1' or ck['recipe']!=recipe:raise ValueError('Resume recipe mismatch: use the same inputs and hyperparameters.')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);step=int(ck['new_step']);best=float(ck['best']);del ck
    elif last.exists():raise ValueError('Run already exists; use --resume')
    print(f'Vocoder {origin} updates inherited | new step {step} | {len(train)} clean train | {len(indices)} fixed validation | batch {a.batch} | LR {a.lr}',flush=True)
    def compute(m,p,w):
        y=model(m,p)[:,a.context*c.hop:(a.context+a.segment)*c.hop]
        n=torch.full((len(w),),w.shape[-1],dtype=torch.long,device=device)
        st,mel=spectral(y.float(),w.float(),n)
        z=torch.stft(y.float(),c.n_fft,c.hop,window=window,return_complex=True)
        t=torch.stft(w.float(),c.n_fft,c.hop,window=window,return_complex=True)
        phase=(z-t).abs().mean()/t.abs().mean().clamp_min(1e-6)
        wave=(y-w).abs().mean()/w.abs().mean().clamp_min(1e-6)
        loss=st+mel+a.phase_weight*phase+a.wave_weight*wave
        return loss,(st,mel,phase,wave),y
    def portable():return dict(format=FORMAT,kind='vocoder',config=c.to_dict(),step=origin+step,model={k:v.detach().cpu() for k,v in model.state_dict().items()})
    def read(item):return tuple(x[None].to(device) for x in item)
    @torch.no_grad()
    def evaluate():
        nonlocal best
        model.eval();rows=[]
        for j,i in enumerate(indices):
            m,p,w=read(valid[(i,a.seed+j)])
            value,parts,y=compute(m,p,w);vals=[float(z) for z in parts]
            if not all(torch.isfinite(z).all() for z in [value,y]):raise ValueError('Nonfinite validation')
            rows.append([float(value)]+vals)
            if j<2:
                folder=out/'previews'/f'holdout_{j+1:02d}';folder.mkdir(exist_ok=True)
                if not (folder/'original.wav').is_file():sf.write(folder/'original.wav',w[0].cpu().numpy(),c.sample_rate,subtype='FLOAT')
                sf.write(folder/f'vocoder_{origin+step:06d}.wav',y[0].cpu().numpy(),c.sample_rate,subtype='FLOAT')
                (folder/'id.txt').write_text(str(valid.rows[i]['id']))
        means=[sum(row[k] for row in rows)/len(rows) for k in range(5)]
        metric=dict(new_step=step,step=origin+step,loss=means[0],stft=means[1],mel=means[2],complex=means[3],wave=means[4])
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(metric)+'\n')
        print('[Holdout]',json.dumps(metric),flush=True)
        is_best=means[0]<best
        if is_best:best=means[0]
        state=portable()
        archive=out/'checkpoints'/f'vocoder_{origin+step:06d}.pt'
        atomic_save(state,archive);atomic_save(state,out/'vocoder.pt')
        if is_best:atomic_save(state,out/'best.pt')
        atomic_save(dict(format='vocoder-phase-refinement-v1',recipe=recipe,new_step=step,step=origin+step,best=best,
            model=state['model'],optimizer=opt.state_dict()),last)
        model.train()
    stopping=False
    def stop_handler(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
    if not a.resume:evaluate()
    start=time.monotonic();from_step=step;saved=step
    loader=DataLoader(train,batch_sampler=StepBatches(len(train),a.batch,0,1,a.seed,step,a.steps),num_workers=a.workers,pin_memory=device.type=='cuda')
    for batch in loader:
        if stopping or time.monotonic()-start>=a.seconds:break
        m,p,w=[x.to(device,non_blocking=True) for x in batch]
        opt.zero_grad(set_to_none=True);value,parts,_=compute(m,p,w)
        if not torch.isfinite(value):raise ValueError('Nonfinite training loss')
        value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step();step+=1
        if step%25==0 or step==from_step+1:print(f'Step {origin+step} (+{step}/{a.steps}) | loss {float(value):.5f} | Mel {float(parts[1]):.5f} | phase {float(parts[2]):.5f} | {(step-from_step)/max(1,time.monotonic()-start):.2f} passos/s',flush=True)
        if step%a.save_every==0:evaluate();saved=step
    if step!=saved:evaluate()
    print(f'Finished accumulated {origin+step}, new {step}; best holdout loss {best:.5f}',flush=True)
if __name__=='__main__':main()
