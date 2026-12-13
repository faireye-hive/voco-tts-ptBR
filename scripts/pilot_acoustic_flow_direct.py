"""Train direct Mel Flow without legacy Mel regression on a small aligned bundle."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
import soundfile as sf
from tiny_broca.config import Config
from tiny_broca.data import collate
from tiny_broca.modular import Acoustic, MelVocoder
from tiny_broca.acoustic_flow_direct import AcousticFlowDirect
from tiny_broca.train_modular_v41 import load_model
from tiny_broca.journal import file_hash
from test_acoustic_flow_local import load_flow

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('bundle','acoustic','vocoder','output'):p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--compare-flow',type=Path)
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--seconds',type=int,default=180)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--width',type=int,default=208)
    p.add_argument('--layers',type=int,default=8)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--measure-every',type=int,default=100)
    p.add_argument('--eval-limit',type=int,default=8)
    p.add_argument('--ode-steps',type=int,default=8)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.seconds,a.threads,a.batch,a.width,a.layers,a.measure_every,a.eval_limit,a.ode_steps)<1 or a.lr<=0:p.error('Invalid limits')
    torch.set_num_threads(a.threads); torch.manual_seed(42)
    device=torch.device(a.device)
    if a.resume:
        assert (a.output/'pilot.pt').is_file()
    else:a.output.mkdir(parents=True,exist_ok=False)
    b=torch.load(a.bundle,weights_only=True,map_location='cpu',mmap=True)
    c=Config.from_dict(b['config']); nt=b['train_count']; train=b['samples'][:nt]
    needed={'tokens','stress','durations','speaker','prosody','pitch_trusted','mel','wave'}
    valid=[s for s in b['samples'][nt:] if needed<=s.keys()][:a.eval_limit]
    assert train and valid and all(needed<=s.keys() and int(s['durations'].sum())==len(s['mel']) for s in train+valid)
    assert not ({str(s['id']) for s in train}&{str(s['id']) for s in valid})
    recipe=dict(acoustic_sha=file_hash(a.acoustic),vocoder_sha=file_hash(a.vocoder),bundle_sha=file_hash(a.bundle),
                width=a.width,layers=a.layers,batch=a.batch,lr=a.lr,ode_steps=a.ode_steps,eval_ids=[str(s['id']) for s in valid])
    base=Acoustic(c);load_model(a.acoustic,'acoustic',base,c)
    model=AcousticFlowDirect(base,a.width,a.layers).to(device)
    voc=MelVocoder(c).to(device).eval().requires_grad_(False);load_model(a.vocoder,'vocoder',voc,c)
    opt=torch.optim.AdamW(model.flow.parameters(),lr=a.lr)
    rng=torch.Generator().manual_seed(42)
    step=0;best=float('inf')
    if a.resume:
        ck=torch.load(a.output/'pilot.pt',weights_only=True,map_location='cpu')
        if ck['format']!='mel-flow-direct-v1' or ck['recipe']!=recipe:raise ValueError('Resume recipe mismatch')
        model.flow.load_state_dict(ck['flow']);opt.load_state_dict(ck['optimizer'])
        rng.set_state(ck['sampler_rng']);torch.set_rng_state(ck['torch_rng'])
        if a.device=='cuda' and 'cuda_rng' in ck:torch.cuda.set_rng_state(ck['cuda_rng'])
        step=ck['step'];best=ck['best']
    count=lambda m:sum(p.numel() for p in m.parameters())
    print(f'Train {len(train)} | holdout {len(valid)} | frozen frontend {count(model.frontend):,} | direct flow {count(model.flow):,} | Acoustic total {count(model):,} | Vocoder {count(voc):,}',flush=True)
    def save(name):
        state=dict(format='mel-flow-direct-v1',config=c.to_dict(),recipe=recipe,step=step,best=best,flow=model.flow.state_dict(),
                   optimizer=opt.state_dict(),sampler_rng=rng.get_state(),torch_rng=torch.get_rng_state())
        if a.device=='cuda':state['cuda_rng']=torch.cuda.get_rng_state()
        path=a.output/name;tmp=path.with_suffix('.tmp')
        torch.save(state,tmp);os.replace(tmp,path)
    @torch.inference_mode()
    def evaluate():
        nonlocal best
        model.eval();rows=[]
        # Baseline is loaded only for the initial evaluation; never used for training.
        baseline=None; old_flow=None
        if step==0:
            baseline=Acoustic(c).to(device).eval();load_model(a.acoustic,'acoustic',baseline,c)
            if a.compare_flow:old_flow=load_flow(a.compare_flow,a.acoustic,a.vocoder,device)
        for i,s in enumerate(valid):
            batch=collate([s],device=device)
            args=(batch['tokens'],batch['stress'],batch['token_lengths'],batch['speakers'])
            m,p,n=model.synthesize_features(*args,durations=batch['durations'],steps=a.ode_steps,generator=torch.Generator(device=device).manual_seed(1000+i))
            value=float((m-batch['mel']).abs().mean())
            row=dict(step=step,id=str(s['id']),mel_l1=value)
            if baseline is not None:
                row['baseline_mel_l1']=float((baseline(batch,0.)[0]-batch['mel']).abs().mean())
            rows.append(row)
            if i>=2:continue
            folder=a.output/f'holdout_{i+1:02d}';folder.mkdir(exist_ok=True)
            def wav(name,y):
                assert torch.isfinite(y).all()
                sf.write(folder/f'{name}.wav',y.flatten().cpu().numpy(),c.sample_rate,subtype='FLOAT')
            if baseline is not None:
                (folder/'texto.txt').write_text(s['text'],encoding='utf-8')
                wav('original',batch['wave'])
                wav('mel_real_pitch_real',voc(batch['mel'],batch['prosody'][...,:2],n))
                bm,bp,bn=baseline.synthesize_features(*args)
                wav('acoustic_100k_texto',voc(bm,bp,bn))
                if old_flow:
                    om,_,os,ode=old_flow
                    fm,fp,fn=om.synthesize_features(*args,steps=ode,generator=torch.Generator(device=device).manual_seed(1000+i))
                    wav(f'residual_flow_{os:06d}_texto',voc(fm,fp,fn))
            wav(f'direct_alinhado_{step:06d}',voc(m,p,n))
            m,p,n=model.synthesize_features(*args,steps=a.ode_steps,generator=torch.Generator(device=device).manual_seed(1000+i))
            wav(f'direct_texto_{step:06d}',voc(m,p,n))
        value=sum(r['mel_l1'] for r in rows)/len(rows)
        with (a.output/'metrics.jsonl').open('a') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
        print(f'[Holdout] {step} | Mel L1 {value:.5f}',flush=True)
        if value<best:best=value;save('best_mel.pt')
        model.train()
    if not a.resume:evaluate();save('pilot.pt')
    start=time.monotonic();last_eval=step;start_step=step
    while step<a.steps and time.monotonic()-start<a.seconds:
        ids=torch.randint(len(train),(a.batch,),generator=rng).tolist()
        batch=collate([train[i] for i in ids],device=device)
        opt.zero_grad(set_to_none=True)
        loss=model.training_loss(batch)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.flow.parameters(),5.,error_if_nonfinite=True)
        opt.step();step+=1
        if step%25==0:print(f'Step {step}/{a.steps} | velocity MSE {loss.item():.5f} | {(step-start_step)/max(1,time.monotonic()-start):.2f} steps/s',flush=True)
        if step%a.measure_every==0:evaluate();save('pilot.pt');last_eval=step
    if step!=last_eval:evaluate()
    save('pilot.pt')
    print(f'Finished {step} | best Mel L1 {best:.5f} | {a.output}',flush=True)
if __name__=='__main__':main()
