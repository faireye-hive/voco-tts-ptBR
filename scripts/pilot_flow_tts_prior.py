"""Local pilot of a jointly learned Mel prior + low-noise residual Flow."""
import argparse,csv,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch,soundfile as sf
from tiny_broca.config import Config
from tiny_broca.data import collate
from tiny_broca.flow_tts_prior import FlowTTSPrior
from tiny_broca.flow_tts_scratch import FlowTTSScratch
from tiny_broca.modular import MelVocoder
from tiny_broca.train_modular_v41 import load_model
from tiny_broca.journal import file_hash

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bundle','vocoder','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--init-scratch',type=Path)
    p.add_argument('--accent-scores',type=Path)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--seconds',type=int,default=180)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--width',type=int,default=160)
    p.add_argument('--layers',type=int,default=6)
    p.add_argument('--prior-width',type=int,default=192)
    p.add_argument('--prior-layers',type=int,default=2)
    p.add_argument('--noise-std',type=float,default=.05)
    p.add_argument('--prior-weight',type=float,default=2.)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--frontend-lr',type=float,default=5e-5)
    p.add_argument('--eval-limit',type=int,default=8)
    p.add_argument('--measure-every',type=int,default=100)
    p.add_argument('--ode-steps',type=int,default=8)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.seconds,a.threads,a.batch,a.width,a.layers,a.prior_width,a.prior_layers,a.ode_steps,a.eval_limit,a.measure_every)<1 or min(a.noise_std,a.lr,a.frontend_lr,a.prior_weight)<=0:p.error('Invalid limits')
    torch.set_num_threads(a.threads);torch.manual_seed(42);device=torch.device(a.device)
    if a.resume:assert (a.output/'pilot.pt').is_file()
    else:a.output.mkdir(parents=True,exist_ok=False)
    bundle=torch.load(a.bundle,map_location='cpu',weights_only=True,mmap=True)
    c=Config.from_dict(bundle['config']);nt=bundle['train_count']
    train=bundle['samples'][:nt];valid=[x for x in bundle['samples'][nt:] if 'durations' in x]
    if a.accent_scores:
        with a.accent_scores.open(newline='',encoding='utf-8') as f:acc=[r for r in csv.DictReader(f)]
        lookup={str(x['id']):x['accent_status'] for x in acc};assert len(lookup)==len(acc)
        train=[x for x in train if lookup.get(str(x['id']))=='pt_br']
        valid=[x for x in valid if lookup.get(str(x['id']))=='pt_br']
    valid=valid[:a.eval_limit]
    assert train and valid and not ({str(s['id']) for s in train}&{str(s['id']) for s in valid})
    recipe=dict(bundle_sha=file_hash(a.bundle),vocoder_sha=file_hash(a.vocoder),
                accent_sha=file_hash(a.accent_scores) if a.accent_scores else None,
                init_sha=file_hash(a.init_scratch) if a.init_scratch else None,
                width=a.width,layers=a.layers,prior_width=a.prior_width,prior_layers=a.prior_layers,noise_std=a.noise_std,
                prior_weight=a.prior_weight,lr=a.lr,frontend_lr=a.frontend_lr,batch=a.batch,ode_steps=a.ode_steps,
                eval_ids=[str(s['id']) for s in valid],train_ids=[str(s['id']) for s in train])
    model=FlowTTSPrior(c,a.width,a.layers,a.prior_width,a.prior_layers,a.noise_std)
    if a.init_scratch and not a.resume:
        ck=torch.load(a.init_scratch,map_location='cpu',weights_only=True,mmap=True)
        assert ck['format'] in ('flow-tts-scratch-v1','flow-tts-scratch-kaggle-v1') and ck['config']==c.to_dict()
        assert ck['recipe']['vocoder_sha']==recipe['vocoder_sha']
        model.initialize_frontend(ck['model']);print('Frontend Scratch inicializado de',ck['step'],'passos de refinamento; prior e Flow novos',flush=True)
        del ck
    model.to(device)
    voc=MelVocoder(c).to(device).eval().requires_grad_(False);load_model(a.vocoder,'vocoder',voc,c)
    front=[p for k,p in model.named_parameters() if not k.startswith(('prior.','flow.'))]
    heads=[p for k,p in model.named_parameters() if k.startswith(('prior.','flow.'))]
    opt=torch.optim.AdamW([{'params':front,'lr':a.frontend_lr},{'params':heads,'lr':a.lr}])
    rng=torch.Generator().manual_seed(42);step=0;best=float('inf')
    if a.resume:
        ck=torch.load(a.output/'pilot.pt',map_location='cpu',weights_only=True)
        if ck['format']!='flow-tts-prior-v1' or ck['recipe']!=recipe:raise ValueError('Resume recipe mismatch')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        rng.set_state(ck['sampler_rng']);torch.set_rng_state(ck['torch_rng'])
        if a.device=='cuda' and 'cuda_rng' in ck:torch.cuda.set_rng_state(ck['cuda_rng'])
        step=ck['step'];best=ck['best']
    print(f'Train {len(train)} | holdout {len(valid)} | prior {sum(p.numel() for p in model.prior.parameters()):,} | Flow {sum(p.numel() for p in model.flow.parameters()):,} | total acústico {sum(p.numel() for p in model.parameters()):,}',flush=True)
    def save(name):
        state=dict(format='flow-tts-prior-v1',config=c.to_dict(),recipe=recipe,step=step,best=best,model=model.state_dict(),optimizer=opt.state_dict(),
                   sampler_rng=rng.get_state(),torch_rng=torch.get_rng_state())
        if a.device=='cuda':state['cuda_rng']=torch.cuda.get_rng_state()
        path=a.output/name;tmp=path.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,path)
    @torch.inference_mode()
    def evaluate():
        nonlocal best
        model.eval();rows=[]
        previous=None
        if step==0 and a.init_scratch:
            ck=torch.load(a.init_scratch,map_location='cpu',weights_only=True,mmap=True);r=ck['recipe']
            previous=FlowTTSScratch(c,r['width'],r['layers']).to(device).eval();previous.load_state_dict(ck['model']);del ck
        for i,s in enumerate(valid):
            b=collate([s],device=device);args=(b['tokens'],b['stress'],b['token_lengths'],b['speakers'])
            def gen(seed):return torch.Generator(device=device).manual_seed(seed+i)
            mu,p,n=model.synthesize_features(*args,durations=b['durations'],prior_only=True)
            m,_,_=model.synthesize_features(*args,durations=b['durations'],steps=a.ode_steps,generator=gen(1000))
            m2,_,_=model.synthesize_features(*args,durations=b['durations'],steps=a.ode_steps,generator=gen(2000))
            row=dict(step=step,id=str(s['id']),prior_mel_l1=float((mu-b['mel']).abs().mean()),
                     flow_mel_l1=float((m-b['mel']).abs().mean()),seed_mel_l1=float((m-m2).abs().mean()))
            if previous:
                old,_,_=previous.synthesize_features(*args,durations=b['durations'],steps=a.ode_steps,generator=gen(1000))
                old2,_,_=previous.synthesize_features(*args,durations=b['durations'],steps=a.ode_steps,generator=gen(2000))
                row.update(direct_mel_l1=float((old-b['mel']).abs().mean()),direct_seed_mel_l1=float((old-old2).abs().mean()))
            if i<2:
                folder=a.output/f'holdout_{i+1:02d}';folder.mkdir(exist_ok=True)
                def wav(name,y):
                    assert torch.isfinite(y).all()
                    sf.write(folder/f'{name}.wav',y.flatten().cpu().numpy(),c.sample_rate,subtype='FLOAT')
                if step==0:
                    (folder/'texto.txt').write_text(s['text']);wav('original',b['wave']);wav('mel_pitch_reais',voc(b['mel'],b['prosody'][...,:2],n))
                    if previous:
                        for seed in (1000,2000):
                            dm,dp,dn=previous.synthesize_features(*args,steps=a.ode_steps,generator=gen(seed))
                            wav(f'direct91k_seed{seed}',voc(dm,dp,dn))
                pm,pp,pn=model.synthesize_features(*args,prior_only=True)
                wav(f'prior_texto_{step:06d}',voc(pm,pp,pn))
                for seed in (1000,2000):
                    fm,fp,fn=model.synthesize_features(*args,steps=a.ode_steps,generator=gen(seed))
                    wav(f'flow_texto_{step:06d}_seed{seed}',voc(fm,fp,fn))
            rows.append(row)
        avg=lambda k:sum(r[k] for r in rows)/len(rows)
        value=avg('flow_mel_l1')
        with (a.output/'metrics.jsonl').open('a') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
        print(f'[Holdout {step}] Prior L1 {avg("prior_mel_l1"):.5f} | Flow L1 {value:.5f} | seed Δ Mel {avg("seed_mel_l1"):.5f}'+(f' | Direct {avg("direct_mel_l1"):.5f} | Direct seed Δ {avg("direct_seed_mel_l1"):.5f}' if previous else ''),flush=True)
        if value<best:best=value;save('best_mel.pt')
        save(f'checkpoint_{step:06d}.pt');save('pilot.pt');model.train()
    if not a.resume:evaluate()
    start=time.monotonic();start_step=step;last_eval=step
    while step<a.steps and time.monotonic()-start<a.seconds:
        b=collate([train[i] for i in torch.randint(len(train),(a.batch,),generator=rng).tolist()],device=device)
        opt.zero_grad(set_to_none=True);loss,parts=model.loss(b,teacher=0.,prior_weight=a.prior_weight)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();step+=1
        if step%25==0:print(f'Step {step}/{a.steps} | loss {loss.item():.4f} | prior {parts["prior"].item():.4f} | flow {parts["flow"].item():.4f} | {(step-start_step)/max(1,time.monotonic()-start):.2f} passos/s',flush=True)
        if step%a.measure_every==0:evaluate();last_eval=step
    if step!=last_eval:evaluate()
    print(f'Finished {step} | best flow L1 {best:.5f}',flush=True)
if __name__=='__main__':main()
