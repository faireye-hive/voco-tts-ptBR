"""Train conditional Mel Flow Matching on aligned samples, leaving 100k models untouched."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
import soundfile as sf
from tiny_broca.acoustic_flow import AcousticFlow
from tiny_broca.config import Config
from tiny_broca.data import collate
from tiny_broca.modular import MelVocoder
from tiny_broca.train_modular_v41 import load_model


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--acoustic',type=Path,required=True)
    p.add_argument('--vocoder',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seconds',type=int,default=3600)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--layers',type=int,default=6)
    p.add_argument('--noise-std',type=float,default=.3)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--ode-steps',type=int,default=8)
    p.add_argument('--measure-every',type=int,default=100)
    p.add_argument('--eval-limit',type=int,default=8)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.seconds,a.batch,a.threads,a.width,a.layers,a.ode_steps,a.measure_every,a.eval_limit)<1 or a.lr<=0 or a.noise_std<=0:
        p.error('Invalid limits')
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)
    device=torch.device(a.device)
    if a.resume:
        assert (a.output/'pilot.pt').is_file()
    else:
        a.output.mkdir(parents=True,exist_ok=False)
    bundle=torch.load(a.bundle,map_location='cpu',weights_only=True,mmap=True)
    c=Config.from_dict(bundle['config'])
    keys={'tokens','stress','durations','speaker','prosody','pitch_trusted','mel','wave'}
    train=[s for s in bundle['samples'][:bundle['train_count']] if keys<=s.keys()]
    valid=[s for s in bundle['samples'][bundle['train_count']:] if keys<=s.keys()]
    assert len(train)==bundle['train_count'] and len(valid)>0
    assert not ({str(s['id']) for s in train}&{str(s['id']) for s in valid})
    assert all(int(s['durations'].sum())==len(s['mel']) for s in train+valid)
    valid=valid[:a.eval_limit]
    recipe=dict(bundle_sha=digest(a.bundle),acoustic_sha=digest(a.acoustic),vocoder_sha=digest(a.vocoder),
                width=a.width,layers=a.layers,noise_std=a.noise_std,batch=a.batch,lr=a.lr,
                ode_steps=a.ode_steps,eval_ids=[str(s['id']) for s in valid])
    model=AcousticFlow(c,a.width,a.layers,a.noise_std)
    load_model(a.acoustic,'acoustic',model.prior,c)
    model.to(device)
    voc=MelVocoder(c)
    load_model(a.vocoder,'vocoder',voc,c)
    voc.to(device).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.flow.parameters(),lr=a.lr)
    rng=torch.Generator().manual_seed(42)
    step=0; best=float('inf')
    if a.resume:
        ck=torch.load(a.output/'pilot.pt',map_location='cpu',weights_only=True)
        if ck['recipe']!=recipe or ck['format']!='mel-flow-v1': raise ValueError('Resume recipe mismatch')
        model.flow.load_state_dict(ck['flow']); opt.load_state_dict(ck['optimizer'])
        rng.set_state(ck['sampler_rng']); torch.set_rng_state(ck['torch_rng'])
        if a.device=='cuda' and 'cuda_rng' in ck: torch.cuda.set_rng_state(ck['cuda_rng'])
        step=ck['step']; best=ck['best']
    print(f'Train {len(train)} | holdout {len(valid)} | trainable flow {sum(x.numel() for x in model.flow.parameters()):,} | {device} | step {step}',flush=True)

    def save(name):
        state=dict(format='mel-flow-v1',config=c.to_dict(),recipe=recipe,flow=model.flow.state_dict(),optimizer=opt.state_dict(),
                   step=step,best=float(best),sampler_rng=rng.get_state(),torch_rng=torch.get_rng_state())
        if a.device=='cuda': state['cuda_rng']=torch.cuda.get_rng_state()
        path=a.output/name
        torch.save(state,path.with_suffix('.tmp'))
        os.replace(path.with_suffix('.tmp'),path)

    @torch.inference_mode()
    def evaluate():
        nonlocal best
        model.eval()
        rows=[]
        for i,s in enumerate(valid):
            b=collate([s],device=device)
            args=(b['tokens'],b['stress'],b['token_lengths'],b['speakers'])
            prior,h,p,mask,n=model.conditioning(*args,b['durations'])
            gen=torch.Generator(device=device).manual_seed(1000+i)
            flow=model.flow.sample(prior,h,p,mask,a.ode_steps,gen)*c.mel_scale+c.mel_mean
            baseline=prior*c.mel_scale+c.mel_mean
            target=b['mel']
            row=dict(id=str(s['id']),step=step,baseline_mel=float((baseline-target).abs().mean()),flow_mel=float((flow-target).abs().mean()))
            rows.append(row)
            if i<2:
                folder=a.output/f'holdout_{i+1:02d}'
                folder.mkdir(exist_ok=True)
                def wav(name,y):
                    assert torch.isfinite(y).all()
                    sf.write(folder/f'{name}.wav',y.flatten().cpu().numpy(),c.sample_rate,subtype='FLOAT')
                if step==0:
                    wav('original',b['wave'])
                    wav('mel_real_pitch_real',voc(target,b['prosody'][...,:2],n))
                    wav('baseline_alinhado',voc(baseline,p[...,:2],n))
                    bm,bp,bn=model.prior.synthesize_features(*args)
                    wav('baseline_texto',voc(bm,bp,bn))
                    (folder/'texto.txt').write_text(s['text'])
                wav(f'flow_alinhado_{step:06d}',voc(flow,p[...,:2],n))
                fm,fp,fn=model.synthesize_features(*args,steps=a.ode_steps,generator=torch.Generator(device=device).manual_seed(1000+i))
                wav(f'flow_texto_{step:06d}',voc(fm,fp,fn))
        avg=lambda k:sum(r[k] for r in rows)/len(rows)
        value=avg('flow_mel')
        with (a.output/'metrics.jsonl').open('a') as f:
            for r in rows: f.write(json.dumps(r)+'\n')
        print(f'[Holdout {step}] baseline L1 {avg("baseline_mel"):.4f} | flow L1 {value:.4f}',flush=True)
        if value<best:
            best=value; save('best_mel.pt')
        model.train()

    if not a.resume: evaluate(); save('pilot.pt')
    start=time.monotonic()
    model.train()
    last_eval=step
    while step<a.steps and time.monotonic()-start<a.seconds:
        ids=torch.randint(len(train),(a.batch,),generator=rng).tolist()
        b=collate([train[i] for i in ids],device=device)
        opt.zero_grad(set_to_none=True)
        loss=model.training_loss(b)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite flow loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.flow.parameters(),5,error_if_nonfinite=True)
        opt.step(); step+=1
        if step%10==0: print(f'Step {step}/{a.steps} | flow velocity MSE {float(loss.detach()):.5f}',flush=True)
        if step%a.measure_every==0:
            evaluate(); save('pilot.pt'); last_eval=step
    if step!=last_eval: evaluate()
    save('pilot.pt')
    print(f'Finished {step} | best holdout L1 {best:.4f} | {a.output}',flush=True)
if __name__=='__main__': main()
