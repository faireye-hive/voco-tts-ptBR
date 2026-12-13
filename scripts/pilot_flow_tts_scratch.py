"""Train an entirely new Flow TTS; only the vocoder checkpoint is loaded."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
import soundfile as sf
from tiny_broca.config import Config
from tiny_broca.data import collate
from tiny_broca.flow_tts_scratch import FlowTTSScratch
from tiny_broca.modular import MelVocoder
from tiny_broca.train_modular_v41 import load_model
from tiny_broca.journal import file_hash

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bundle','vocoder','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seconds',type=int,default=180)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--width',type=int,default=208)
    p.add_argument('--layers',type=int,default=8)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--teacher-hold',type=int,default=100)
    p.add_argument('--teacher-ramp',type=int,default=2000)
    p.add_argument('--energy-weight',type=float,default=.15)
    p.add_argument('--continuity-weight',type=float,default=.1)
    p.add_argument('--eval-limit',type=int,default=8)
    p.add_argument('--measure-every',type=int,default=250)
    p.add_argument('--ode-steps',type=int,default=8)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.seconds,a.batch,a.threads,a.width,a.layers,a.teacher_ramp,a.eval_limit,a.measure_every,a.ode_steps)<1 or min(a.teacher_hold,a.energy_weight,a.continuity_weight)<0 or a.lr<=0:p.error('Invalid limits')
    torch.set_num_threads(a.threads);torch.manual_seed(42);device=torch.device(a.device)
    if a.resume:assert (a.output/'pilot.pt').is_file()
    else:a.output.mkdir(parents=True,exist_ok=False)
    b=torch.load(a.bundle,map_location='cpu',weights_only=True,mmap=True)
    c=Config.from_dict(b['config']);nt=b['train_count'];train=b['samples'][:nt]
    valid=[s for s in b['samples'][nt:] if 'durations' in s][:a.eval_limit]
    assert train and valid and not ({str(s['id']) for s in train}&{str(s['id']) for s in valid})
    recipe=dict(bundle_sha=file_hash(a.bundle),vocoder_sha=file_hash(a.vocoder),batch=a.batch,width=a.width,layers=a.layers,lr=a.lr,
                teacher_hold=a.teacher_hold,teacher_ramp=a.teacher_ramp,energy_weight=a.energy_weight,continuity_weight=a.continuity_weight,
                ode_steps=a.ode_steps,eval_ids=[str(s['id']) for s in valid])
    model=FlowTTSScratch(c,a.width,a.layers).to(device)
    voc=MelVocoder(c).to(device).eval().requires_grad_(False);load_model(a.vocoder,'vocoder',voc,c)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    rng=torch.Generator().manual_seed(42);step=0;best=float('inf')
    if a.resume:
        ck=torch.load(a.output/'pilot.pt',map_location='cpu',weights_only=True)
        if ck['format']!='flow-tts-scratch-v1' or ck['recipe']!=recipe:raise ValueError('Resume recipe mismatch')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        rng.set_state(ck['sampler_rng']);torch.set_rng_state(ck['torch_rng'])
        if a.device=='cuda' and 'cuda_rng' in ck:torch.cuda.set_rng_state(ck['cuda_rng'])
        step=ck['step'];best=ck['best']
    print(f'TTS acústico: {sum(p.numel() for p in model.parameters()):,} pesos treináveis | sem Acoustic 100k | vocoder congelado | treino {len(train)} / holdout {len(valid)}',flush=True)
    def save(name):
        state=dict(format='flow-tts-scratch-v1',config=c.to_dict(),recipe=recipe,step=step,best=best,
                   model=model.state_dict(),optimizer=opt.state_dict(),sampler_rng=rng.get_state(),torch_rng=torch.get_rng_state())
        if a.device=='cuda':state['cuda_rng']=torch.cuda.get_rng_state()
        path=a.output/name;tmp=path.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,path)
    @torch.inference_mode()
    def evaluate():
        nonlocal best
        model.eval();rows=[]
        for i,s in enumerate(valid):
            batch=collate([s],device=device)
            args=(batch['tokens'],batch['stress'],batch['token_lengths'],batch['speakers'])
            m,p,n=model.synthesize_features(*args,durations=batch['durations'],steps=a.ode_steps,generator=torch.Generator(device=device).manual_seed(1000+i))
            row=dict(step=step,id=str(s['id']),mel_l1=float((m-batch['mel']).abs().mean()))
            if i<2:
                folder=a.output/f'holdout_{i+1:02d}';folder.mkdir(exist_ok=True)
                def wav(name,y):
                    assert torch.isfinite(y).all()
                    sf.write(folder/f'{name}.wav',y.flatten().cpu().numpy(),c.sample_rate,subtype='FLOAT')
                if step==0:
                    (folder/'texto.txt').write_text(s['text'],encoding='utf-8')
                    wav('original',batch['wave']);wav('mel_real_pitch_real',voc(batch['mel'],batch['prosody'][...,:2],n))
                wav(f'scratch_alinhado_{step:06d}',voc(m,p,n))
                fm,fp,fn=model.synthesize_features(*args,steps=a.ode_steps,generator=torch.Generator(device=device).manual_seed(1000+i))
                wav(f'scratch_texto_{step:06d}',voc(fm,fp,fn))
                row['text_seconds']=int(fn[0])*c.hop/c.sample_rate
            rows.append(row)
        value=sum(r['mel_l1'] for r in rows)/len(rows)
        with (a.output/'metrics.jsonl').open('a') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
        print(f'[Holdout {step}] Mel L1 {value:.5f}',flush=True)
        if value<best:best=value;save('best_mel.pt')
        # Keep fixed step archives at evaluation; important for subjective audio selection.
        save(f'checkpoint_{step:06d}.pt')
        model.train()
    if not a.resume:evaluate();save('pilot.pt')
    start=time.monotonic();start_step=step;last_eval=step
    while step<a.steps and time.monotonic()-start<a.seconds:
        batch=collate([train[i] for i in torch.randint(len(train),(a.batch,),generator=rng).tolist()],device=device)
        teacher=1.-max(0.,min(1.,(step-a.teacher_hold)/a.teacher_ramp))
        opt.zero_grad(set_to_none=True)
        loss,parts=model.loss(batch,teacher,a.energy_weight,a.continuity_weight)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();step+=1
        if step%25==0:
            print(f'Step {step}/{a.steps} | loss {loss.item():.4f} | flow {parts["flow"].item():.4f} | duração {parts["duration"].item():.4f} | prosódia {parts["prosody"].item():.4f} | energia {parts["mel_energy"].item():.4f} | teacher {teacher:.2f} | {(step-start_step)/max(1,time.monotonic()-start):.2f} passos/s',flush=True)
        if step%a.measure_every==0:evaluate();save('pilot.pt');last_eval=step
    if step!=last_eval:evaluate()
    save('pilot.pt')
    print(f'Finished {step} | best {best:.5f} | {a.output}',flush=True)

if __name__=='__main__':main()
