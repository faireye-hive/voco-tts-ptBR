"""Synthesize text from a learned-prior Flow checkpoint, optionally compare prior-only."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
import soundfile as sf
from tiny_broca.config import Config
from tiny_broca.flow_tts_prior import FlowTTSPrior
from tiny_broca.modular import MelVocoder
from tiny_broca.train_modular_v41 import load_model
from tiny_broca.journal import file_hash
from tiny_broca.text import phonemize

DEFAULT_TEXTS=[
    'Olá! Hoje vamos testar a naturalidade da nossa voz em português brasileiro.',
    'A brisa suave da manhã atravessava as janelas da casa.',
    'Você acha que o resultado ficou bom? Eu acredito que podemos melhorar ainda mais.',
]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,action='append',required=True)
    p.add_argument('--vocoder',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--text',action='append')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--ode-steps',type=int)
    p.add_argument('--compare-prior',action='store_true')
    a=p.parse_args()
    if a.threads<1 or (a.ode_steps is not None and a.ode_steps<1):p.error('Invalid settings')
    torch.set_num_threads(a.threads);device=torch.device(a.device)
    paths=a.checkpoint;vocoder_sha=file_hash(a.vocoder)
    models=[];config=None
    for path in paths:
        ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        if ck['format'] not in ('flow-tts-prior-v1','flow-tts-prior-kaggle-v1'):raise ValueError(f'Not a learned-prior checkpoint: {path}')
        c=Config.from_dict(ck['config']);r=ck['recipe']
        if r['vocoder_sha']!=vocoder_sha or (config is not None and c!=config):raise ValueError('Incompatible configuration/vocoder')
        config=c
        model=FlowTTSPrior(c,r['width'],r['layers'],r['prior_width'],r['prior_layers'],r['noise_std']).to(device).eval()
        model.load_state_dict(ck['model'],strict=True)
        models.append((str(path),int(ck['step']),a.ode_steps or r['ode_steps'],model))
        print('Checkpoint:',path,'| passo:',ck['step'],flush=True)
        del ck
    c=config;voc=MelVocoder(c).to(device).eval();load_model(a.vocoder,'vocoder',voc,c)
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    with torch.inference_mode():
        for i,text in enumerate(a.text or DEFAULT_TEXTS,1):
            folder=a.output/f'frase_{i:02d}';folder.mkdir()
            (folder/'texto.txt').write_text(text,encoding='utf-8')
            ph=phonemize(text)
            args=(torch.tensor([ph.ids],device=device),torch.tensor([ph.stress],device=device),torch.tensor([len(ph)],device=device),
                  torch.tensor([c.speakers.index('M1')],device=device))
            audio={}
            for j,(path,step,steps,model) in enumerate(models,1):
                m,p,n=model.synthesize_features(*args,steps=steps,generator=torch.Generator(device=device).manual_seed(a.seed+i))
                y=voc(m,p,n)[0].cpu()
                if not torch.isfinite(y).all():raise ValueError('Nonfinite audio')
                audio[f'{j:02d}_{Path(path).stem}_step{step:06d}_flow']=y
                if a.compare_prior:
                    m,p,n=model.synthesize_features(*args,prior_only=True)
                    audio[f'{j:02d}_{Path(path).stem}_step{step:06d}_prior']=voc(m,p,n)[0].cpu()
            rms=lambda y:float(y.square().mean().sqrt())
            level=min([.04]+[.95*rms(y)/max(float(y.abs().max()),1e-8) for y in audio.values() if rms(y)>1e-6])
            row={'text':text,'models':{}}
            for name,y in audio.items():
                z=y*level/rms(y) if rms(y)>1e-6 else y
                sf.write(folder/f'{name}.wav',z.numpy(),c.sample_rate,subtype='PCM_16')
                row['models'][name]={'rms_original':rms(y),'seconds':len(y)/c.sample_rate}
            rows.append(row);print(f'Frase {i}: {text}',flush=True)
    (a.output/'report.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
    print('Áudios:',a.output,flush=True)
if __name__=='__main__':main()
