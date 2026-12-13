"""Compare frozen 100k TTS and trained Flow from text, without training."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
import soundfile as sf
from tiny_broca.config import Config
from tiny_broca.acoustic_flow import AcousticFlow
from tiny_broca.flow_harmonic import sample_harmonic
from tiny_broca.modular import MelVocoder
from tiny_broca.train_modular_v41 import load_model
from tiny_broca.text import phonemize

DEFAULT_TEXTS = [
    'Hoje o céu amanheceu limpo, e a brisa fresca atravessou a janela da sala.',
    'Você realmente acredita que podemos fazer isso?',
    'O rato roeu a roupa do rei de Roma.',
    'Quando o trem chegou à estação, Bruno guardou seu livro e procurou a saída.',
]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def load_flow(path, acoustic, vocoder, device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['format'] not in ('mel-flow-v1','mel-flow-kaggle-v1'):
        raise ValueError(f'Formato não suportado: {ck["format"]}')
    c=Config.from_dict(ck['config']); r=ck['recipe']
    for k,p in [('acoustic_sha',acoustic),('vocoder_sha',vocoder)]:
        if digest(p)!=r[k]: raise ValueError(f'Checkpoint congelado incompatível: {p}')
    for filename in ('acoustic_flow.py','modular.py','data.py'):
        want=r.get('code_hashes',{}).get(filename)
        if want and digest(ROOT/'src/tiny_broca'/filename)!=want:
            raise ValueError(f'Código incompatível com checkpoint: {filename}')
    model=AcousticFlow(c,r['width'],r['layers'],r['noise_std'])
    load_model(acoustic,'acoustic',model.prior,c)
    model.flow.load_state_dict(ck['flow'],strict=True)
    return model.to(device).eval(),c,int(ck['step']),int(r['ode_steps'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--flow',type=Path,required=True)
    p.add_argument('--acoustic',type=Path,required=True)
    p.add_argument('--vocoder',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--compare',type=Path,action='append',default=[])
    p.add_argument('--blend',type=int,action='append',default=[],help='Percent of the primary Flow Mel (1-99), mixed with the baseline log-Mel before vocoding')
    p.add_argument('--harmonic-test',action='store_true',help='Compare pitch-aligned temporal and harmonic velocity constraints')
    p.add_argument('--text',action='append')
    p.add_argument('--bundle',type=Path,help='Optional local reference recordings; not proven unseen by the 15k run')
    p.add_argument('--holdout',type=int,default=2)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--ode-steps',type=int,default=None)
    a=p.parse_args()
    if a.threads<1 or a.holdout<0 or (a.ode_steps is not None and a.ode_steps<1): p.error('Invalid limits')
    if any(not 0<weight<100 for weight in a.blend): p.error('--blend must be 1 to 99')
    torch.set_num_threads(a.threads)
    device=torch.device(a.device)
    paths=[a.flow]+a.compare
    models=[load_flow(path,a.acoustic,a.vocoder,device) for path in paths]
    c=models[0][1]
    if any(config!=c for _,config,_,_ in models): raise ValueError('Configuração diferente')
    voc=MelVocoder(c).to(device).eval()
    load_model(a.vocoder,'vocoder',voc,c)
    examples=[(text,None) for text in (a.text or DEFAULT_TEXTS)]
    if a.bundle:
        b=torch.load(a.bundle,map_location='cpu',weights_only=True,mmap=True)
        if Config.from_dict(b['config'])!=c: raise ValueError('Bundle incompatível')
        examples.extend((s['text'],s) for s in b['samples'][b['train_count']:b['train_count']+a.holdout])
    a.output.mkdir(parents=True,exist_ok=False)
    report=[]
    with torch.inference_mode():
        for i,(text,ref) in enumerate(examples,1):
            folder=a.output/f'frase_{i:02d}'; folder.mkdir()
            phones=phonemize(text)
            args=(torch.tensor([phones.ids],device=device),torch.tensor([phones.stress],device=device),
                  torch.tensor([len(phones)],device=device),torch.tensor([c.speakers.index('M1')],device=device))
            prior,h,prosody,mask,n=models[0][0].conditioning(*args)
            pitch=prosody[...,:2]
            aud={}
            if ref:
                aud['00_original']=ref['wave'].float().cpu()
                m=ref['mel'].float()[None].to(device)
                q=ref['prosody'][...,:2] if 'prosody' in ref else ref['pitch']
                rn=torch.tensor([m.shape[1]],device=device)
                aud['01_mel_real_pitch_real']=voc(m,q.float()[None].to(device),rn)[0].cpu()
            baseline_mel=prior*c.mel_scale+c.mel_mean
            aud['02_acoustic_100k']=voc(baseline_mel,pitch,n)[0].cpu()
            for j,(model,_,step,steps) in enumerate(models,3):
                # Same text, predicted duration/pitch, and random seed for all.
                gen=torch.Generator(device=device).manual_seed(a.seed+i)
                mel=model.flow.sample(prior,h,prosody,mask,a.ode_steps or steps,gen)*c.mel_scale+c.mel_mean
                aud[f'{j:02d}_flow_{step:06d}']=voc(mel,pitch,n)[0].cpu()
                if j==3:
                    for weight in sorted(set(a.blend)):
                        mixed=torch.lerp(baseline_mel,mel,weight/100.)
                        aud[f'blend_{weight:02d}_flow_{step:06d}']=voc(mixed,pitch,n)[0].cpu()
                    if a.harmonic_test:
                        for name,temporal,harmonic in [('04_temporal',.8,0.),('05_harmonicos',0.,.9),('06_ambos',.8,.9)]:
                            stable=sample_harmonic(model.flow,c,prior,h,prosody,mask,a.ode_steps or steps,
                                torch.Generator(device=device).manual_seed(a.seed+i),temporal,harmonic)
                            aud[name]=voc(stable*c.mel_scale+c.mel_mean,pitch,n)[0].cpu()
            if not all(torch.isfinite(y).all() for y in aud.values()): raise ValueError('Áudio não finito')
            rms=lambda y:float(y.square().mean().sqrt())
            level=min([.04]+[.95*rms(y)/max(float(y.abs().max()),1e-8) for y in aud.values() if rms(y)>1e-6])
            row={'text':text,'reference_id':str(ref['id']) if ref else None,'audios':{}}
            (folder/'texto.txt').write_text(text,encoding='utf-8')
            for name,y in aud.items():
                z=y*level/rms(y) if rms(y)>1e-6 else y
                sf.write(folder/f'{name}.wav',z.numpy(),c.sample_rate,subtype='PCM_16')
                row['audios'][name]={'rms_original':rms(y),'seconds':len(y)/c.sample_rate}
            report.append(row)
            print(f'Frase {i}: {text}',flush=True)
    (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('WAVs:',a.output,flush=True)

if __name__=='__main__': main()
