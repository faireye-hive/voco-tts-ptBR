"""Compare Direct Flow inference with and without energy-guided ODE integration."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
import soundfile as sf
from tiny_broca.config import Config
from tiny_broca.modular import Acoustic,MelVocoder
from tiny_broca.acoustic_flow_direct import AcousticFlowDirect
from tiny_broca.flow_energy import sample_energy
from tiny_broca.train_modular_v41 import load_model
from tiny_broca.journal import file_hash
from tiny_broca.text import phonemize

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('checkpoint','acoustic','vocoder','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--bundle',type=Path)
    p.add_argument('--holdout',type=int,default=2)
    p.add_argument('--text',action='append',default=[])
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--tracking',type=float,default=.55)
    p.add_argument('--continuity',type=float,default=.9)
    p.add_argument('--max-db',type=float,default=5.)
    p.add_argument('--quiet-db',type=float,default=6.)
    a=p.parse_args()
    if not a.bundle and not a.text:p.error('Provide --bundle or --text')
    if min(a.threads,a.holdout)<1 or not 0<=a.tracking<=1 or not 0<=a.continuity<=1 or min(a.max_db,a.quiet_db)<0:p.error('Invalid limits')
    torch.set_num_threads(a.threads);device=torch.device(a.device)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    if ck['format']!='mel-flow-direct-v1':raise ValueError('Invalid checkpoint')
    c=Config.from_dict(ck['config']);r=ck['recipe'];step=ck['step']
    for k,path in [('acoustic_sha',a.acoustic),('vocoder_sha',a.vocoder)]:
        if r[k]!=file_hash(path):raise ValueError(f'Incompatible {path}')
    base=Acoustic(c);load_model(a.acoustic,'acoustic',base,c)
    model=AcousticFlowDirect(base,r['width'],r['layers']).to(device).eval()
    model.flow.load_state_dict(ck['flow'],strict=True)
    voc=MelVocoder(c).to(device).eval();load_model(a.vocoder,'vocoder',voc,c)
    examples=[]
    if a.bundle:
        if r['bundle_sha']!=file_hash(a.bundle):raise ValueError('Bundle differs from the training checkpoint')
        b=torch.load(a.bundle,map_location='cpu',weights_only=True,mmap=True)
        authored=[s for s in b['samples'][b['train_count']:] if 'durations' in s]
        examples.extend((s['text'],s) for s in authored[:a.holdout])
    examples.extend((t,None) for t in a.text)
    a.output.mkdir(parents=True,exist_ok=False)
    report=[]
    with torch.inference_mode():
        for i,(text,ref) in enumerate(examples):
            if ref:
                args=(ref['tokens'][None].to(device),ref['stress'][None].to(device),
                      torch.tensor([len(ref['tokens'])],device=device),torch.tensor([ref['speaker']],device=device))
            else:
                ph=phonemize(text)
                args=(torch.tensor([ph.ids],device=device),torch.tensor([ph.stress],device=device),
                      torch.tensor([len(ph)],device=device),torch.tensor([c.speakers.index('M1')],device=device))
            h,prosody,mask,n=model.conditioning(*args)
            folder=a.output/f'frase_{i+1:02d}';folder.mkdir()
            (folder/'texto.txt').write_text(text,encoding='utf-8')
            cases=[('01_direct_sem_controle',0.,0.,0.,0.),
                   ('02_energia_leve',.25,.55,3.,0.),
                   ('03_energia_forte',a.tracking,a.continuity,a.max_db,0.),
                   ('04_energia_pausas',a.tracking,a.continuity,max(a.max_db,a.quiet_db),a.quiet_db)]
            row={'text':text,'checkpoint_step':step,'seed':a.seed+i,'models':{}}
            for name,track,cont,db,qdb in cases:
                x=sample_energy(model.flow,c,h,prosody,mask,r['ode_steps'],torch.Generator(device=device).manual_seed(a.seed+i),
                                tracking=track,continuity=cont,max_db=db,quiet_db=qdb)
                y=voc(x*c.mel_scale+c.mel_mean,prosody[...,:2],n)[0].cpu()
                assert torch.isfinite(y).all()
                sf.write(folder/f'{name}.wav',y.numpy(),c.sample_rate,subtype='FLOAT')
                row['models'][name]={'tracking':track,'continuity':cont,'max_db':db,'quiet_db':qdb,'rms':float(y.square().mean().sqrt()),
                                      'seconds':len(y)/c.sample_rate}
            if ref:sf.write(folder/'00_original.wav',ref['wave'].numpy(),c.sample_rate,subtype='FLOAT')
            report.append(row);print(f'Frase {i+1}: {text}',flush=True)
    (a.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('Checkpoint:',step,'| áudios:',a.output,flush=True)

if __name__=='__main__':main()
