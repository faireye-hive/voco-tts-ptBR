"""Estimate output F0 residuals against the frozen Acoustic's predicted F0."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from tiny_broca.config import Config
from tiny_broca.modular import Acoustic
from tiny_broca.train_modular_v41 import load_model
from tiny_broca.text import phonemize

def tracked(w,f0,voiced,c):
    N=1536
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(w,(N//2,N//2)),N)[::c.hop][:len(f0)]
    result=np.full(len(f0),np.nan); confidence=np.zeros(len(f0))
    envelope=np.sqrt(np.mean(frames**2,axis=1))
    for i in np.flatnonzero(voiced & (envelope>1e-4)):
        x=frames[i].astype('float64'); x-=x.mean()
        expected=c.sample_rate/f0[i]; lo=max(24,int(expected*.72)); hi=min(480,int(expected*1.4))
        if lo>=hi: continue
        lags=np.arange(lo,hi+1)
        corr=np.correlate(x,x,'full')[N-1+lags]
        e=np.r_[0,np.cumsum(x*x)]
        corr/=np.sqrt(np.maximum(e[N-lags]*(e[N]-e[lags]),1e-14))
        j=np.argmax(corr); confidence[i]=corr[j]
        if corr[j]<.6: continue
        lag=float(lags[j])
        if 0<j<len(corr)-1:
            denom=corr[j-1]-2*corr[j]+corr[j+1]
            if abs(denom)>1e-8: lag+=np.clip(.5*(corr[j-1]-corr[j+1])/denom,-.5,.5)
        result[i]=12*np.log2(c.sample_rate/lag/f0[i])
    return result,confidence

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--acoustic',type=Path,required=True)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--tags',nargs='+',required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    c=Config.from_dict(torch.load(a.acoustic,map_location='cpu',weights_only=True)['config'])
    ac=Acoustic(c).eval();load_model(a.acoustic,'acoustic',ac,c)
    rows=[]
    with torch.inference_mode():
        for folder in sorted(a.directory.glob('frase_*')):
            ph=phonemize((folder/'texto.txt').read_text())
            _,pitch,n=ac.synthesize_features(torch.tensor([ph.ids]),torch.tensor([ph.stress]),torch.tensor([len(ph)]),torch.tensor([0]))
            f0=(c.pitch_reference_hz*pitch[0,:,0].exp()).numpy(); voiced=(pitch[0,:,1]>.5).numpy()
            tracks={}
            for tag in a.tags:
                w,sr=sf.read(folder/f'{tag}.wav')
                assert sr==c.sample_rate and len(w)==len(f0)*c.hop
                tracks[tag]=tracked(w,f0,voiced,c)
            common=voiced & np.logical_and.reduce([np.isfinite(t[0]) for t in tracks.values()])
            pair=common[1:] & common[:-1]
            row={'phrase':folder.name,'common_voiced_frames':int(common.sum()),'adjacent_pairs':int(pair.sum()),'models':{}}
            for tag,(x,conf) in tracks.items():
                diff=np.abs(np.diff(x)[pair])
                row['models'][tag]={'f0_abs_error_semitones':float(np.median(np.abs(x[common]))) if common.any() else None,
                    'jump_residual_p90_semitones':float(np.quantile(diff,.9)) if pair.any() else None,
                    'pitch_confidence_voiced_mean':float(np.mean(conf[voiced])) if voiced.any() else None,
                    'valid_voiced_fraction':float(np.isfinite(x[voiced]).mean()) if voiced.any() else None}
            rows.append(row)
    summary={}
    for tag in a.tags:
        summary[tag]={k:round(float(np.mean([r['models'][tag][k] for r in rows if r['models'][tag][k] is not None])),4) for k in rows[0]['models'][tag]}
    result={'common_voiced_frames':sum(r['common_voiced_frames'] for r in rows),'summary':summary,'phrases':rows}
    (a.directory/'pitch_diagnostic.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print(json.dumps({k:v for k,v in result.items() if k!='phrases'},indent=2))
if __name__=='__main__': main()
