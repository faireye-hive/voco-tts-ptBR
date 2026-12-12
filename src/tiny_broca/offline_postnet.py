"""Offline residual Postnet V3; CPU, frozen acoustic and vocoder.

Only predicted Mel/pitch at inference. Oracle audio is diagnostic only.
"""
import argparse
import copy
import html
import json
import math
import os
import random
import re
import statistics
import unicodedata
from collections import deque
from pathlib import Path

import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from .config import Config
from .data import AnnotatedDataset, collate
from .journal import file_hash
from .modular import Acoustic, MelVocoder, FORMAT as MODULAR_FORMAT
from .text import phonemize
from .train import atomic_save, check_leakage
from .train_modular import PowerSpectralLoss

FORMAT = 'voco-low-postnet-v1'
LOCAL_CACHE = Path.home() / 'DEV/creator_dataset/tiny-broca-main/data'
DEFAULT_AC = Path('model/acoustic_075000.pt')
DEFAULT_SELECTION = Path('runs/offline-postnet-selection-20261211.json')
TEXTS = (
    'O pequeno barco azul atravessou o rio enquanto a chuva caía.',
    'Amanhã, vamos ouvir os passarinhos e preparar café na varanda.',
    'Meu robô prefere paçoca, mas nunca aprendeu a fazer bolo de cenoura.',
)


class LowPostnet(nn.Module):
    def __init__(self, c, low_bins, width=96, max_delta=3.):
        super().__init__()
        self.mean, self.scale = c.mel_mean, c.mel_scale
        self.low_bins, self.max_delta = low_bins, max_delta
        self.inp = nn.Conv1d(c.n_mels+2, width, 5, padding=2)
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d)
                                    for d in (1, 2, 4))
        self.out = nn.Conv1d(width, low_bins, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, mel, pitch, strength=1.):
        if mel.ndim != 3 or pitch.shape != (*mel.shape[:2], 2):
            raise ValueError('Incompatible Mel/pitch')
        h = F.gelu(self.inp(torch.cat(((mel-self.mean)/self.scale, pitch), -1).transpose(1,2)))
        for block in self.blocks:
            h = h + F.gelu(block(h))
        delta = self.max_delta * torch.tanh(self.out(h).transpose(1,2)/self.max_delta)
        return torch.cat((mel[..., :self.low_bins]+strength*delta, mel[..., self.low_bins:]), -1)


def lr_at(i, lr, warmup, schedule_steps):
    if i < warmup:
        return lr * (i+1)/warmup
    t = min(1., (i-warmup)/max(1, schedule_steps-warmup))
    return lr * (.1 + .45*(1+math.cos(math.pi*t)))


class Guard:
    def __init__(self, window, k, warm, hist=()):
        self.h = deque(hist, maxlen=window)
        self.k, self.warm = k, warm

    def ok(self, x):
        if not math.isfinite(x):
            return False
        if not self.h or self.k <= 0 or len(self.h) < self.warm:
            return True
        m = statistics.median(self.h)
        mad = statistics.median(abs(v-m) for v in self.h)
        return x <= m + self.k*1.4826*max(mad, .05*m, 1e-8)


def band_freq(c, spectral):
    if spectral.filters.shape != (c.n_mels, c.n_fft//2+1):
        raise ValueError('Spectral filterbank does not match acoustic configuration')
    return torch.fft.rfftfreq(c.n_fft, 1/c.sample_rate)[spectral.filters.argmax(1)]


def band_terms(pred, target, freq, cutoff, scale):
    cuts = [0.] + [v for v in (500., 1000., 2000., 4000., 8000.) if v < cutoff] + [cutoff]
    es, ss = [], []
    for a,b in zip(cuts, cuts[1:]):
        mask = (freq >= a) & (freq < b)
        if not bool(mask.any()):
            continue
        p,t = pred[...,mask],target[...,mask]
        pe,te = p.logsumexp(-1,keepdim=True),t.logsumexp(-1,keepdim=True)
        es.append((pe-te).abs().mean()/scale)
        ss.append(((p-pe)-(t-te)).abs().mean()/scale)
    if not es:
        raise ValueError('Empty correction band')
    return torch.stack(es).mean(),torch.stack(ss).mean()


def diff_loss(p,t,dim):
    if p.shape[dim] < 2:
        return p.new_zeros(())
    return (p.diff(dim=dim)-t.diff(dim=dim)).abs().mean()


def detail_loss(p,t):
    # Match local contrast, not only global roughness (which can reward noise).
    vals = []
    for dim in (-1,1):
        if p.shape[dim] < 2:
            continue
        pd,td=p.diff(dim=dim),t.diff(dim=dim)
        vals.append((pd.abs()-td.abs()).abs().mean())
    return sum(vals, p.new_zeros(()))


def mel_objective(pred,target,freq,cutoff,scale):
    band=freq<cutoff
    p,t=pred[...,band],target[...,band]
    e,s=band_terms(pred,target,freq,cutoff,scale)
    return ((p-t).abs().mean()+.25*(diff_loss(p,t,-1)+diff_loss(p,t,1)))/scale+.5*(e+s)


def trimmed_mean(losses, trim):
    if not bool(torch.isfinite(losses).all()):
        raise FloatingPointError('Nonfinite per-sample loss')
    k=max(1, len(losses)-math.floor(len(losses)*trim))
    ids=losses.detach().argsort()[:k]
    return losses[ids].mean(),len(losses)-k


def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def text_key(text):
    return ' '.join(re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKC',text).casefold()).split())


def voice_key(row):
    prov=row.get('provenance',{})
    ref=prov.get('reference_audio')
    speaker=prov.get('speaker_id') or row.get('speaker_id')
    teacher=prov.get('teacher_model')
    if teacher:
        return ('synthetic',str(prov.get('batch')),str(ref),str(teacher)) if ref else None
    if speaker:
        return ('recorded',str(prov.get('batch')),str(speaker),'')
    if ref:
        return ('recorded-reference',str(prov.get('batch')),str(ref),'')
    return None


def load_selection(path, annotations, features, c):
    s=json.loads(path.read_text())
    ds={k:AnnotatedDataset(annotations/f'{k}.jsonl',c,features,cache=False)
        for k in ('train','validation')}
    if ds['train'].annotation!=ds['validation'].annotation:
        raise ValueError('Annotation fingerprints differ')
    check_leakage(ds['train'],ds['validation'])
    if (s.get('version')!=1 or s['config']!=json.loads(json.dumps(c.to_dict())) or
        s['manifest_hashes']!={k:d.fingerprint for k,d in ds.items()} or
        s['annotation']!=ds['train'].annotation):
        raise ValueError('Selection and dataset mismatch')
    all_train={text_key(r['text']) for r in ds['train'].rows}
    seen_ids,seen_text=set(),set()
    result={}
    for split,d in ds.items():
        lookup={r['id']:i for i,r in enumerate(d.rows)}
        result[split]=[]
        for rec in s['splits'][split]:
            i=lookup[rec['id']]
            row=d.rows[i]
            t=text_key(row['text'])
            p=(d.root/row['path']).resolve()
            if (not p.is_relative_to(d.root.resolve()) or row['id'] in seen_ids or
                not t or t in seen_text or row['text']!=rec['text'] or row['path']!=rec['path'] or
                row['speaker']!=s['speaker'] or voice_key(row)!=tuple(s['voice_group']) or
                (split=='validation' and t in all_train) or file_hash(p)!=rec['feature_sha256']):
                raise ValueError('Changed, overlapping or incompatible selection')
            seen_ids.add(row['id'])
            seen_text.add(t)
            result[split].append(d[i])
        if not result[split]:
            raise ValueError('Empty selection split')
    return s,result


def load_models(a):
    ac_state=torch.load(a.acoustic,map_location='cpu',weights_only=True)
    if ac_state.get('format')!=MODULAR_FORMAT or ac_state.get('kind')!='acoustic':
        raise ValueError('Expected portable acoustic checkpoint')
    c=Config.from_dict(ac_state['config'])
    if (c.sample_rate,c.n_fft,c.hop,c.n_mels)!=(24000,1024,256,80):
        raise ValueError('Expected modular 24 kHz/1024/256/80 configuration')
    ac=Acoustic(c).eval().requires_grad_(False)
    ac.load_state_dict(ac_state['model'])
    del ac_state
    v=torch.load(a.vocoder,map_location='cpu',weights_only=True)
    if v.get('format')!=MODULAR_FORMAT or v.get('kind')!='vocoder' or v.get('config')!=c.to_dict():
        raise ValueError('Incompatible vocoder checkpoint')
    voc=MelVocoder(c).eval().requires_grad_(False)
    voc.load_state_dict(v['model'])
    return c,ac,voc


@torch.inference_mode()
def pair(ac,item,c):
    b=collate([item],'cpu')
    mel,p,_,fm,_=ac(b,0.)
    if not torch.equal(fm.sum(1),b['frame_lengths']):
        raise ValueError('Alignment mismatch')
    n=int(b['frame_lengths'][0])
    out={'predicted':mel[0,:n].float().clone(),'real':b['mel'][0,:n].float().clone(),
         'pp':ac.hard_prosody(p)[0,:n,:2].float().clone(),
         'rp':b['prosody'][0,:n,:2].float().clone(),'wave':b['wave'][0,:n*c.hop].float().clone()}
    if n<1 or out['wave'].numel()!=n*c.hop or out['predicted'].shape!=out['real'].shape:
        raise ValueError('Invalid paired frames/wave')
    if not all(bool(torch.isfinite(x).all()) for x in out.values()):
        raise ValueError('Nonfinite paired data')
    return out


def crop_batch(rows,step,seed,batch,segment,context,hop):
    rng=random.Random(seed+step)
    chosen=[rows[rng.randrange(len(rows))] for _ in range(batch)]
    size=min(segment,*(len(q['predicted']) for q in chosen))
    out=[]
    for q in chosen:
        n=len(q['predicted'])
        start=rng.randrange(n-size+1)
        ids=torch.arange(start-context,start+size+context).clamp(0,n-1)
        out.append((q['predicted'][ids],q['pp'][ids],q['real'][start:start+size],
                    q['wave'][start*hop:(start+size)*hop] if 'wave' in q else torch.empty(0)))
    return (*[torch.stack(x) for x in zip(*out)],size)


def audio_objective(voc,spectral,corrected,pitch,wave,size,context,hop):
    # Keep autograd through frozen vocoder; discard context waveform.
    generated=voc(corrected,pitch)[:,context*hop:(context+size)*hop]
    if generated.shape!=wave.shape:
        raise ValueError('Waveform alignment mismatch')
    lengths=torch.full((len(wave),),size*hop,dtype=torch.long,device=wave.device)
    stft,am=spectral(generated,wave,lengths)
    return .25*stft+.5*am


@torch.inference_mode()
def evaluate(net,voc,rows,c,spectral,freq,cutoff):
    net.eval()
    scores=[]
    band=freq<cutoff
    for q in rows:
        p,pp,r=q['predicted'][None],q['pp'][None],q['real'][None]
        m=net(p,pp)
        w=voc(m,pp)
        lengths=torch.tensor([q['wave'].numel()])
        stft,am=spectral(w,q['wave'][None],lengths)
        e,s=band_terms(m,r,freq,cutoff,1.)
        detail=m[...,band].diff(dim=-1).abs().mean()/r[...,band].diff(dim=-1).abs().mean().clamp_min(1e-8)
        scores.append(dict(audio_mel=float(am),audio_stft=float(stft),
            low_mae=float((m[...,band]-r[...,band]).abs().mean()),low_energy=float(e),
            low_shape=float(s),low_detail_ratio=float(detail),delta_abs=float((m-p).abs().mean())))
    return {k:statistics.mean(row[k] for row in scores) for k in scores[0]}


@torch.inference_mode()
def free_features(ac,c,text):
    ph=phonemize(text)
    if not ph.ids:
        raise ValueError('No phonemes')
    m,p,n=ac.synthesize_features(torch.tensor([ph.ids]),torch.tensor([ph.stress]),
        torch.tensor([len(ph.ids)]),torch.tensor([c.speakers.index('M1')]))
    return m[:,:int(n[0])],p[:,:int(n[0])]


def save_section(dest,label,text,waves,rate):
    dest.mkdir(parents=True,exist_ok=False)
    if not all(bool(torch.isfinite(w).all()) for w in waves.values()):
        raise ValueError('Nonfinite diagnostic audio')
    gain=min(1.,.95/max(1e-8,max(float(w.abs().max()) for w in waves.values())))
    parts=[f'<section><h2>{html.escape(label)}</h2><p>{html.escape(text)}</p>']
    for name,w in waves.items():
        sf.write(dest/f'{name}.wav',(w*gain).detach().cpu().numpy(),rate,subtype='FLOAT')
        parts.append(f'<p>{name}<br><audio controls preload="none" src="{dest.name}/{name}.wav"></audio></p>')
    return ''.join(parts)+'</section>'


def player(dest,sections):
    (dest/'ouvir.html').write_text('<!doctype html><html lang="pt-BR"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Postnet V3</title>'
        '<style>body{font:16px system-ui;max-width:900px;margin:auto;padding:16px}'
        'section{border-bottom:1px solid #888;padding:12px}audio{width:100%}</style>'
        '<h1>Postnet V3 — comparação</h1><p>Oracle usa referência; síntese livre não.</p>'
        +''.join(sections)+'</html>',encoding='utf-8')


@torch.inference_mode()
def make_player(ac,voc,net,c,items,selection,dest):
    dest.mkdir(parents=True,exist_ok=False)
    sections=[]
    for i,item in enumerate(items['validation'][:2]):
        q=pair(ac,item,c)
        p,r,pp,rp=(q[k][None] for k in ('predicted','real','pp','rp'))
        oracle=p.clone()
        oracle[...,:net.low_bins]=r[...,:net.low_bins]
        corrected=net(p,pp)
        waves={'reference':q['wave'],'A_real_mel_real_pitch':voc(r,rp)[0],
               'B_real_mel_pred_pitch':voc(r,pp)[0],'C_pred_mel_real_pitch':voc(p,rp)[0],
               'original_aligned':voc(p,pp)[0],'postnet_aligned':voc(corrected,pp)[0],
               'postnet_real_pitch':voc(corrected,rp)[0],'oracle_low_real':voc(oracle,pp)[0]}
        b=collate([item],'cpu')
        fm,fp,n=ac.synthesize_features(b['tokens'],b['stress'],b['token_lengths'],b['speakers'])
        fm,fp=fm[:,:int(n[0])],fp[:,:int(n[0])]
        waves.update(original_full=voc(fm,fp)[0],postnet_full=voc(net(fm,fp),fp)[0])
        sections.append(save_section(dest/f'valid_{i:02d}',f'Validação {i}',
            selection['splits']['validation'][i]['text'],waves,c.sample_rate))
    for i,text in enumerate(TEXTS):
        m,p=free_features(ac,c,text)
        waves={'original':voc(m,p)[0]}
        for strength in (.5,.75,1.,1.25):
            waves[f'postnet_{int(strength*100)}']=voc(net(m,p,strength),p)[0]
        sections.append(save_section(dest/f'frase_nova_{i:02d}',f'Texto livre {i+1}',text,waves,c.sample_rate))
    player(dest,sections)


def verify_weights(state,recipe):
    keys=('acoustic_sha256','vocoder_sha256','low_bins','width','max_delta')
    if state.get('format')!=FORMAT or any(state['recipe'].get(k)!=recipe[k] for k in keys):
        raise ValueError('Incompatible Postnet/base checkpoints or architecture')


def portable(net,recipe,step):
    return dict(format=FORMAT,recipe=recipe,step=step,model=net.state_dict())


def train(a):
    if (min(a.steps,a.schedule_steps,a.batch,a.segment,a.threads,a.save_every,a.guard_window,a.max_skip)<1
        or a.context<9 or a.segment<16 or not 0<=a.warmup<a.schedule_steps or
        not 0<=a.trim<.9 or not 0<=a.ema<1 or a.guard_warm<1 or
        not all(math.isfinite(x) for x in (a.lr,a.detail,a.audio_weight,a.cutoff,a.guard_k))
        or a.lr<=0 or min(a.detail,a.audio_weight,a.guard_k)<0 or a.cutoff<=0):
        raise ValueError('Invalid training settings')
    if a.resume and a.init_postnet:
        raise ValueError('Use resume or init-postnet, not both')
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    c,ac,voc=load_models(a)
    spectral=PowerSpectralLoss(c.sample_rate)
    freq=band_freq(c,spectral)
    low=int((freq<a.cutoff).sum())
    if not 2<=low<=c.n_mels or a.cutoff>c.sample_rate/2:
        raise ValueError('Invalid correction band')
    if not torch.equal(freq<a.cutoff,torch.arange(c.n_mels)<low):
        raise ValueError('Noncontiguous correction band')
    net=LowPostnet(c,low)
    recipe=dict(version=3,acoustic_sha256=file_hash(a.acoustic),vocoder_sha256=file_hash(a.vocoder),
        selection_sha256=file_hash(a.selection),config=c.to_dict(),low_bins=low,cutoff=a.cutoff,
        width=96,max_delta=3.,seed=a.seed,lr=a.lr,warmup=a.warmup,schedule_steps=a.schedule_steps,
        batch=a.batch,segment=a.segment,context=a.context,trim=a.trim,guard_k=a.guard_k,
        guard_window=a.guard_window,guard_warm=a.guard_warm,max_skip=a.max_skip,
        detail=a.detail,ema=a.ema,audio_weight=a.audio_weight,threads=a.threads,
        torch=str(torch.__version__),
        code={n:file_hash(Path(__file__).with_name(n)) for n in
              ('offline_postnet.py','modular.py','model.py','data.py','losses.py','train_modular.py')})
    selection,items=load_selection(a.selection,a.annotations,a.features,c)
    out=a.output
    state=None
    cache=out/'pairs.pt'
    if a.resume:
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        if state.get('format')!=FORMAT or state['recipe']!=recipe or a.steps<state['step']:
            raise ValueError('Incompatible resume recipe; start a new experiment')
        if file_hash(cache)!=state['pairs_sha256']:
            raise ValueError('Cache changed')
        obj=torch.load(cache,map_location='cpu',weights_only=True)
        if obj['recipe']!=recipe:
            raise ValueError('Cache recipe mismatch')
        rows=obj['rows']
        del obj
    else:
        if a.init_postnet:
            init=torch.load(a.init_postnet,map_location='cpu',weights_only=True)
            verify_weights(init,recipe)
            net.load_state_dict(init['model'])
            del init
        out.mkdir(parents=True,exist_ok=False)
        atomic_json(out/'recipe.json',recipe)
        rows={}
        for split in ('train','validation'):
            rows[split]=[]
            for i,item in enumerate(items[split]):
                q=pair(ac,item,c)
                # Clone outside inference_mode so autograd may save cached tensors.
                keep=('predicted','real','pp','rp','wave') if split=='validation' else (
                    ('predicted','real','pp','wave') if a.audio_weight else ('predicted','real','pp'))
                rows[split].append({k:q[k].clone() for k in keep})
                if (i+1)%32==0:
                    print('CACHE',split,i+1,flush=True)
        atomic_save(dict(recipe=recipe,rows=rows),cache)
    pairs_sha=file_hash(cache)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr)
    step=updates=skipped=streak=0
    history=[]
    best=None
    lg=Guard(a.guard_window,a.guard_k,a.guard_warm)
    gg=Guard(a.guard_window,a.guard_k,a.guard_warm)
    ema=copy.deepcopy(net).requires_grad_(False)
    if state:
        net.load_state_dict(state['raw'])
        ema.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        step,updates,skipped,streak=(state[k] for k in ('step','updates','skipped','streak'))
        history,best=state['history'],state['best']
        lg.h.extend(state['loss_hist'])
        gg.h.extend(state['grad_hist'])
        del state

    def save():
        nonlocal best
        v=evaluate(ema,voc,rows['validation'],c,spectral,freq,a.cutoff)
        if not all(math.isfinite(x) for x in v.values()):
            raise FloatingPointError('Invalid validation')
        history.append(dict(step=step,updates=updates,skipped=skipped,validation=v))
        print('VALIDATION',step,v,flush=True)
        ck=portable(ema,recipe,step)
        atomic_save(ck,out/f'postnet_{step:06d}.pt')
        if best is None or v['audio_mel']<best['audio_mel']:
            best=dict(step=step,audio_mel=v['audio_mel'])
            atomic_save(ck,out/'best.pt')
        atomic_save(dict(**ck,raw=net.state_dict(),optimizer=opt.state_dict(),
            history=history,best=best,pairs_sha256=pairs_sha,updates=updates,skipped=skipped,
            streak=streak,loss_hist=list(lg.h),grad_hist=list(gg.h)),out/'last.pt')
        atomic_json(out/'metrics.json',history)

    if not a.resume:
        save()
    for k in range(step,a.steps):
        m,p,r,w,size=crop_batch(rows['train'],k,a.seed,a.batch,a.segment,a.context,c.hop)
        rate=lr_at(k,a.lr,a.warmup,a.schedule_steps)
        for g in opt.param_groups:
            g['lr']=rate
        net.train()
        opt.zero_grad(set_to_none=True)
        correction=net(m,p)
        center=correction[:,a.context:a.context+size]
        each=[]
        for i in range(len(m)):
            y,t=center[i:i+1],r[i:i+1]
            loss=mel_objective(y,t,freq,a.cutoff,c.mel_scale)
            if a.detail:
                loss=loss+a.detail*detail_loss(y[...,:low],t[...,:low])/c.mel_scale
            if a.audio_weight:
                loss=loss+a.audio_weight*audio_objective(voc,spectral,correction[i:i+1],
                    p[i:i+1],w[i:i+1],size,a.context,c.hop)
            each.append(loss)
        loss,dropped=trimmed_mean(torch.stack(each),a.trim)
        lv=float(loss.detach())
        gn=float('nan')
        if lg.ok(lv):
            loss.backward()
            gn=float(torch.nn.utils.clip_grad_norm_(net.parameters(),10.,error_if_nonfinite=False))
        step=k+1
        if not lg.ok(lv) or not gg.ok(gn):
            opt.zero_grad(set_to_none=True)
            skipped+=1
            streak+=1
            print('SKIP',step,lv,gn,flush=True)
            if streak>=a.max_skip:
                lg.h.clear()
                gg.h.clear()
                streak=0
        else:
            opt.step()
            updates+=1
            streak=0
            lg.h.append(lv)
            gg.h.append(gn)
            d=min(a.ema,(1+updates)/(10+updates))
            with torch.no_grad():
                for e,q in zip(ema.parameters(),net.parameters()):
                    e.mul_(d).add_(q,alpha=1-d)
            if step%50==0 or step==1:
                print('TRAIN',step,lv,'lr',rate,'grad',gn,'dropped',dropped,'skipped',skipped,flush=True)
        if step%a.save_every==0 or step==a.steps:
            save()
    if file_hash(a.acoustic)!=recipe['acoustic_sha256'] or file_hash(a.vocoder)!=recipe['vocoder_sha256']:
        raise ValueError('Base checkpoint changed')
    best_state=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(best_state['model'])
    dest=out/f'listen_best_{best_state["step"]:06d}_after_{step:06d}'
    if not dest.exists():
        make_player(ac,voc,net.eval(),c,items,selection,dest)
    print('DONE',best,'updates',updates,'skipped',skipped,'player',dest/'ouvir.html',flush=True)


def inference(a):
    torch.set_num_threads(a.threads)
    c,ac,voc=load_models(a)
    state=torch.load(a.postnet,map_location='cpu',weights_only=True)
    r=state['recipe']
    verify_weights(state,dict(r,acoustic_sha256=file_hash(a.acoustic),vocoder_sha256=file_hash(a.vocoder)))
    net=LowPostnet(c,r['low_bins'],r['width'],r['max_delta']).eval().requires_grad_(False)
    net.load_state_dict(state['model'])
    if a.action=='listen':
        s,items=load_selection(a.selection,a.annotations,a.features,c)
        make_player(ac,voc,net,c,items,s,a.output)
    else:
        if not all(math.isfinite(x) and 0<=x<=1.5 for x in a.strength):
            raise ValueError('Strength must be between 0 and 1.5')
        with torch.inference_mode():
            m,p=free_features(ac,c,a.text)
            waves={'original':voc(m,p)[0]}
            for x in a.strength:
                waves[f'postnet_{x:g}']=voc(net(m,p,x),p)[0]
            a.output.mkdir(parents=True,exist_ok=False)
            player(a.output,[save_section(a.output/'texto','Texto livre',a.text,waves,c.sample_rate)])
    print(a.output/'ouvir.html')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    def common(p):
        p.add_argument('--acoustic',type=Path,default=DEFAULT_AC)
        p.add_argument('--vocoder',type=Path,required=True,help='Explicit checkpoint for reproducible comparisons')
        p.add_argument('--output',type=Path,required=True)
        p.add_argument('--threads',type=int,default=2)
    def data(p):
        p.add_argument('--selection',type=Path,default=DEFAULT_SELECTION)
        p.add_argument('--annotations',type=Path,default=LOCAL_CACHE/'annotations-batch1-m1')
        p.add_argument('--features',type=Path,default=LOCAL_CACHE/'features-batch1-m1')
    t=sub.add_parser('train')
    common(t)
    data(t)
    for name,typ,default in (
        ('steps',int,3000),('schedule-steps',int,3000),('save-every',int,100),
        ('batch',int,4),('segment',int,96),('context',int,32),('seed',int,2026),
        ('lr',float,3e-4),('warmup',int,100),('cutoff',float,4000.),
        ('trim',float,0.),('guard-k',float,0.),('guard-window',int,100),
        ('guard-warm',int,20),('max-skip',int,25),('detail',float,.1),
        ('ema',float,.995),('audio-weight',float,0.)):
        t.add_argument('--'+name,type=typ,default=default)
    t.add_argument('--resume',action='store_true')
    t.add_argument('--init-postnet',type=Path)
    for action in ('synth','listen'):
        p=sub.add_parser(action)
        common(p)
        p.add_argument('--postnet',type=Path,required=True)
        if action=='listen':
            data(p)
        else:
            p.add_argument('--text',required=True)
            p.add_argument('--strength',type=float,nargs='+',default=[.5,.75,1.,1.25])
    a=parser.parse_args()
    (train if a.action=='train' else inference)(a)


if __name__=='__main__':
    main()
