"""Deterministic TTS listening/ASR/quality benchmark helpers (no training)."""
import math,re,unicodedata
from collections import defaultdict

def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]

def normalized_words(text):
    from tiny_broca.text import normalize_text
    if not text or not text.strip():return []
    try:s=normalize_text(text)
    except ValueError:s=text.lower()
    s=unicodedata.normalize('NFC',s.lower())
    return re.findall(r'[^\W_]+',s,flags=re.UNICODE)

def asr_errors(ref,hyp):
    a,b=normalized_words(ref),normalized_words(hyp)
    ca,cb=''.join(a),''.join(b)
    return dict(word_errors=edit_distance(a,b),words=len(a),char_errors=edit_distance(ca,cb),chars=len(ca),
                exact=int(a==b),normalized_reference=' '.join(a),normalized_transcript=' '.join(b))

def rank_rows(rows,expected):
    """Rank only complete combos. Quality measured only on prescribed longer texts."""
    groups=defaultdict(list)
    for row in rows:
        if row.get('status')=='ok':groups[row['combo_id']].append(row)
    out=[]
    expected=set(expected)
    for key,rs in groups.items():
        keys={(r['text_id'],int(r['seed'])) for r in rs}
        if keys!=expected or len(rs)!=len(expected):continue
        quality=[r for r in rs if r['quality_eligible']]
        if not quality:continue
        required=('dns_sig','dns_bak','dns_ovrl','nisqa_mos','nisqa_noise','nisqa_color','nisqa_discontinuity')
        if any(r.get(k) is None or not math.isfinite(float(r[k])) for r in quality for k in required):continue
        if any(r.get('pt_br') is None or not math.isfinite(float(r['pt_br'])) for r in quality):continue
        means=lambda k:sum(float(r[k]) for r in quality)/len(quality)
        wer=sum(r['word_errors'] for r in rs)/max(1,sum(r['words'] for r in rs))
        cer=sum(r['char_errors'] for r in rs)/max(1,sum(r['chars'] for r in rs))
        exact=sum(r['exact'] for r in rs)/len(rs)
        short=[r for r in rs if not r['quality_eligible']]
        mos01=lambda x:max(0.,min(1.,(x-1)/4))
        short_score=sum(r['exact'] for r in short)/len(short) if short else exact
        intelligibility=.50*max(0.,1-wer)+.30*max(0.,1-cer)+.20*short_score
        quality_score=.25*mos01(means('dns_sig'))+.25*mos01(means('dns_bak'))+.20*mos01(means('nisqa_noise'))+.15*mos01(means('nisqa_color'))+.15*mos01(means('nisqa_discontinuity'))
        score=100*(.55*intelligibility+.35*quality_score+.10*means('pt_br'))
        row=rs[0]
        out.append(dict(combo_id=key,model_id=row['model_id'],run=row['run'],step=row['step'],vocoder=row['vocoder'],
            noise=row['noise'],n=len(rs),quality_n=len(quality),wer=wer,cer=cer,exact=exact,
            short_exact=sum(r['exact'] for r in short)/len(short) if short else None,pt_br=means('pt_br'),
            dns_sig=means('dns_sig'),dns_bak=means('dns_bak'),dns_ovrl=means('dns_ovrl'),
            nisqa_mos=means('nisqa_mos'),nisqa_noise=means('nisqa_noise'),nisqa_color=means('nisqa_color'),
            nisqa_discontinuity=means('nisqa_discontinuity'),score=score))
    return sorted(out,key=lambda r:(-r['score'],r['wer'],r['cer'],r['combo_id']))

def split_text(text,max_chars=95,min_chars=30):
    words=text.strip().split();chunks=[];current=[]
    for word in words:
        while current and len(' '.join(current+[word]))>max_chars:
            cut=next((i+1 for i in range(len(current)-1,-1,-1)
                      if current[i].endswith(('.', '!', '?', ',', ';', ':'))
                      and len(' '.join(current[:i+1]))>=min_chars),len(current))
            chunks.append(' '.join(current[:cut]));current=current[cut:]
        current.append(word)
        if word.endswith(('.', '!', '?')) and len(' '.join(current))>=min_chars:
            chunks.append(' '.join(current));current=[]
    if current:chunks.append(' '.join(current))
    if len(chunks)>1 and len(chunks[-1])<min_chars:
        if len(chunks[-2]+' '+chunks[-1])<=max_chars:chunks[-2:]=[chunks[-2]+' '+chunks[-1]]
        else:
            prev=chunks[-2].split();last=chunks[-1].split()
            while len(' '.join(last))<min_chars and len(prev)>1:
                cand=[prev[-1]]+last
                if len(' '.join(cand))>max_chars or len(' '.join(prev[:-1]))<min_chars:break
                last=cand;prev.pop()
            chunks[-2:]=[' '.join(prev),' '.join(last)]
    return chunks

def generate_wave(model,vocoder,text,c,device,noise,seed,steps=8,energy=1.,continuity=.45,pitch_range=1.,pitch_smooth=150,output_rms=.08):
    import torch
    from tiny_broca.text import phonemize
    from tiny_broca.model import TinyBroca
    from tiny_broca.flow_energy import sample_energy
    class Source:
        def __init__(self,flow):self.flow=flow
        def source(self,h,mask,generator=None):return self.flow.source(h,mask,generator)*noise
        def __call__(self,x,t,h,p,mask):return self.flow(x,t,h,p,mask)
        def sample(self,h,p,mask,steps=8,generator=None):
            x=self.source(h,mask,generator);dt=1./steps
            for i in range(steps):
                t=x.new_full((len(x),),i*dt);k1=self(x,t,h,p,mask)
                k2=self(x+.5*dt*k1,t+.5*dt,h,p,mask);x=(x+dt*k2)*mask[...,None]
            return x
    chunks=split_text(text);parts=[]
    with torch.inference_mode():
        for i,chunk in enumerate(chunks):
            ph=phonemize(chunk)
            if len(ph)>c.max_tokens:raise ValueError('Text exceeds token limit')
            args=tuple(x.to(device) for x in (torch.tensor([ph.ids]),torch.tensor([ph.stress]),torch.tensor([len(ph)]),torch.tensor([c.speakers.index('M1')])))
            h,p,mask,n,_,_=model.conditioned(*args);p=model.prosody_condition(p,hard=True)
            if pitch_range!=1. or pitch_smooth!=0:
                voiced=(p[...,1]>.5)&mask;pitch=p[...,0];count=voiced.sum(1,keepdim=True)
                mean=(pitch*voiced).sum(1,keepdim=True)/count.clamp_min(1)
                pitch=torch.where(count>0,mean+pitch_range*(pitch-mean),pitch)
                pitch=TinyBroca.smooth_voiced_pitch(pitch,voiced,round(pitch_smooth*c.sample_rate/(2000*c.hop)))
                p=p.clone();p[...,0]=pitch.clamp(math.log(c.f0_min/c.pitch_reference_hz),math.log(c.f0_max/c.pitch_reference_hz))
            x=sample_energy(Source(model.flow),c,h,p,mask,steps,torch.Generator(device=device).manual_seed(seed),energy,continuity)
            y=vocoder(x*c.mel_scale+c.mel_mean,p[...,:2],n)[0,:int(n[0])*c.hop].cpu()
            if not torch.isfinite(y).all():raise ValueError('Nonfinite audio')
            if i:parts.append(torch.zeros(round((.18 if chunks[i-1].endswith(('.', '!', '?')) else .10)*c.sample_rate)))
            parts.append(y)
    y=torch.cat(parts)
    rms=float(y.square().mean().sqrt())
    if rms>1e-6:y=y*min(output_rms/rms,.95/max(float(y.abs().max()),1e-8))
    return y,c.sample_rate,chunks
