# Postnet V3 — teste offline de voz metálica

Branch experimental baseada na V3.3 publicada. O módulo Postnet foi portado
da versão local V2 sem importar os outros pilotos locais V3.4–V3.6.
Não modifica a arquitetura nem os checkpoints Acoustic/Vocoder.
Com 55 bandas e largura 96, são 128.023 parâmetros adicionais.

## Instalação sem tocar nas alterações locais

Na pasta do projeto original:

```bash
git fetch origin
git worktree add --detach ../voco-postnet-v3 origin/experimental/voco-modular-8m-postnet-v3
export PYTHONPATH="../voco-postnet-v3/src"
python -m tiny_broca.offline_postnet --help
python -m unittest discover -s ../voco-postnet-v3/tests -p 'test_offline_postnet_v3.py'
```

Continue na pasta original para que os caminhos de model/, runs/ e a seleção
continuem acessíveis. Use seu ambiente virtual habitual. O checkpoint vocoder
é obrigatório para evitar trocar o modelo por acidente.

## Comparação controlada

Use exatamente o mesmo acústico, vocoder e seleção em A e B. O caminho abaixo
é o vocoder 60/40 utilizado no piloto V1; se seu teste anterior usava outro,
substitua nos dois comandos pelo mesmo arquivo.

```bash
VOC=runs/v35-matching-pilot-60-40-20261211-215500/pred60_real40/vocoder.pt
python -m tiny_broca.offline_postnet train --vocoder "$VOC" \
  --output runs/postnet-v3-a --steps 3000 --schedule-steps 3000 \
  --save-every 100 --detail 0.1 --trim 0 --audio-weight 0 --threads 2
python -m tiny_broca.offline_postnet train --vocoder "$VOC" \
  --output runs/postnet-v3-b --steps 3000 --schedule-steps 3000 \
  --save-every 100 --detail 0.1 --trim 0 --audio-weight 0.1 --threads 2
```

B acrescenta 0.1 × (0.25 × MR-STFT + 0.5 × áudio log-power-Mel).
O gradiente passa pelo vocoder congelado até o Postnet; não há atualização
do Acoustic/Vocoder. B é mais lento e guarda waveform no cache de treino.
O crop possui contexto e compara somente a região central real, sem repetir
o áudio-alvo de amostras curtas. A/B não provam qualidade perceptual.

A curva LR usa schedule-steps fixo, não steps. Para retomar, repita os
argumentos da execução original e acrescente --resume, alterando apenas
--steps e/ou --save-every. Ao exceder schedule-steps, LR permanece em 10%.
O trim e o guard estatístico são desligados por padrão; gradientes não finitos
nunca são aceitos. Loss por amostra não finita interrompe o treino.
EMA, estado bruto, otimizador, cache, contadores e histórico são salvos.
Não use --resume com last.pt da V1/V2. Para aproveitar seus pesos, use
--init-postnet caminho/best.pt em nova pasta, desde que hashes e dimensões
sejam compatíveis; reinicia otimizador, EMA e curva de LR.

## Escuta e diagnóstico

O HTML final compara Mel real/previsto cruzado com pitch real/previsto,
oracle parcial, Postnet alinhado e geração livre, mais intensidades de
50%, 75%, 100% e 125%. Mel real e pitch real são apenas controles
diagnósticos. O pitch real também é estimado pelo extrator da gravação.
Se A soar mal, investigue vocoder/features; se B piorar frente a A,
investigue pitch/vozeamento; se C piorar frente a A, investigue Mel.
Isso não isola todas as interações.

Para ouvir sem terminar o treino, depois de um checkpoint salvo:

```bash
python -m tiny_broca.offline_postnet listen --vocoder "$VOC" \
  --postnet runs/postnet-v3-a/best.pt --output runs/postnet-v3-a-listen
python -m tiny_broca.offline_postnet synth --vocoder "$VOC" \
  --postnet runs/postnet-v3-b/best.pt --text 'Hoje vamos testar nossa voz.' \
  --output runs/postnet-v3-b-texto
```

O best.pt é selecionado por audio_mel; audio_stft e low_detail_ratio são
registrados. Compare por escuta cega também: menor erro não garante voz
natural. Não afirme que as frases de teste são inéditas em todo o corpus
sem conferir o manifesto integral de treino.
Nenhuma medida nova de qualidade acústica é reivindicada nesta branch.
