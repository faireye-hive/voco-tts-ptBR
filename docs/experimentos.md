# Comparar o áudio da voz M1

Os dois scripts abaixo usam checkpoints de treino ou inferência com `source_filter`. Exemplo com o snapshot do passo 17.000, guardado em `models/`.

## Reduzir o ruído em trechos sonoros

```bash
python scripts/compare_voiced_noise.py \
  --checkpoint models/step-00017000.pt \
  --output-dir runs/comparacao-17000 --voiced-noise-gain 0.30
```

São gerados dois WAVs com o mesmo texto, seed e opções de pitch. Entre eles, varia somente o ganho do ramo de ruído durante os trechos sonoros. Um ganho de `0.30` mantém 30% da amplitude desse ramo. Nos trechos não sonoros ele usa o ganho original.

## Limitar harmônicos e filtrar o pulso

Instale a versão do TorchAudio correspondente ao PyTorch em uso. Exemplo para CPU.

```bash
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[experiments]'

python scripts/test_natural_variant.py \
  --checkpoint models/step-00017000.pt \
  --output runs/comparacao-17000/3_natural.wav \
  --harmonic-limit 0.26 --voiced-noise-gain 0.45 --lowpass-hz 3400
```

O passa-baixa atua no pulso harmônico antes da mistura com o ruído. `--lowpass-hz 0` desliga esse filtro. Nesta variante, a redução de ruído depende da configuração de excitação por vozeamento gravada no checkpoint. O script também muda a suavização de pitch e a configuração de finais de palavra em relação ao teste anterior. Para isolar o efeito de um ajuste, compare duas execuções do mesmo script mudando apenas um argumento e usando nomes de saída distintos. Os WAVs são gravados em ponto flutuante e os scripts mostram o pico.

## Testar o checkpoint neural do Kaggle

Use o arquivo de inferência exportado com `architecture: tiny-broca-neural`, `generator_config` e os pesos do gerador.

```bash
voco-tts --checkpoint models/tiny_broca_neural_17000_step1000.pt \
  --voice M1 --text "Vamos comparar a firmeza desta voz." \
  --output runs/comparacao-17000/neural.wav
```

Este vocoder recebe o mel estimado pelo modelo. `--speed` e `--pitch-range` atuam antes dele. Ajustes do oscilador, como `--pitch-smooth-ms` e `--steady-vowels`, pertencem ao filtro de fonte.
