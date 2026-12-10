# Preparar e treinar a voz M1

Rode os comandos a partir da raiz do repositório, com o ambiente virtual ativado. O exemplo usa CPU no Linux. Para treinar em uma GPU compatível, use uma instalação do PyTorch para essa GPU e selecione `--device cuda`.

```bash
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[prepare,annotate]'
```

## Dados

O exemplo espera `data/m1.parquet` com as colunas `id` (texto único por gravação), `text` (o que a pessoa fala), `voice` (`M1`), `batch` e `audio`. Para o fluxo de divisão abaixo, use o áudio embutido como `audio.bytes` para que ele continue acessível nos novos arquivos. O preparador espera áudio mono de 24 kHz e usa `text` como alvo.

O importador de Common Voice gera um Parquet por falante a partir dos WAVs em pastas `voz_*` e do `train.tsv`. A opção `--limit-dbfs` requer FFmpeg.

```bash
python scripts/import_common_voice_wav.py \
  --wavs /caminho/para/wavs --train-tsv /caminho/para/train.tsv \
  --voice M1 --output data/common-voice --limit-dbfs -1
```

Escolha um dos Parquets produzidos e use seu caminho no lugar de `data/m1.parquet`. O divisor agrupa frases iguais para evitar que o mesmo texto vá para os dois conjuntos. Com `--all-batches`, ele seleciona M1 em todos os lotes, inclusive nos registros sem número de lote.

```bash
python scripts/split_batch1_m1.py \
  --input data/m1.parquet --output data/m1-split --all-batches

for split in train validation; do
  tiny-broca-prepare --inputs "data/m1-split/${split}.parquet" \
    --split "$split" --output data/m1-features --config configs/batch1-m1.json
done
```

## Alinhamento

O anotador usa o cache do Hugging Face. Baixe o modelo uma vez antes de alinhar.

```bash
hf download jonatasgrosman/wav2vec2-xls-r-1b-portuguese

tiny-broca-annotate --features data/m1-features --output data/m1-annotations \
  --dataset-revision m1-v1 --config configs/batch1-m1.json \
  --device cpu --splits train validation --resume
```

Confira `data/m1-annotations/annotations.json`. O treino exige os dois conjuntos completos e amostras aceitas. Use diretórios e uma revisão novos quando trocar a versão dos dados. Para preparar ou alinhar a mesma versão após uma interrupção, use `--resume`.

## Treino e retomada

O exemplo roda 200 passos para conferir o fluxo. `--subset 200` limita o número de amostras usadas para treino, caso queira acrescentar esse limite. Preserve as opções e os dados ao retomar.

```bash
tiny-broca-train --train data/m1-annotations/train.jsonl \
  --validation data/m1-annotations/validation.jsonl \
  --config configs/batch1-m1.json --output runs/m1 --device cpu \
  --steps 200 --batch-frames 3000 --max-batch 4 --no-preload \
  --switched-excitation --recorded-voicing \
  --save-every 100 --keep-every 0
```

O treino salva `last.pt` para retomada e `inference.pt` para gerar áudio. Para continuar do passo 200 até o 1000, repita o comando com `--steps 1000 --resume runs/m1/last.pt`. Para iniciar um treino Vocos, use `configs/batch1-m1-vocos.json` e uma pasta de saída nova. Para iniciar uma execução derivada em outros dados, consulte `--init-from` e `--new-data` no `--help`.

Para exportar um snapshot específico como arquivo de inferência, use:

```bash
python scripts/export_checkpoint.py --checkpoint runs/m1/last.pt \
  --output models/m1-inference.pt
```
