# Voco TTS PT-BR

Código de síntese de voz em português brasileiro, baseado no Tiny Broca. Gera WAV mono de 24 kHz no CPU e inclui preparação de dados, alinhamento, treino e experimentos para investigar chiado na voz M1. As vozes disponíveis dependem do checkpoint.

## Instalação

Use Python 3.10 ou superior. Exemplo para Linux com PyTorch CPU.

```bash
git clone https://github.com/faireye-hive/voco-tts-ptBR.git
cd voco-tts-ptBR
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

## Gerar áudio

Coloque seu checkpoint em `models/`. Para usar os pesos originais da família Tiny Broca, veja a [página do modelo no Hugging Face](https://huggingface.co/brenorb/tiny-broca). O carregador exige o formato 4 e confere o identificador do frontend. Para o seu treino M1, use o `inference.pt` ou o `step-*.pt` da mesma versão do código.

```bash
voco-tts \
  --checkpoint models/inference.pt \
  --voice M1 \
  --text "Olá! Hoje vamos testar a voz em português brasileiro." \
  --output runs/ola.wav
```

`python -m tiny_broca.infer` oferece os mesmos comandos. Use `voco-tts --help` para ver os controles de velocidade, faixa de pitch e vocoder. Para textos longos, gere uma frase por vez.

| Vocoder | Como é identificado no checkpoint |
| --- | --- |
| Filtro de fonte com ramos harmônico e de ruído | `config.vocoder_type = source_filter` ou campo ausente |
| Vocos integrado ao Tiny Broca | `config.vocoder_type = vocos` |
| Vocoder neural experimental com projeção para mel | `architecture = tiny-broca-neural` e `generator_config` |

## Guias

- [Preparar Parquet, alinhar, treinar e retomar](docs/treino.md)
- [Comparar chiado, filtro harmônico e vocoder neural](docs/experimentos.md)

| Pasta | Conteúdo |
| --- | --- |
| `src/tiny_broca/` | Normalização do texto, modelo, vocoders, inferência e pipeline de treino |
| `configs/` | Receitas M1 para filtro de fonte e Vocos |
| `scripts/` | Importação de WAV, divisão de Parquet, exportação de pesos e comparações |
| `tests/` | Testes locais do modelo, frontend, dados, alinhamento e exportação |
| `docs/` | Guias para reproduzir o fluxo |

## Créditos e licença

O código é distribuído sob [Apache-2.0](LICENSE). A origem e as adaptações estão registradas em [NOTICE](NOTICE), e a referência do Tiny Broca está em [CITATION.cff](CITATION.cff). Pesos, gravações e conjuntos de dados são obtidos separadamente e seguem as licenças das respectivas fontes.
