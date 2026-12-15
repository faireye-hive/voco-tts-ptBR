# VOCO Studio · GitHub Pages

Estúdio web experimental para gerar voz com VOCO TTS PT-BR no próprio navegador.

- Checkpoint: Flow PT-BR 170k; vocoder 100k.
- Inferência: ONNX Runtime Web, WebGPU com alternativa WASM.
- Texto: normalizador e tokenizador PT-BR do projeto em `frontend.py`.
- Texto e áudio não são enviados a um servidor de inferência.
- Primeiro uso baixa cerca de 36 MB em quatro ONNX, além do runtime e Pyodide.
- A semente é reproduzível dentro deste estúdio, mas não igual bit a bit ao PyTorch.

Após adicionar o workflow, habilite **Settings → Pages → Build and deployment → Source: GitHub Actions**.
Endereço esperado: https://faireye-hive.github.io/voco-tts-ptBR/

