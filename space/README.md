---
title: brgliner
emoji: 🔒
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
pinned: false
license: mit
models:
  - {HF_USER}/brgliner-pii-v1
short_description: Acha e anonimiza dados pessoais brasileiros (CPF, CNH, PIX…)
---

Demo do [brgliner](https://github.com/jvecodev/brazilian-gliner): detecção e anonimização de
dados pessoais brasileiros em texto, com o modelo
[`{HF_USER}/brgliner-pii-v1`](https://huggingface.co/{HF_USER}/brgliner-pii-v1) e uma camada de
regex que confere dígitos verificadores.

Não cole dados reais aqui: para isso, instale o pacote e rode na sua máquina
(`pip install brgliner`).
