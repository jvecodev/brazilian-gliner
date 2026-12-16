---
language:
  - pt
license: apache-2.0
library_name: gliner2
base_model: fastino/gliner2-privacy-filter-PII-multi
pipeline_tag: token-classification
datasets:
  - {HF_USER}/brgliner-pii-synthetic
tags:
  - ner
  - pii
  - anonymization
  - lgpd
  - brazil
  - gliner2
  - lora
---

# brgliner-pii-v1

> 🇬🇧 **TL;DR** — A GLiNER2 model (mDeBERTa-v3-base, ~205M parameters) fine-tuned with LoRA to
> find **Brazilian personal data** in Portuguese text: CPF, CNPJ, RG, CNH, PIS, voter ID, SUS card,
> OAB, vehicle plate, RENAVAM, PIX key, bank account, CEP, plus names, addresses, phones, emails
> and birth dates. Trained on **fully synthetic** data. Best used through the
> [`brgliner`](https://github.com/jvecodev/brazilian-gliner) package, which adds a regex +
> checksum layer and an anonymizer.

Modelo de detecção de dados pessoais brasileiros, parte do projeto
[brazilian-gliner](https://github.com/jvecodev/brazilian-gliner). É o
[`fastino/gliner2-privacy-filter-PII-multi`](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi)
ajustado com LoRA em textos sintéticos em português, com o adapter já mesclado nos pesos.

## Como usar

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jvecodev/brazilian-gliner/blob/main/notebooks/brgliner_demo.ipynb) Testar sem instalar nada: notebook no Google Colab (grátis).

O jeito recomendado é o pacote `brgliner`: ele lê textos longos em janelas, junta o modelo com
uma camada de regex que confere dígitos verificadores e anonimiza.

```bash
pip install brgliner
```

```python
from brgliner import Anonymizer, Detector

detector = Detector.from_pretrained("{HF_USER}/brgliner-pii-v1")
texto = "Eu, Carla Mendes Rocha, CPF 529.982.247-25, moro na Rua das Flores, 42. Carla assina."
spans = detector.detect(texto)
print(Anonymizer("tag").apply(texto, spans))
# Eu, [PERSON], CPF [CPF], moro na [ADDRESS]. [PERSON] assina.
```

Pela linha de comando: `brgliner --model {HF_USER}/brgliner-pii-v1 --strategy mask "texto"`.

**Só com o `gliner2`**, sem o pacote: o modelo foi treinado com descrições em inglês como nome
dos rótulos, e precisa recebê-las do mesmo jeito (lista completa em
[`brgliner/labels.py`](https://github.com/jvecodev/brazilian-gliner/blob/main/src/brgliner/labels.py)):

```python
from gliner2 import AutoExtractor

model = AutoExtractor.from_pretrained("{HF_USER}/brgliner-pii-v1")
labels = {"cpf": "Brazilian CPF individual taxpayer number", "person": "person name"}
model.extract_entities("Meu CPF é 529.982.247-25", labels, threshold=0.5)
```

A pasta `adapter/` deste repositório tem o adapter LoRA separado (13 MB), para quem quiser
treinar em cima dele.

## Rótulos

| Rótulo | O quê | Rótulo | O quê |
|---|---|---|---|
| `cpf` | CPF | `placa` | placa de veículo (antiga e Mercosul) |
| `cnpj` | CNPJ | `renavam` | RENAVAM |
| `rg` | RG | `chave_pix` | chave PIX (qualquer formato) |
| `cnh` | CNH | `conta_bancaria` | agência e conta |
| `pis` | PIS/PASEP/NIT | `cep` | CEP |
| `titulo_eleitor` | título de eleitor | `person` | nome de pessoa |
| `cns` | cartão do SUS | `address` | endereço |
| `oab` | inscrição na OAB | `phone` | telefone |
| `email` | e-mail | `birth_date` | data de nascimento |

O número de processo (`processo_cnj`) fica só com a regex do pacote: o formato é fixo e tem
dígito verificador, então o modelo não aprende nada que a regex não faça melhor.

## Resultados

Teste congelado: 300 textos e 1.187 entidades, separado antes do treino e nunca usado para
ajustar nada. Gerado por outro LLM (`qwen3:8b`, o treino usou o `gemma3:4b`), com 46 textos
escritos à mão. Exato = mesmo rótulo e mesmas bordas. Vazamento = entidade que ficou sem nenhuma
marcação em cima (o que importa para anonimizar).

| Sistema | F1 exato | Vazamento |
|---|---|---|
| `fastino/gliner2-privacy-filter-PII-multi` sem ajuste (prompts em descrição) | 78,2% | 10,7% |
| regex + o mesmo modelo sem ajuste (a melhor combinação sem treino) | 93,9% | 5,1% |
| **este modelo** (+ regex só no `processo_cnj`) | **94,8%** | **1,0%** |

Recall exato por rótulo no teste: `cpf` 97,3 · `cnpj` 100 · `rg` 97,7 · `cnh` 69,2 · `pis` 100 ·
`titulo_eleitor` 71,4 · `cns` 70,5 · `oab` 100 · `placa` 100 · `renavam` 100 · `chave_pix` 100 ·
`conta_bancaria` 100 · `cep` 100 · `person` 98,1 · `address` 98,9 · `phone` 99,0 · `email` 97,5 ·
`birth_date` 100.

Os erros de `cnh`, `titulo_eleitor` e `cns` são quase todos de **rótulo**, não de detecção (de 125
entidades desses três, só 5 ficaram sem marcação): são números longos sem pontuação, e o modelo
às vezes troca um pelo outro ou por CPF, PIS e CNPJ. O
`Detector` do pacote corrige boa parte disso com a regex (que confere os dígitos verificadores),
mas essa correção foi desenhada olhando os erros deste teste, então ainda não tem um número
honesto: precisa de um teste novo.

## Treino

| | |
|---|---|
| Modelo base | `fastino/gliner2-privacy-filter-PII-multi` (Apache 2.0) |
| Método | LoRA, r=16, alpha=32, no encoder e nas cabeças (~1% dos pesos) |
| Dados | [`{HF_USER}/brgliner-pii-synthetic`](https://huggingface.co/datasets/{HF_USER}/brgliner-pii-synthetic): 6.002 textos de treino, 600 de validação |
| Hiperparâmetros | 5 épocas (3.750 passos), lote 4 × acumulação 2, lr 1e-5 (encoder) / 5e-4 (cabeças), bf16 |
| Escolha do checkpoint | melhor F1 na validação: 98,6% no passo 3.500 |
| Hardware | uma RTX 5050 Laptop (8 GB), 58 minutos, pico de 6,4 GB |

## Limitações

- **Dados sintéticos.** Nenhum texto real com dados pessoais foi usado: os valores são gerados
  (com dígitos verificadores válidos) e os textos vêm de modelos, modelos de frase e do corpus
  jurídico LeNER-Br com os nomes trocados. Texto real é mais bagunçado; espere números menores.
- **Datas.** Nos dados de treino desta versão, quase toda data antiga era data de nascimento, e o
  modelo aprendeu o atalho "ano antigo = nascimento". Uma data de contrato de 1998 pode ser
  marcada como `birth_date`. A próxima versão corrige isso nos dados.
- **Só português do Brasil.** Documentos de outros países não são reconhecidos.
- **Não é garantia de anonimização.** Use como primeira passada, com revisão humana para dados
  sensíveis. Nomes muito incomuns, apelidos e dados escritos por extenso podem escapar.

## Licença e avisos

Apache 2.0, a mesma do modelo base. Parte dos textos de treino foi gerada pelo `gemma3:4b`: veja o
arquivo `NOTICE`. O código do projeto é MIT.
