---
language:
  - pt
license: mit
task_categories:
  - token-classification
task_ids:
  - named-entity-recognition
pretty_name: brgliner PII sintético (pt-BR)
size_categories:
  - 1K<n<10K
tags:
  - pii
  - anonymization
  - lgpd
  - brazil
  - synthetic
  - gliner2
configs:
{CONFIGS}
---

# brgliner-pii-synthetic

> 🇬🇧 **TL;DR** — Fully synthetic Portuguese (pt-BR) NER data for **Brazilian personal data**:
> CPF, CNPJ, RG, CNH, PIS, voter ID, SUS card, OAB, plates, RENAVAM, PIX keys, bank accounts, CEP,
> names, addresses, phones, emails and birth dates. No real personal data: every value is
> generated, and the only human-written source (LeNER-Br court decisions) had its names replaced.
> Used to train [`{HF_USER}/brgliner-pii-v1`](https://huggingface.co/{HF_USER}/brgliner-pii-v1).

Dados de treino do projeto [brazilian-gliner](https://github.com/jvecodev/brazilian-gliner).
O código que gera tudo está no repositório (`src/brgliner_data/`, `scripts/build_dataset.py`), e
rodar de novo com a mesma seed reproduz os mesmos exemplos.

## Formato

Uma linha JSON por texto, no formato de treino do GLiNER2. Todo texto lista os 18 rótulos, vazios
quando não aparecem, e `start`/`end` são posições de caractere no `input`:

```json
{"input": "Meu CPF é 529.982.247-25.",
 "output": {"entities": {"cpf": [{"text": "529.982.247-25", "start": 10, "end": 24}],
                         "cnpj": [], "person": [], "...": []}}}
```

## Arquivos

{SPLITS_TABLE}

## Como foi gerado

| Fonte | Parte | O que é |
|---|---|---|
| `llm` | 42% | textos do `gemma3:4b` (rodando local, no Ollama) escritos com marcadores como `{CPF_1}`, que o gerador troca por valores |
| `llm_negativo` | 8% | textos do LLM sem dado pessoal, cheios de números parecidos (protocolos, valores, datas) |
| `template` | 28% | qualificações jurídicas, formulários e frases escritas à mão, com marcadores |
| `template_negativo` | 7% | formulários e frases sem dado pessoal |
| `lener` | 15% | frases do corpus jurídico [LeNER-Br](https://github.com/peluz/lener-br) com os nomes trocados por nomes gerados |

- **Valores com dígito verificador válido** (CPF, CNPJ, CNH, PIS, título, CNS, RENAVAM), com
  formatos variados (com e sem pontuação). Uma parte de propósito tem o dígito errado
  ({CORRUPTED}), para o modelo não depender da conta: quem confere o dígito é a regex.
- **Negativos:** {NEGATIVES} dos textos não têm nenhum dado pessoal, para o modelo aprender a não
  marcar número qualquer.
- **Filtros:** textos em que o LLM escreveu um nome de verdade fora dos marcadores, inventou
  marcador ou escreveu um número por extenso foram descartados.
{DATES}

## Rótulos

`cpf`, `cnpj`, `rg`, `cnh`, `pis`, `titulo_eleitor`, `cns`, `oab`, `placa`, `renavam`,
`chave_pix`, `conta_bancaria`, `cep`, `person`, `address`, `phone`, `email`, `birth_date`.

Menções por rótulo no treino + validação:

{LABELS_TABLE}

{TEST_SECTION}

## Limitações

- Texto sintético é mais limpo e repetitivo que texto real: um modelo que vai bem aqui vai pior
  em documentos de verdade.
- Os textos do LLM seguem os gêneros pedidos no prompt (contratos, mensagens, formulários,
  e-mails…); gêneros fora disso estão pouco representados.
- Nomes vêm de listas de nomes brasileiros comuns; nomes raros e estrangeiros são poucos.

## Licença e avisos

MIT. Os textos do LeNER-Br vêm de um corpus MIT (Copyright (c) 2022 Pedro Henrique Luz de
Araujo); os do LLM foram gerados com o `gemma3:4b` e o `qwen3:8b` (veja o arquivo `NOTICE`).

Se usar o LeNER-Br, cite: Luz de Araujo, P. H., de Campos, T. E., de Oliveira, R. R. R.,
Stauffer, M., Couto, S., Bermejo, P. *LeNER-Br: a Dataset for Named Entity Recognition in
Brazilian Legal Text*. PROPOR 2018, LNCS, Springer, pp. 313–323.
