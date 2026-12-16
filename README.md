# brgliner — Brazilian GLiNER para dados sensíveis

> 🇬🇧 **TL;DR (English)** — `brgliner` is an open-source project to detect and anonymize
> **Brazilian bureaucratic PII** (CPF, CNPJ, RG, CNH, PIS, voter ID, SUS card, CNJ lawsuit
> numbers, vehicle plates, PIX keys…) in Portuguese text. It combines a **regex + checksum**
> layer with a **GLiNER2** model (`fastino/gliner2-privacy-filter-PII-multi`, mDeBERTa-v3)
> fine-tuned with **LoRA** on **fully synthetic** pt-BR data. Deliverables: model + dataset on
> Hugging Face, a `pip install brgliner` package and a Colab demo. No real personal data is
> ever used.

> **Status:** v0.1.0 (alpha) · modelo [`JoaoVCO/brgliner-pii-v1`](https://huggingface.co/JoaoVCO/brgliner-pii-v1)
> · dataset [`JoaoVCO/brgliner-pii-synthetic`](https://huggingface.co/datasets/JoaoVCO/brgliner-pii-synthetic)
> · teste: F1 94,8% e vazamento 1,0% · `pip install brgliner` · [demo no Colab](https://colab.research.google.com/github/jvecodev/brazilian-gliner/blob/main/notebooks/brgliner_demo.ipynb). Veja o [roadmap](https://github.com/jvecodev/brazilian-gliner#-roadmap).

---

## Sumário

- [Por que este projeto existe](#-por-que-este-projeto-existe)
- [Objetivos e escopo](#-objetivos-e-escopo)
- [Entidades da v1](#-entidades-da-v1)
- [Arquitetura](#-arquitetura)
- [Pipeline de dados sintéticos](#-pipeline-de-dados-sintéticos)
- [Treino](#-treino)
- [Avaliação](#-avaliação)
- [Infraestrutura e ambiente](#-infraestrutura-e-ambiente)
- [Estrutura do repositório](#-estrutura-do-repositório)
- [Qualidade, CI e releases](#-qualidade-ci-e-releases)
- [Privacidade e LGPD](#-privacidade-e-lgpd)
- [Roadmap](#-roadmap)
- [Registro de decisões](#-registro-de-decisões)
- [Referências](#-referências)

---

## Por que este projeto existe

Modelos abertos de detecção de PII, como o
[`fastino/gliner2-privacy-filter-PII-multi`](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi),
já entendem português, mas usam **rótulos genéricos** (`tax_id`, `national_id_number`,
`drivers_license_number`…). Eles não distinguem **CPF de RG**, **CNH de título de eleitor**, nem
conhecem um **número de processo CNJ**, uma **placa Mercosul** ou uma **chave PIX**.

Além disso, o próprio modelo declara que a **precisão é o ponto fraco** (~0,35 no benchmark SPY)
e que os dados de treino **não foram revisados por humanos**.

O `brgliner` ataca essa lacuna: um detector **especializado na burocracia brasileira**, avaliado
contra um conjunto de teste **revisado à mão**, e honesto sobre quando o modelo realmente agrega
valor em relação a uma regex bem feita.

##  Objetivos e escopo

**Objetivo principal:** aprender, de ponta a ponta, o processo de construir um modelo de NER
(ideia → arquitetura → dados → treino → avaliação → publicação) e terminar com um artefato
público e útil.

| | Dentro da v1 | Fora da v1 |
|---|---|---|
| **Tarefa** | Detectar entidades (spans + rótulo + confiança) e anonimizar o texto | Extração de relações (ex.: filiação `mae_de`) |
| **Textos** | Formais (contratos, petições, certidões, ofícios, Diário Oficial) e informais (chat, WhatsApp, e-mail) | Texto vindo de OCR, logs/JSON/CSV |
| **Idioma** | Português do Brasil | Outros idiomas (aceitamos perda de desempenho neles) |
| **Entrega** | Modelo, dataset, pacote PyPI e demo no Google Colab | API REST, Docker, deploy em produção |
| **Inferência** | Regex + GLiNER + fusão, sem LLM | LLM como "segunda opinião" nos spans de baixa confiança (cascata, experimento da v2) |

##  Entidades da v1

Os rótulos ficam em sigla ou em inglês (o GLiNER usa o *nome* do rótulo como sinal semântico, e o
backbone é multilíngue).

### Identificadores brasileiros

| Rótulo | O que é | Formato típico | Validação |
|---|---|---|---|
| `cpf` | Cadastro de Pessoa Física | `123.456.789-09` / 11 dígitos | DV módulo 11 |
| `cnpj` | Cadastro Nacional da Pessoa Jurídica | `12.345.678/0001-95` — inclui o **CNPJ alfanumérico** (IN RFB 2.229/2024) | DV módulo 11 |
| `rg` | Registro Geral | varia por UF, ex. `12.345.678-9` | sem padrão nacional |
| `cnh` | Carteira Nacional de Habilitação | 11 dígitos | DV |
| `pis` | PIS / PASEP / NIT | `123.45678.90-1` | DV |
| `titulo_eleitor` | Título de eleitor | 12 dígitos | DV + código da UF |
| `cns` | Cartão Nacional de Saúde (SUS) | 15 dígitos | módulo 11 |
| `processo_cnj` | Número único de processo judicial — **só regex** (decisão 26) | `NNNNNNN-DD.AAAA.J.TR.OOOO` | DV módulo 97 |
| `oab` | Inscrição na OAB | `OAB/SP 123.456` | — |
| `placa` | Placa de veículo | `ABC-1234` (antiga) / `ABC1D23` (Mercosul) | formato |
| `renavam` | Registro do veículo | 11 dígitos | DV |
| `chave_pix` | Chave PIX | e-mail, telefone, CPF/CNPJ ou aleatória (UUID) | pelo contexto |
| `conta_bancaria` | Agência e conta | `ag. 1234 c/c 56789-0` | — |
| `cep` | Código postal | `01310-100` | formato |

### PII genérica

| Rótulo | Observação |
|---|---|
| `person` | Nome de pessoa física |
| `address` | **Logradouro + número + complemento** (bairro, cidade e CEP saem como spans separados — o modelo base limita spans a 8 palavras) |
| `phone` | `+55 (11) 91234-5678`, `11 912345678`… |
| `email` | — |
| `birth_date` | Data de nascimento (não qualquer data) |

**Ficam para a v2:** CTPS, passaporte, certidões (matrícula), inscrição estadual/municipal,
CRM/CREA/CRP, chassi e filiação (como relação).

> **Regra de rotulagem:** o modelo rotula **pelo contexto**, não pelo checksum. Um "CPF" com
> dígito verificador errado (erro de digitação) continua sendo dado sensível e deve ser
> detectado. A camada de regex apenas anexa o metadado `checksum_valid`. A llm nunca vai inferir no contexto, mas ela ensinou o GLiner a identifica-lo

##  Arquitetura

O detector é **híbrido**: regex + checksum para o que tem formato fixo e um modelo GLiNER2 para o
que depende de contexto (números sem formatação, "esse número é RG ou CNH?", nomes, endereços).

> **Nenhum LLM participa da detecção.** O LLM (Ollama) só é usado offline, como fábrica de dados
> de treino. Na inferência, quem decide é a regex, o GLiNER e as regras fixas de fusão: o texto
> sensível nunca vai para um LLM, a resposta sai em milissegundos na CPU e o resultado é
> determinístico.

```mermaid
flowchart LR
    T["Texto pt-BR"] --> R["Camada regex<br/>+ validação de checksum"]
    T --> M["GLiNER2 + LoRA<br/>(brgliner-pii)"]
    R --> F{"Fusão"}
    M --> F
    F --> S["Spans rotulados<br/>label · start · end · score · checksum_valid"]
    S --> A["Anonimizador"]
    A --> O["Texto anonimizado"]
```

### Fusão

A fusão recebe os spans da regex e os do modelo e devolve **uma lista sem sobreposições**. O
princípio é que cada camada decide o que faz melhor:

- **Bordas** (posição de início e fim do span) → **regex**, que casa exatamente do primeiro ao
  último dígito. Errar a borda vaza um dígito ou come uma palavra ao mascarar.
- **Rótulo** → **modelo**, que lê o contexto. CPF, CNH, PIS e RENAVAM têm 11 dígitos, e um mesmo
  número pode passar no DV de mais de um deles: só o contexto desempata.

**Algoritmo** (`src/brgliner/fusion.py`):

```
1. Filtra os spans do modelo pelo threshold do rótulo; sobreposições do modelo → maior confiança
2. A regex devolve, para cada trecho, os rótulos candidatos e o DV de cada um
3. Agrupa os spans que compartilham ≥ 1 caractere num "cluster"
4. Para cada cluster:
   a. só uma fonte                            → mantém o span (união: prioridade é recall)
   b. modelo diz chave_pix                    → chave_pix com as bordas da regex (PIX é papel, não formato)
   c. rótulo de ID, modelo ∈ candidatos       → rótulo do modelo + bordas da regex; se o DV dele
                                                falha e um DV forte de outro candidato fecha (sem
                                                palavra-chave do rótulo do modelo) → o do DV forte
   d. modelo ∉ candidatos, rótulo com DV      → vence a regex (o formato desmente o modelo)
      modelo ∉ candidatos, rótulo sem DV      → vence a regex só com DV forte válido; senão, o modelo
   e. qualquer outro conflito                 → span mais longo; empate → maior confiança
5. Devolve a lista ordenada, sem sobreposição, com checksum_valid em todo rótulo de documento
```

**DV forte** = 2 dígitos verificadores (CPF, CNPJ, CNH, título, processo): um número qualquer
passa 1 vez em 100. PIS, RENAVAM e CNS têm 1 dígito (passa 1 vez em 11), fraco demais para
desmentir o modelo: um telefone de 11 dígitos vira "PIS válido" com frequência.

**Casos esperados** (cada linha vira um teste no `pytest`, com um modelo falso, sem GPU):

| Texto | Regex | Modelo | Final | Passo |
|---|---|---|---|---|
| "Maria, cpf 12345678909" | cpf | person + cpf | person + cpf | 4a + 4c |
| "CNH nº 12345678900" | {cpf, cnh} | cnh | cnh (bordas da regex) | 4c |
| "meu CPF é 123.456.789-00" (DV errado) | cpf ✗DV | cpf | cpf, `checksum_valid: false` | 4c |
| "Pedido 123.456.789-09" | cpf ✓DV | — | cpf (falso positivo aceito pela prioridade em recall) | 4a |
| "Rua Augusta, 1500" | — | address | address | 4a |
| "o número é 66048764770" (só o DV da CNH fecha) | {cpf ✗, cnh ✓} | cpf | cnh | 4c |
| "cartão 700000000000005" | cns ✓ | titulo_eleitor | cns | 4d |
| "me liga 43932105444" | {pis ✓, renavam ✓} | phone | phone (DV fraco não desmente) | 4d |
| "pix pra chave joao.silva@gmail.com" | email | chave_pix | chave_pix | 4b |

### Estratégias de anonimização

| Estratégia | Exemplo de saída |
|---|---|
| `tag` | `Meu CPF é [CPF]` |
| `mask` | `Meu CPF é ***.456.789-**` |
| `fake` | `Meu CPF é 987.654.321-00` — valor falso **válido e consistente** (a mesma entrada vira sempre o mesmo falso dentro de um documento) |

### Como usar

```python
from brgliner import Anonymizer, Detector

detector = Detector.from_pretrained("data/runs/brgliner-lora-v1/best")  # no HF Hub na fase 8
texto = "Eu, Maria Souza, CPF 529.982.247-25, moro na Rua das Flores, 42."

# regex + modelo + fusão → [Span(4, 15, 'person', 'Maria Souza', ...), Span(21, 35, 'cpf', ...)]
spans = detector.detect(texto)

# 'Eu, [PERSON], CPF [CPF], moro na [ADDRESS].'
Anonymizer("tag").apply(texto, spans)

# 'Eu, ***** *****, CPF ***.982.247-**, moro na *** *** ******, **.'
Anonymizer("mask").apply(texto, spans)

# nome, CPF (com DV válido) e endereço falsos
Anonymizer("fake", seed=1).apply(texto, spans)

# vários textos de uma vez (mais rápido na GPU)
detector.detect_batch(["texto 1", "texto 2"])

# sem modelo: leve, mas não acha nome nem endereço
Detector.regex_only().detect(texto)
```

Pela linha de comando (`brgliner` depois do `pip install`, ou `python -m brgliner`):

```bash
brgliner "Meu CPF é 529.982.247-25"                                # só regex → Meu CPF é [CPF]
brgliner --model data/runs/v1/best --strategy mask "Eu, Maria…"    # com o modelo
brgliner --model data/runs/v1/best --strategy fake < contrato.txt  # texto de um arquivo
brgliner --model data/runs/v1/best --json "texto"                  # spans + texto em JSON
```

Textos longos são lidos em janelas sobrepostas (decisão 49), então um contrato inteiro pode ir
numa chamada só. `import brgliner` não carrega o PyTorch: ele só entra ao carregar um modelo.

##  Pipeline de dados sintéticos

**Nenhum dado pessoal real entra no projeto.** Todo o treino é sintético, e o LLM **nunca** inventa
os valores sensíveis: ele escreve o texto com *placeholders*, e os nossos geradores preenchem com
valores válidos. Assim os offsets das anotações saem exatos e de graça.

```mermaid
flowchart TD
    subgraph Fontes
        P["Prompts por gênero<br/>contrato, petição, chat…"] --> L["LLM local via Ollama"]
        TPL["Templates pt-BR"]
        CORP["Corpora públicos<br/>ex. LeNER-Br"]
    end
    L --> PH["Texto com placeholders<br/>'Eu, {PERSON_1}, CPF {CPF_1}…'"]
    TPL --> PH
    CORP --> PSEUDO["Pseudonimização<br/>PESSOA/LOCAL → Faker pt_BR<br/>descarta nomes não anotados"]
    PSEUDO --> INJ["Injeção de IDs"]
    PH --> FILL["Preenchimento<br/>geradores: ~90% DV válido, ~10% corrompido<br/>Faker pt_BR · variação de formato"]
    INJ --> FILL
    NEG["Negativos difíceis<br/>protocolos, NF, valores, datas"] --> JSONL
    FILL --> JSONL["JSONL anotado<br/>com offsets"]
    JSONL --> VAL["Validação<br/>TrainingDataset.validate"]
    VAL --> SPLIT["train / val"]
    SPLIT --> HFD["HF Datasets<br/>versionado"]
```

**Corpora públicos (LeNER-Br):** são decisões judiciais reais, com nomes de pessoas reais. Antes
de entrar no pipeline, todo span `PESSOA` vira `{PERSON_k}` (o mesmo nome vira o mesmo `k`) e é
preenchido pelos nossos geradores; `LOCAL` vira `{ADDRESS_k}` se for logradouro, senão uma cidade
qualquer; números de processo reais viram `{PROCESSO_CNJ_k}`. Em ~70% das frases com pessoa
injetamos um documento logo depois do primeiro nome (", inscrito no CPF sob o nº {CPF_1},"),
exceto depois de cargos de magistrado ("Relatora", "Ministro"), que nunca vêm com documento.
Frases com nomes que o corpus não anotou são descartadas. Esses nomes são procurados
pelo próprio checkpoint base da Fastino em zero-shot (rótulo `person`, threshold baixo ≈ 0,3):
na dúvida a frase é descartada, porque jogar uma frase fora é barato. Do corpus aproveitamos só a estrutura e o vocabulário jurídico. Bônus técnico: o
LeNER-Br repete muito os mesmos nomes (ministros, desembargadores), e a troca evita que o modelo
decore nomes em vez de aprender o contexto.

**Variação de formato:** o mesmo CPF aparece como `123.456.789-09`, `12345678909`,
`123 456 789 09`, `cpf:12345678909` etc. O modelo precisa reconhecer todos.

**IDs corrompidos de propósito:** ~10% dos IDs gerados têm o DV inválido (um dígito trocado, um
dígito faltando, dois dígitos invertidos), mas continuam **rotulados com o rótulo correto** pelo
contexto. Sem isso, o modelo poderia aprender o atalho "só é CPF se o DV fechar" e deixaria passar
erros de digitação, que continuam sendo dado sensível.

**Composição da v1:**

| Item | Valor |
|---|---|
| Tamanho | ~6.000 exemplos de treino + ~600 de validação |
| Fontes | 42% LLM · 28% templates · 15% LeNER-Br · 8% LLM negativo · 7% templates negativos |
| Gênero | ~50% formal · ~50% informal |
| Negativos difíceis | ~15–20% dos exemplos (rótulo vazio, ex. `"cpf": []`) |
| IDs corrompidos | ~10% dos IDs, com DV inválido e rótulo correto |

**LLM gerador:** roda localmente via Ollama (custo zero). O modelo foi escolhido num *bake-off*:
`qwen3:8b` × `gemma3:4b` geraram 20 textos cada com o mesmo prompt
(`python scripts/bakeoff.py` → `data/bakeoff/relatorio.md`).

| Modelo | Aprovados nas checagens | Leitura humana | Papel |
|---|---|---|---|
| `gemma3:4b` | 15/20 | português mais natural, sobretudo no informal | **gera o treino** |
| `qwen3:8b` | 19/20 | mais robótico; às vezes sem sentido ou com nome escrito por extenso | **gera o teste** (fase 3) |

Usar LLMs diferentes no treino e no teste impede que o modelo tire nota alta por ter decorado os
vícios de escrita de um LLM (ex.: o qwen adora "inscrito no CPF sob o número…"). Os defeitos do qwen
são inofensivos no teste, porque cada texto dele é revisado à mão no Label Studio.

Para ver o caminho completo de um exemplo (prompt → placeholders → valores → JSONL):
`python scripts/demo_pipeline.py --model gemma3:4b --genre 10`.

**Controle de qualidade dos textos do LLM** (`brgliner_data/quality.py`). O texto é descartado se:

- usa um placeholder que não existe (`{NOME_DA_MAE}`) ou malformado (`{CPF_N}`). Antes disso,
  placeholders claramente não sensíveis (`{DATA_1}`, `{VALOR_1}`, `{CIDADE_1}`) são resgatados e
  viram texto comum;
- escreve um dado por extenso (a própria camada de regex procura CPFs, telefones, e-mails… no texto);
- cola o valor numa palavra (`CPF{CPF_1}`) ou gera um span com mais de 8 palavras, casos que a
  `gliner2` descartaria em silêncio no treino.

Não usar todos os rótulos pedidos no prompt é só um aviso: o balanço entre rótulos é feito na
montagem do dataset.

Depois de preenchido, todo texto do LLM e do LeNER-Br passa pelo **filtro de nomes vazados**
(`name_filter.py`): o checkpoint base da Fastino procura `person` com threshold 0,3, e qualquer nome
que não caia dentro de um span nosso descarta o texto. Para o threshold baixo não descartar demais,
ignoramos detecções sem letra maiúscula, com dígito ou que são só um papel ("Atendente", "Cliente").

**Negativos difíceis:** números que parecem documento mas não são pessoais (protocolo, pedido, NF,
chave de NF-e, rastreio, boleto, CNAE, processo SEI…) têm placeholders próprios (`{PEDIDO_1}`,
`{PROTOCOLO_1}`, em `negatives.py`). O `fill()` os preenche **sem criar span**: o modelo vê
"Pedido 7783-533740" ao lado de um CPF e aprende que só um dos dois é dado pessoal. Eles aparecem
em textos positivos e em textos 100% negativos (prompt próprio para o LLM, formulários e frases).

**Templates escritos à mão** (`templates.py`): qualificação jurídica ("FULANO, brasileiro, casado,
portador do RG…"), formulários ("Nome: … / CPF: …", com variações do nome do campo) e frases curtas
formais e informais, inclusive com contexto implícito ("o documento do carro tá aqui: renavam…").
Concordância de gênero: `brasileir[o|a]` vira "brasileiro" ou "brasileira" conforme o gênero
sorteado, e o mesmo gênero vai para o nome gerado. Nos textos do LLM e do LeNER-Br, o gênero do
nome vem da palavra anterior ("da", "a Sra.", "Relatora").

**Montagem do dataset** (`dataset.py` + `scripts/build_dataset.py`):

```bash
python scripts/build_dataset.py --train 40 --val 10 --out data/synthetic-teste  # ensaio, ~3 min
python scripts/build_dataset.py                                                  # completo, ~6 h
```

Cada fonte gera até atingir sua meta de exemplos aprovados. Nos textos do LLM, os rótulos pedidos
são sorteados com peso maior para os que apareceram menos até agora (balanço entre rótulos). Toda
tentativa, aprovada ou não, vai para `data/synthetic/cache/<fonte>.jsonl`, com uma seed própria
derivada de (seed, fonte, nº da tentativa): pode interromper com Ctrl+C e rodar de novo, que
continua de onde parou e o resultado é o mesmo de uma rodada direta. No fim saem `train.jsonl`,
`val.jsonl` (90/10, embaralhados com a seed) e `stats.json` (exemplos por rótulo e por fonte,
negativos, IDs corrompidos e motivos de descarte), e os dois JSONL passam pelo
`TrainingDataset.validate()` da `gliner2`. No ensaio, ~50% dos textos do gemma são aprovados; o
motivo nº 1 de descarte é placeholder inventado (`{PRAZO_1}`, `{DEVEDOR_1}`…).

**Formato (GLiNER2):** as entidades vão com **offsets** (`start`/`end`), e não só com o texto, para
não haver dúvida quando o mesmo valor aparece duas vezes. Todo rótulo do modelo aparece em toda
linha, mesmo vazio: `"cnh": []` ensina "procurei cnh e não tem".

```json
{"input": "Eu, Maria Souza, CPF 123.456.789-09…",
 "output": {"entities": {"person": [{"text": "Maria Souza", "start": 4, "end": 15}],
                         "cpf": [{"text": "123.456.789-09", "start": 21, "end": 35}],
                         "cnh": [], "…": []}}}
```

**Reprodutibilidade:** os dados não vão para o git (`data/` é ignorado). Todo dataset é
regenerável por script com **seed fixa** e é versionado quando publicado no HF Datasets.

##  Treino

| Item | Decisão |
|---|---|
| Checkpoint base | [`fastino/gliner2-privacy-filter-PII-multi`](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi) — mDeBERTa-v3-base, ~205M parâmetros, Apache 2.0, já entende PII |
| Método | **LoRA** (adapter de poucos MB) via `gliner2` (`ExtractorTrainer` + `TrainingConfig(use_lora=True)`) |
| Especialização | pt-BR. Parte dos exemplos mantém rótulos genéricos (`person`, `email`…) para evitar *catastrophic forgetting* |
| Hardware | Local, RTX 5050 8 GB, bf16. Kaggle/Colab como plano B |
| Rastreamento | **Weights & Biases** |
| Publicação | Modelo **mesclado** (base + LoRA) como artefato principal + adapter como extra |

```mermaid
flowchart LR
    BASE["Checkpoint base<br/>Fastino PII multi"] --> LORA["Fine-tuning LoRA<br/>RTX 5050"]
    DS["train / val"] --> LORA
    LORA -. métricas .-> WB["Weights & Biases"]
    LORA --> EVAL["Avaliação no<br/>teste manual"]
    EVAL --> CAL["Calibração de<br/>threshold por rótulo"]
    CAL --> MERGE["Merge base + LoRA"]
    MERGE --> HUB["HF Hub<br/>modelo + adapter"]
```

**Como rodar** (`scripts/train_lora.py`, peças testáveis em `brgliner_data/finetune.py`):

```bash
# 1) teste de fumaça: 20 passos, ~1 min — confere que tudo roda e cabe na GPU
python scripts/train_lora.py --name smoke --max-steps 20 --eval-steps 10 --val-limit 50
rm -rf data/runs/smoke

# 2) treino completo (5 épocas, ~1 h na RTX 5050; o early stopping pode parar antes)
python scripts/train_lora.py --name v1            # + --wandb para registrar no W&B

# 3) só no fim, uma vez: o modelo treinado no teste congelado, ao lado dos baselines
python scripts/predict_baseline.py lora --adapter data/runs/v1/best
python scripts/report_baselines.py               # ★ lora-v1 (oficial) + híbrido + união

# a qualquer momento, na VALIDAÇÃO: o pipeline completo (fusão) ao lado das alternativas
V="--gold data/synthetic/val.jsonl --out-dir data/eval/val-v1/preds"
python scripts/predict_baseline.py regex $V
python scripts/predict_baseline.py fastino --prompts descricao $V
python scripts/predict_baseline.py lora --adapter data/runs/v1/best $V
python scripts/report_baselines.py --gold data/synthetic/val.jsonl --preds data/eval/val-v1/preds \
    --out data/eval/val-v1.md --official fusao

# v2 (dados com datas corrigidas, decisão 48): monta em segundos, sem o LLM, e treina
mkdir -p data/synthetic-v2/cache
cp data/synthetic/cache/{llm,llm_negativo,lener}.jsonl data/synthetic-v2/cache/
python scripts/build_dataset.py --out data/synthetic-v2
python scripts/train_lora.py --name brgliner-lora-v2 --wandb \
    --train data/synthetic-v2/train.jsonl --val data/synthetic-v2/val.jsonl
```

| Hiperparâmetro | Valor | Por quê |
|---|---|---|
| Lote | 4 × acumulação 2 = **8 efetivo** | Lote 8 direto passa dos 8 GB: o driver do Windows não dá erro, transborda para a RAM e cada passo fica ~200× mais lento |
| LoRA | r = 16, alpha = 32, em todo o encoder e nas cabeças | Padrão da gliner2; ~3,3 M parâmetros treináveis (1% do modelo) |
| Learning rate | 5e-4, warmup de 10%, decaimento linear | Padrão da gliner2 para LoRA |
| Épocas | até 5, avaliação a cada 250 passos | Early stopping após 4 avaliações sem melhora |
| Melhor checkpoint | maior **F1 exato na validação** (threshold 0,5) | A mesma métrica do teste; a *loss* pode cair enquanto o modelo erra as bordas |
| Prompt | rótulo + descrição em inglês (`--prompts descricao`) | Foi melhor no zero-shot do Fastino (78,2 × 74,8); o mesmo esquema vale no treino e na inferência |

Cada rodada grava em `data/runs/<nome>/`: `best/` (o adapter, ~13 MB), `final/`,
`training_config.json` e `resumo.json` (histórico de F1 e vazamento na validação, pico de VRAM).
O teste congelado não é lido durante o treino.

##  Avaliação

**Métrica:** precisão, recall e F1 por span (*exact match*), **por rótulo**.

**Prioridade em recall:** em anonimização, um falso negativo **vaza dado**; um falso positivo só
mascara texto a mais.

**Metas da v1:**

- recall ≥ **0,95** nos identificadores brasileiros;
- recall ≥ **0,85** em `person` e `address`;
- superar todos os baselines no conjunto de teste manual.

**Baselines (zero-shot, sem treino):**

1. Só regex + checksum (a camada do próprio `brgliner`)
2. `fastino/gliner2-privacy-filter-PII-multi`
3. `fastino/gliner2.5-multi-v1` (arquitetura *boundary*, mais nova)
4. `urchade/gliner_multi_pii-v1` (já tem rótulos `cpf`/`cnpj`)
5. **Híbrido zero-shot:** regex nos IDs brasileiros + Fastino nos genéricos — a arquitetura final
   sem treino, e por isso a régua de verdade do fine-tuning

**Resultado dos baselines** (teste congelado, threshold 0,5, F1 exato em %):

| Baseline | IDs BR | Genéricos | Todos | Vazamento |
|---|---|---|---|---|
| Só regex + DV | 95,0 | 45,7 | 76,3 | 36,1 |
| Fastino PII (descrições) | 67,8 | 87,8 | 78,2 | 10,7 |
| Fastino PII (nomes dos rótulos) | 63,8 | 85,2 | 74,8 | 9,4 |
| gliner2.5-multi (descrições) | 48,0 | 80,6 | 62,5 | 15,6 |
| urchade PII (nomes dos rótulos) | 72,5 | 83,6 | 78,5 | 11,8 |
| **Híbrido: regex + Fastino (descrições)** | **95,0** | **92,9** | **93,9** | **5,1** |

*Vazamento* = % das entidades sem nenhuma previsão em cima (de qualquer rótulo): o dado que
escaparia da anonimização. O relatório completo (por rótulo, exato × parcial, vários thresholds)
fica em `data/eval/baselines.md`.

O que os números dizem:

- **Nenhum modelo sozinho chega perto da regex nos IDs** (≤ 72,5 contra 95,0), e a regex não
  enxerga nome, endereço nem data de nascimento. As duas peças se completam: é a decisão 5 em
  números.
- **O híbrido já vaza só 5%.** O que sobra é justamente o que depende de **contexto**: `address`
  (23 perdidos, como "Avenida Castro Alves, 4136"), `chave_pix` (13: um CPF, e-mail ou telefone
  usado como chave — a regex acerta o formato, mas não o papel), `rg` (10: sem DV e com formatos
  variados), `conta_bancaria` (9) e `person` (13). É aí que o fine-tuning precisa ganhar.
- **Descrições em inglês ajudam o Fastino e o gliner2.5, mas atrapalham o urchade** (o `person`
  cai de 97% para 16% com "person name"). O nome do rótulo importa — e deve ser o mesmo no treino
  e na inferência.
- **O threshold mexe pouco** (F1 do Fastino entre 77 e 78 de 0,3 a 0,7). Ele é calibrado na
  validação, na fase 6, nunca no teste.
- A regex foi escrita conhecendo os formatos dos geradores, e os valores do teste vêm deles (menos
  nos 46 textos à mão): nos textos à mão, o recall dela nos IDs cai de 92% para 85%. A nota da
  regex é um teto otimista.

```bash
python scripts/predict_baseline.py regex
python scripts/predict_baseline.py fastino --prompts descricao     # e --prompts rotulo
python scripts/predict_baseline.py gliner25 --prompts descricao
~/.venvs/gliner-v1/bin/python scripts/predict_baseline.py urchade --prompts rotulo
python scripts/report_baselines.py                                 # → data/eval/baselines.md
```

O `urchade` usa a biblioteca `gliner` (v1), que rebaixaria o `transformers` do projeto; ele roda
num venv próprio, com o PyTorch de CPU (300 textos levam ~1 min):

```bash
python3 -m venv ~/.venvs/gliner-v1
~/.venvs/gliner-v1/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
~/.venvs/gliner-v1/bin/pip install gliner sentencepiece protobuf
~/.venvs/gliner-v1/bin/pip install --no-deps -e .
```

**Conjunto de teste manual (300 exemplos):**

- gerado com **prompts, templates e LLM diferentes** dos do treino (o `qwen3:8b`; o treino usa o
  `gemma3:4b`), para evitar vazamento;
- inclui 46 textos escritos à mão;
- todos revisados e corrigidos no **Label Studio**;
- montado **antes** do treino, para não enviesar.

**Como o teste é montado** (`brgliner_data/testset.py`, `brgliner_data/labelstudio.py`):

| Item | Treino | Teste |
|---|---|---|
| LLM | `gemma3:4b` | `qwen3:8b` |
| Gêneros de texto | `llm.GENRES` | `testset.TEST_GENRES` (nenhum em comum) |
| Prompt | regras numeradas | outra redação e estrutura |
| Seeds dos valores | `<seed>:<fonte>:<i>` | `teste:<seed>:<tipo>:<i>` (nenhum CPF repetido) |
| Nome escrito por extenso | descarta o texto | vira sugestão para a revisão (texto real tem nome solto) |
| Rótulos | os 18 do modelo | os 19, inclusive `processo_cnj` (avalia o pipeline inteiro) |
| Revisão | automática | humana, um por um |

Os rótulos pedidos ao qwen começam sempre pelo menos visto até agora, para cada um dos 19 aparecer
em pelo menos ~12 textos: com 5 textos, um erro derruba o recall em 20 pontos. Textos com muitas
sequências de 8 palavras em comum com o `train.jsonl` são descartados (contaminação).

```bash
python scripts/build_test.py      # ~270 textos do qwen + data/test/manual.txt → tarefas pré-anotadas
# revisão no Label Studio → Export → JSON
python scripts/import_test.py data/test/labelstudio/export.json   # → data/test/test.jsonl
```

**Resultado da revisão:** 316 textos revisados (270 do qwen + 46 escritos à mão), 16 descartados
(o qwen pôs um placeholder no lugar errado e a frase ficou sem sentido, como CEP no lugar de valor
em reais) → **300 exemplos, 52 sem nenhum dado pessoal**. O rótulo com menos textos é o `pis` (21).
A revisão apagou sobretudo `person` falsos do modelo ("pai", "cliente") e `birth_date` em datas que
não eram de nascimento, e trocou `cpf`/`chave_pix`/`email` conforme o contexto.

**O teste está congelado** (`data/test/test.jsonl`, sha256 `6074e651…cb1903`): não muda mais e
nenhum texto dele é usado para ajustar prompt, limiar ou treino — senão a nota deixa de valer.

As regras de marcação de cada rótulo estão no [guia de anotação](https://github.com/jvecodev/brazilian-gliner/blob/main/docs/guia_anotacao.md). A pré-anotação junta três origens: spans dos placeholders (exatos), a regex e o modelo base da
Fastino em zero-shot; na revisão, você confere, corrige e completa. O Label Studio conta posições
em UTF-16 (JavaScript), e o Python em code points: um emoji desalinharia todos os spans seguintes,
por isso os offsets são convertidos na ida e na volta.

##  Infraestrutura e ambiente

| Componente | Escolha |
|---|---|
| GPU | NVIDIA RTX 5050 (8 GB, Blackwell) no WSL2 |
| Python | **3.13** (o do sistema), num **venv** com **pip**. O `gliner2` é testado oficialmente até o 3.12, mas o `check_env.py` confirmou o 3.13 na prática; o pacote exige ≥ 3.12 |
| PyTorch | Build **cu130** (CUDA 13.0) do índice oficial do PyTorch. A arquitetura Blackwell exige CUDA ≥ 12.8, e o driver atual suporta até CUDA 13.1 — por isso não usamos a build 13.2 do PyPI |
| LLM local | **Ollama** instalado nativamente no WSL |
| Anotação | **Label Studio** via Docker |
| Experimentos | **Weights & Biases** |

>  Com 8 GB de VRAM, **geração (Ollama) e treino não rodam ao mesmo tempo**: são fases
> separadas do pipeline.

### Setup

```bash
# 1. ambiente virtual
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip            # pip ≥ 25.1 entende o --group dev abaixo

# 2. PyTorch com CUDA 13.0 PRIMEIRO (sem GPU NVIDIA: troque cu130 por cpu)
pip install torch --index-url https://download.pytorch.org/whl/cu130

# 3. o projeto em modo editável + geração de dados + treino + ferramentas (ruff, pytest, build)
pip install -e . --group dev --group data --group train

# 4. conferir o ambiente (GPU, PyTorch; --model baixa o modelo base e roda um exemplo)
python scripts/check_env.py --model

# 5. Ollama + modelos do bake-off (pede senha de sudo)
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:8b
ollama pull gemma3:4b

# 6. Weights & Biases (o próprio comando mostra o link para gerar a API key)
wandb login

# 7. Label Studio (só na fase 3)
docker run -it -p 8080:8080 -v $(pwd)/data/labelstudio:/label-studio/data heartexlabs/label-studio:latest
```

**Por que o PyTorch é instalado antes, separado?** O `pyproject.toml` só diz que o projeto
precisa de `torch`, não *qual build*. Se o pip resolver sozinho, ele baixa a build padrão do PyPI
(compilada para CUDA 13.2, mais nova que o driver). Instalando antes, a partir do índice do
PyTorch, o pip vê que o `torch` já está satisfeito e não o substitui.

**Grupos de dependências:** `--group dev`, `--group data` e `--group train` são *grupos* (PEP 735):
existem só no repositório e não vão para o PyPI. Quem instala o pacote recebe só a inferência; o
`brgliner_data` (gerar dados, avaliar, treinar) só faz sentido junto com os `scripts/` daqui
(decisão 54).

##  Estrutura do repositório

```
brazilian-gliner/
├── src/
│   ├── brgliner/            # pacote público (pip install brgliner)
│   │   ├── validators/      # DV de CPF, CNPJ, CNH, PIS, título, CNS, CNJ, RENAVAM…
│   │   ├── patterns.py      # camada de regex: candidatos por formato + DV de cada rótulo
│   │   ├── regex_only.py    # baseline 1: só regex + DV (python -m brgliner.regex_only "…")
│   │   ├── labels.py        # os 19 rótulos e a descrição em inglês que o modelo vê
│   │   ├── spans.py         # Span: o formato de saída comum a todas as camadas
│   │   ├── model.py         # GLiNER2 + adapter; lê textos longos em janelas sobrepostas
│   │   ├── fusion.py        # regras de fusão regex + modelo (bordas, rótulo, DV forte)
│   │   ├── detector.py      # Detector: regex + modelo + fusão + propagação numa chamada
│   │   ├── propagate.py     # repetições e partes de nomes ("Carla assina"); bordas dos nomes
│   │   ├── __main__.py      # linha de comando: python -m brgliner / brgliner "texto"
│   │   └── anonymize.py     # Anonymizer: tag / mask / fake
│   └── brgliner_data/       # geração de dados, avaliação e treino (só no repositório, fora do pacote)
│       ├── generators.py    # valores por rótulo: DV válido/corrompido, Faker pt_BR, variação de formato
│       ├── placeholders.py  # "{CPF_1}" → valor + offsets
│       ├── records.py       # formato JSONL da gliner2 + checagem de fronteira de palavra
│       ├── negatives.py     # números não pessoais (protocolo, pedido, NF…): valor sem span
│       ├── llm.py           # prompts por gênero (positivos e negativos) + cliente Ollama
│       ├── quality.py       # checagens que aprovam ou descartam um texto do LLM
│       ├── templates.py     # qualificação, formulários e frases escritos à mão
│       ├── name_filter.py   # descarta textos com nome de pessoa sem rótulo (Fastino zero-shot)
│       ├── dataset.py       # montagem: fontes, metas, cache retomável, train/val, stats
│       ├── testset.py       # conjunto de teste: gêneros/prompt próprios, qwen, textos à mão
│       ├── labelstudio.py   # tarefas pré-anotadas ↔ export revisado (offsets UTF-16)
│       ├── evaluation.py    # métricas no teste: exato, parcial, vazamento; híbrido zero-shot
│       ├── finetune.py      # treino: esquema de rótulos, dados com descrição, F1 na validação
│       └── corpora/         # adaptadores de corpora públicos (lener.py)
├── data/                    # ignorado pelo git (raw/, synthetic/, test/, eval/, runs/)
├── docs/                    # guia de anotação, ADRs e diagramas
│   └── hf/                  # model card e dataset card do Hugging Face (com o marcador {HF_USER})
├── notebooks/               # brgliner_demo.ipynb: a demo, aberta no Google Colab
├── space/                   # demo Gradio para HF Space (exige PRO; não publicada, decisão 62)
├── tests/
├── scripts/                 # check_env, bakeoff, demo_pipeline, build_dataset, build_test, import_test,
│                            # predict_baseline, report_baselines, train_lora, merge_lora, prepare_hf
├── .github/workflows/       # ci.yml e release.yml
└── pyproject.toml
```

**O que vai para onde:**

| Comando | Instala |
|---|---|
| `pip install brgliner` (fase 8; hoje: `pip install dist/brgliner-0.1.0-py3-none-any.whl`) | Só inferência: regex, modelo, fusão, propagação, anonimizador e o comando `brgliner` (~50 KB + PyTorch) |
| `pip install -e . --group data` | + geração de dados (Faker, cliente Ollama), só no repositório |
| `pip install -e . --group train` | + treino (LoRA, W&B), só no repositório |

**Gerar e testar o pacote** (o mesmo que o CI faz no job `package`):

```bash
python -m build                                   # → dist/brgliner-0.1.0-py3-none-any.whl e .tar.gz
python3 -m venv ~/.venvs/brgliner-teste           # venv limpo, fora do projeto
~/.venvs/brgliner-teste/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
~/.venvs/brgliner-teste/bin/pip install dist/brgliner-0.1.0-py3-none-any.whl
cd ~ && ~/.venvs/brgliner-teste/bin/brgliner "CPF 529.982.247-25"   # → CPF [CPF]
```

##  Qualidade, CI e releases

- **Lint e formatação:** `ruff` (rodado no editor ou com `ruff check --fix`). **Sem
  pre-commit.**
- **Testes:** `pytest`, com foco nos validadores, geradores, fusão e anonimizador. Testes que
  precisam de GPU ou do modelo levam os marcadores `@pytest.mark.gpu` / `@pytest.mark.model` e
  rodam só localmente.

### GitHub Actions

**`ci.yml` — integração contínua.** Roda em todo push na `main` e em todo pull request, numa
máquina Linux só com CPU (~1–2 min):

```yaml
name: CI
on:
  push:
    branches: [main]
  pull_request:

jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
          cache: pip
      - run: pip install --upgrade pip
      - run: pip install torch --index-url https://download.pytorch.org/whl/cpu   # sem GPU no CI
      - run: pip install -e . --group dev --group data   # data: Faker, nos testes dos geradores
      - run: ruff check .
      - run: ruff format --check .
      - run: pytest -m "not gpu and not model"

  package:  # o pacote, instalado num venv limpo, funciona fora do repositório?
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
      - run: pip install build && python -m build
      - run: python -m venv /tmp/usuario
      - run: /tmp/usuario/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
      - run: /tmp/usuario/bin/pip install dist/*.whl
      - run: cd /tmp && /tmp/usuario/bin/brgliner "CPF 529.982.247-25" | grep -qx "CPF \[CPF\]"
      - run: cd /tmp && ! /tmp/usuario/bin/python -c "import brgliner_data"   # não pode ir junto
```

**`release.yml` — publicação no PyPI.** Gera o pacote uma vez e publica por *trusted publishing*
(OIDC): o PyPI confia neste workflow, e não há token guardado no repositório. Duas formas de rodar:

| Como | Para onde | Para quê |
|---|---|---|
| à mão: aba *Actions* → *Release* → *Run workflow* | **TestPyPI** (`test.pypi.org`) | ensaio: conferir a página e o `pip install` antes do de verdade |
| enviando uma tag `vX.Y.Z` | **PyPI** | a publicação real; o job confere antes que a tag bate com a versão do `pyproject.toml` |

A conferência da tag existe porque uma versão publicada no PyPI **nunca pode ser substituída**,
nem apagando: errar a tag custaria um número de versão.

```bash
# 1. ensaio (depois de cadastrar o publisher no TestPyPI): Actions → Release → Run workflow
python3 -m venv /tmp/ensaio && /tmp/ensaio/bin/pip install \
    --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ brgliner
# 2. de verdade
git tag v0.1.0
git push origin v0.1.0
```

> O trusted publishing exige um cadastro único em cada site (pypi.org e test.pypi.org): em
> *Publishing* → *Add a new pending publisher*, informar o repositório `jvecodev/brazilian-gliner`,
> o workflow `release.yml` e o environment (`pypi` ou `testpypi`).

### Hugging Face: modelo, dataset e demo

Tudo é montado localmente em `data/release/` e só sobe com um comando explícito:

```bash
python scripts/merge_lora.py data/runs/brgliner-lora-v1/best        # modelo único + confere previsões
python scripts/prepare_hf.py --hf-user JoaoVCO                     # → data/release/{model,dataset,space}

hf auth login                                                       # token "write" do Hugging Face
hf upload JoaoVCO/brgliner-pii-v1 data/release/model
hf upload JoaoVCO/brgliner-pii-synthetic data/release/dataset --repo-type dataset
# demo: notebooks/brgliner_demo.ipynb no Colab (o Space Gradio exige PRO, decisão 62)
```

- **Modelo:** o mesclado na raiz (1,2 GB, carrega sem o `peft` e sem baixar o base) e o adapter
  em `adapter/` (13 MB). O `merge_lora.py` compara os dois na validação: 600 de 600 textos com
  os mesmos spans, confiança diferente em no máximo 0,00001, e o mesclado ~10% mais rápido.
- **Dataset:** `train` e `validation` na configuração padrão; o teste, se publicado, numa
  configuração `test` à parte, porque tem um rótulo a mais (`processo_cnj`).
- **Demo:** [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jvecodev/brazilian-gliner/blob/main/notebooks/brgliner_demo.ipynb) o notebook `notebooks/brgliner_demo.ipynb` instala o pacote do PyPI, baixa o
  modelo do Hugging Face e anonimiza um texto num formulário. A pasta `space/` (Gradio) continua
  pronta para o dia em que valer a pena um Space pago.
- **Avisos de licença:** os dois repositórios levam um `NOTICE` com o aviso exigido pelos termos
  do Gemma e, no dataset, a licença MIT do LeNER-Br (decisão 58).

##  Privacidade e LGPD

- **Nenhum dado pessoal real** é coletado, versionado ou publicado. Todos os valores sensíveis são
  gerados sinteticamente (CPFs/CNPJs com DV válido não correspondem intencionalmente a ninguém).
- Corpora públicos são usados apenas para o **texto ao redor**: nomes e locais reais são
  **pseudonimizados** com Faker antes de qualquer uso, frases com nomes não anotados são
  descartadas, e os identificadores são injetados pelos nossos geradores.
- Por quê: mesmo dados tornados públicos (como decisões judiciais) só podem ser tratados de forma
  compatível com a finalidade original (LGPD, art. 7º, §§ 3º e 4º). Republicá-los num dataset
  ampliaria a exposição de pessoas que nunca consentiram.
- O `brgliner` é uma **ferramenta de apoio**: nenhum detector tem recall de 100%. Em uso real,
  combine-o com revisão humana.

##  Roadmap

- [x] **Fase 0 — Setup:** venv + pip, Python 3.13, PyTorch + CUDA, Ollama, W&B, CI (`ci.yml`)
- [x] **Fase 1 — Validadores e regex:** DV de todos os IDs, detectores por formato → **baseline 1**
- [x] **Fase 2 — Dados sintéticos:** geradores ✓, placeholders + formato ✓, bake-off do LLM ✓ (gemma → treino, qwen → teste), templates ✓, filtro de nomes vazados ✓, negativos difíceis ✓, LeNER-Br ✓, montagem ✓ (6.002 treino + 600 validação, 282 min)
- [x] **Fase 3 — Teste manual:** 300 exemplos revisados no Label Studio (**antes** de treinar) · 270 do qwen + 46 à mão, 16 descartados na revisão · congelado em 11/12/2026
- [x] **Fase 4 — Baselines zero-shot:** regex, Fastino PII, gliner2.5-multi, urchade e híbrido regex + Fastino · a régua é o híbrido: F1 93,9, vazamento 5,1%
- [x] **Fase 5 — Fine-tuning LoRA:** v1 em 58 min na RTX 5050 · teste: F1 94,8 e vazamento 1,0% (régua: 93,9 e 5,1%) · dados v2 prontos (datas, decisão 48), treino da v2 pendente
- [x] **Fase 6 — Avaliação:** análise de erros da v1 (vício da data, CNH × CPF, CNS × título) · avaliação na validação com as mesmas ferramentas · threshold único 0,5 (decisão 53)
- [x] **Fase 7 — Pacote:** `Detector` (modelo + regex + fusão + propagação), `Anonymizer` (tag/mask/fake), comando `brgliner`, pacote 0.1.0 testado num venv limpo
- [x] **Fase 8 — Publicação:** modelo e dataset v1 no HF (`JoaoVCO/brgliner-pii-v1`, `JoaoVCO/brgliner-pii-synthetic`) · `pip install brgliner` 0.1.0 no PyPI, ensaiado antes no TestPyPI · demo no Google Colab

##  Registro de decisões

| # | Decisão | Motivo |
|---|---|---|
| 1 | Objetivo: aprender o processo + publicar no HF | Projeto pessoal e de portfólio |
| 2 | Detector + anonimizador | Detectar sem anonimizar tem pouco uso prático |
| 3 | Textos formais + informais; sem OCR/logs | OCR é outro problema; em logs, regex basta |
| 4 | IDs brasileiros + PII genérica | Sem PII genérica, o modelo não serve sozinho para anonimizar |
| 5 | Arquitetura híbrida regex + GLiNER2 | Regex resolve formato fixo; modelo resolve contexto; regex vira baseline honesto |
| 6 | Dados 100% sintéticos | LGPD e ética |
| 7 | Docs em PT (resumo em EN), código e rótulos em EN/sigla | Público brasileiro, ecossistema internacional |
| 8 | Base: Fastino PII multi | Já entende PII, backbone multilíngue, Apache 2.0 |
| 9 | LoRA | Mais leve, cabe na RTX 5050 e é didático |
| 10 | Especialista em pt-BR | Foco do projeto; perda em outros idiomas é aceitável |
| 11 | `address` = logradouro + número | Limite de 8 palavras por span do modelo base |
| 12 | Prioridade em recall | Falso negativo vaza dado |
| 13 | LLM local via Ollama, com placeholders | Custo zero; IDs válidos e offsets exatos |
| 14 | Rótulo pelo contexto, não pelo checksum | Erros de digitação continuam sendo dado sensível |
| 15 | Teste manual com fontes distintas do treino | Evitar vazamento treino → teste |
| 16 | venv + pip + Python 3.13 + ruff + pytest + GH Actions, sem pre-commit | Ferramental padrão do Python, sem ferramentas extras; CI e release automatizados |
| 17 | Dados regeneráveis por seed, sem DVC | Simplicidade na v1 |
| 18 | LeNER-Br pseudonimizado (`PESSOA`/`LOCAL` → Faker) | LGPD, coerência com a regra "nenhum dado real" e evitar que o modelo decore nomes |
| 19 | NER auxiliar da pseudonimização = checkpoint base da Fastino em zero-shot | Já é dependência; threshold baixo, porque descartar frase é barato |
| 20 | Nenhum LLM na inferência; LLM só offline para gerar dados | Velocidade, instalação sem GPU/Ollama e determinismo (o LLM "ensina" o GLiNER via dados — destilação) |
| 21 | ~10% dos IDs de treino com DV inválido e rótulo correto | Evitar o atalho "só é CPF se o DV fechar" |
| 22 | Cascata com LLM fica como experimento da v2 | Primeiro medir o GLiNER sozinho; sem baseline não há como provar ganho |
| 23 | Fusão: bordas da regex, rótulo do modelo | Regex é exata nas bordas; só o contexto desempata IDs com o mesmo formato |
| 24 | DV da CNH pelo algoritmo da comunidade; título de eleitor sem a exceção SP/MG | A CNH não tem especificação oficial pública, e a exceção do título não está na Res. TSE 23.659/2021; o que importa é gerador e validador usarem a mesma regra (conferida com a `validate-docbr`) |
| 25 | A regex devolve *candidatos* (todos os rótulos cujo formato casa, com o DV de cada), inclusive com DV inválido | Um mesmo número pode passar em vários DVs (ex.: `12345678900` é CNH, PIS e RENAVAM válidos); quem decide é o contexto |
| 26 | `processo_cnj` fica só com a regex (fora do treino do modelo) | Formatado, ocupa 9 palavras e o modelo base só prevê spans de até 8; o formato é único e o DV módulo 97 é forte |
| 27 | Entidades de treino com offsets, todos os rótulos em toda linha | Sem ambiguidade quando um valor se repete; rótulo vazio é sinal negativo explícito |
| 28 | Texto do LLM com dado escrito por extenso ou placeholder inventado é descartado | Um valor sem rótulo ensinaria o modelo a ignorá-lo; gerar outro texto é barato |
| 29 | `gemma3:4b` gera o treino; `qwen3:8b` gera o teste | Português mais natural onde não há revisão humana; LLM diferente no teste evita nota inflada por vícios de escrita; os erros do qwen são filtrados na revisão manual |
| 30 | Negativos difíceis como placeholders sem span (`{PEDIDO_1}`) | O mesmo mecanismo dos positivos: o LLM decide onde o número cabe, nós geramos o valor; o modelo aprende o contraste "pedido × CPF" no mesmo texto |
| 31 | Filtro de nomes ignora detecções sem maiúscula, com dígito ou só de papel | O threshold baixo (0,3) marcava "atendente", "cliente" e códigos de rastreio; o custo aceito é deixar passar um "joão" em minúsculas |
| 32 | Montagem com cache por tentativa e seed derivada de (seed, fonte, nº) | A geração leva horas: interromper e retomar não muda o resultado, e o cache guarda os motivos de descarte para análise |
| 33 | No teste, nome escrito por extenso vira sugestão em vez de descartar o texto | Texto de verdade tem nome solto; descartar deixaria o teste mais fácil que a vida real. A revisão humana garante o rótulo |
| 34 | O teste anota os 19 rótulos, inclusive `processo_cnj` | Ele avalia o pipeline inteiro (regex + modelo + fusão), não só o modelo |
| 35 | Contaminação medida por sequências de 8 palavras em comum com o treino | Barato e suficiente para pegar texto quase repetido; valores gerados nunca coincidem |
| 36 | Label Studio num venv separado | São ~160 dependências (Django etc.) que não têm nada a ver com o pacote e poderiam conflitar com o `.venv` |
| 37 | Texto do teste com placeholder absurdo é descartado, não só desrotulado | "R$ 72294221,00" tem cara de CEP: manter sem rótulo puniria o modelo numa situação que não existe no mundo real |
| 38 | Teste congelado com hash sha256 | `data/` fica fora do git; o hash permite conferir que a régua não mudou entre os experimentos |
| 39 | Previsões gravadas com threshold baixo (0,1); o threshold é aplicado no relatório | Um passe na GPU serve para comparar vários thresholds; o teste só mostra a tendência, a escolha é na validação |
| 40 | Três métricas: exata, parcial e vazamento | Exata é a oficial; parcial separa erro de borda de erro de detecção; vazamento é o que importa para anonimizar (CPF marcado como `cnh` ainda é mascarado) |
| 41 | O híbrido regex + Fastino zero-shot é a régua principal do fine-tuning | É a arquitetura final sem treino; se o modelo treinado não o superar, bastaria juntar as peças prontas. Só o checkpoint base entra, escolhido antes de ver os números |
| 42 | `urchade` num venv próprio, com PyTorch de CPU | A `gliner` v1 exige `transformers<5.23`; o projeto usa 5.25. CPU basta para 300 textos e evita baixar outra build CUDA |
| 43 | Lote 4 com acumulação 2 (efetivo 8) | Lote 8 estoura os 8 GB e o WSL transborda para a RAM sem erro: 0,2 s → 40 s por passo. Com 4 × 2 o pico é 6 GB |
| 44 | O melhor checkpoint é escolhido pelo F1 exato na validação, não pela loss | É a métrica que vale no teste; a validação é sintética (gemma), então o teste continua intocado |
| 45 | A avaliação durante o treino já infere com threshold 0,5 | No início o modelo oscila e, com piso 0,1, devolvia milhares de candidatos: 50 textos passaram de 2 s para vários minutos |
| 46 | Com o modelo no cache, o treino roda com `HF_HUB_OFFLINE=1` | A biblioteca consulta o Hub a cada carga e o site devolve 429 depois de várias rodadas seguidas |
| 47 | Sistema oficial no teste: LoRA em tudo, regex só no `processo_cnj` | Escolhido na validação antes de rodar o teste (F1 98,6 contra 94,3 do híbrido regex nos IDs + LoRA nos genéricos). O híbrido e a união regex ∪ LoRA entram no relatório só como comparação; trocar de sistema depois de ver o teste seria ajustar no teste |
| 48 | Dados v2: o ano das datas que não são nascimento é espalhado (1930–2026) | A v1 marcou 29 datas de evento como `birth_date` no teste, 26 delas com ano ≤ 1999: no treino, data antiga era nascimento em ~80% das vezes. A v2 reaproveita o cache do gemma, troca só o ano (mesmo comprimento, spans intactos) e soma frases com nascimento e outras datas lado a lado; data antiga vira nascimento em ~36%. Achado no teste, então a v2 pede um teste novo |
| 49 | O modelo lê textos longos em janelas de 150 palavras, com 30 em comum | O treino teve textos de até ~200 palavras e a gliner2 não corta sozinha. Cada janela é dona do miolo dela e a sobreposição tem o dobro do maior span (8), então nenhum span é cortado ou contado duas vezes. Num documento de 2.562 palavras (22 janelas), 136 de 138 spans saíram iguais aos de ler cada texto separado |
| 50 | Fusão: só DV forte (2 dígitos) desmente o modelo; `chave_pix` do modelo sempre vence | Na validação, fusão 98,8 F1 / 0,14% de vazamento, contra 98,6 / 0,24% do LoRA + regex do CNJ e 95,3 / 0,14% da união. Com DV de 1 dígito, um telefone virava PIS. As regras b-d foram refinadas depois de ver os erros da v1 no teste, então a fusão só tem número honesto num teste novo |
| 51 | `fake` com listas embutidas, sem Faker | O pacote de inferência fica sem dependência nova. Documentos saem com DV válido e na mesma máscara do original; a troca é consistente no documento (o mesmo CPF com e sem máscara, "Maria Souza" … "Maria"), e nenhuma palavra do nome verdadeiro reaparece no falso |
| 52 | `mask` segue o padrão do governo no CPF (`***.456.789-**`) e preserva o tamanho no resto | É o formato que o leitor brasileiro reconhece. Preservar o tamanho revela o comprimento do nome; quando isso importa, a saída é `tag` |
| 53 | Threshold único de 0,5, sem calibração por rótulo (por enquanto) | Na validação v1 o F1 da fusão mal se mexe entre 0,3 e 0,7 (98,8 / 98,9 / 98,9): o modelo dá confiança perto de 1 ou perto de 0, e a validação sintética já está saturada. Calibrar por rótulo aqui seria ajustar ruído; vale rever com a validação da v2 e o teste novo |
| 54 | O pacote publicado leva só o `brgliner`; `data` e `train` viram grupos (PEP 735) | O `brgliner_data` só funciona com os `scripts/` do repositório, que não vão para o PyPI. Quem instala recebe ~50 KB de código e só a dependência `gliner2[local]`; no modo editável, `src/` inteira continua no caminho |
| 55 | Propagação: primeiro nome sempre; sobrenome sozinho só com tratamento ("Sr. Rocha"); nunca antes de "S/A"/"Ltda." nem depois de "São" | O modelo acha "Carla Mendes Rocha" e perde o "Carla assina." adiante. Propagar todo sobrenome criou 12 falsos positivos na validação ("Teixeira S/A", "1.ª Câmara"); com as restrições, 1. A validação (textos curtos, recall de pessoa já 100%) não mede o ganho, só confere que não piora |
| 56 | Nome com maiúsculas perde as palavras minúsculas do fim ("Maria confirma" → "Maria") | O modelo às vezes estica o nome sobre o verbo seguinte. Partículas no meio ficam e nomes todo em minúsculo (chat) não são tocados |
| 57 | O modelo vai para o HF mesclado, com o adapter numa subpasta | Mesclado, carrega com uma linha e sem baixar o base (1,2 GB) nem depender do `peft`; o adapter (13 MB) fica para quem quiser treinar em cima. O `merge_lora.py` confere que os dois preveem o mesmo antes de publicar |
| 58 | Modelo Apache 2.0, dataset MIT, ambos com `NOTICE` do Gemma | O modelo herda a licença do base. O dataset tem texto do LeNER-Br (MIT, que exige levar o aviso de copyright) e saídas do Gemma: os termos não reivindicam as saídas, mas um modelo treinado com elas pode contar como "derivado", e o aviso exigido nesse caso custa uma linha |
| 59 | Publicação no PyPI passa antes pelo TestPyPI, e a tag tem de bater com a versão | No PyPI uma versão nunca pode ser substituída; o ensaio pega README quebrado ou dependência errada sem gastar número |
| 60 | Demo com aviso "não cole dados reais", limite de 5.000 caracteres e telemetria desligada | O texto digitado vai para servidores do Hugging Face; a demo serve para mostrar, e o uso de verdade é o pacote, rodando na máquina de quem usa |
| 61 | Dado falso: nome do mesmo gênero quando dá para saber; rua nunca igual à real | Achados testando a demo: "o Pedro" virava "o Juliana", e "Rua das Flores, 42" podia virar "Rua das Flores, 1355" por sorteio, o que parece vazamento |
| 62 | Demo no Google Colab em vez de HF Space | Em 12/2026 o Hugging Face passou a exigir PRO para Spaces Gradio, mesmo na CPU grátis. O Colab é grátis, roda o modelo completo (com GPU opcional) e o texto fica na sessão de quem usa; o `space/` fica pronto caso um dia valha pagar |

Decisões futuras serão registradas como ADRs em `docs/adr/`.

##  Referências

- [fastino/gliner2-privacy-filter-PII-multi](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi) — modelo de inspiração e checkpoint base
- [fastino-ai/GLiNER2](https://github.com/fastino-ai/GLiNER2) — biblioteca, formato de dados e trainer
- [urchade/gliner_multi_pii-v1](https://huggingface.co/urchade/gliner_multi_pii-v1) — baseline
- [LeNER-Br](https://github.com/peluz/lener-br) — corpus jurídico pt-BR anotado (licença MIT)
- [Ollama](https://ollama.com) · [Weights & Biases](https://wandb.ai) · [Label Studio](https://labelstud.io)
- [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/)

## 📄 Licença

O código está sob a licença [MIT](LICENSE). Os pesos do modelo derivam de um checkpoint Apache 2.0
e serão publicados sob **Apache 2.0**.
