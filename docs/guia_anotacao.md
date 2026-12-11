# Guia de anotação do conjunto de teste

Este guia vale para a revisão no Label Studio (fase 3). Ele segue as mesmas regras com que o treino
foi gerado. Se o teste marcar um span de um jeito e o treino de outro, o modelo "erra" no teste sem
ter errado de verdade, e a nota deixa de medir o que importa.

**Regra de ouro:** marque o **valor**, nunca a palavra que o anuncia.
`CPF: [529.982.247-25]`, e não `[CPF: 529.982.247-25]`.

## Como revisar cada texto

1. **Leia o texto inteiro antes de olhar as marcações.**
2. **Confira cada marcação sugerida:**
   - o rótulo está certo?
   - começa e termina no lugar certo?
   - Apague as que estão erradas.
3. **Procure o que faltou.** É aqui que estão os erros mais caros: um dado sem marcação no teste
   esconde um vazamento.
4. **Texto sem conserto?** Marque **descartar** e siga para o próximo (veja "Quando descartar").
5. **Envie** (Submit), mesmo que o texto não tenha nenhum dado pessoal. Um texto sem marcação e
   revisado é um negativo, e negativos são importantes.

As sugestões vêm de três origens (o campo "meta" de cada região):

| Origem | Confiabilidade | O que fazer |
|---|---|---|
| `gerador` | alta: o valor foi colocado por nós | conferir o **rótulo** (ex.: um `{CPF_1}` usado como chave PIX vira `chave_pix`) |
| `regex` | média: acerta o formato, não o contexto | conferir o contexto ("Pedido 987.654.321-00" **não** é CPF) |
| `modelo` | baixa: zero-shot com threshold baixo | desconfiar ("pai", "gato", "cliente" não são nomes) |

## Fronteiras do span

- **Sem espaço nem pontuação nas pontas:** `CPF [123.456.789-09].`, e não `CPF [123.456.789-09.]`.
- **Valor repetido:** marque **todas** as ocorrências.
- **Um span, um rótulo:** sem sobreposição. Se um nome está dentro de um endereço
  ("Rua Castro Alves, 42"), o span inteiro é `address` e não há `person` dentro.
- **ID com dígito verificador errado** (CPF "111.111.111-11", CNH com um dígito trocado):
  **continua marcado** com o rótulo do contexto. Erro de digitação ainda é dado sensível.
- **Caixa alta, sem pontuação, com espaços** ("CPF 52998224725", "MARIA DA SILVA"): marque
  normalmente.

## Rótulos

### Identificadores brasileiros

| Rótulo | O que entra no span | O que fica de fora | Exemplos |
|---|---|---|---|
| `cpf` | o número, em qualquer formato | "CPF", "nº", "CPF/MF" | `[529.982.247-25]`, `[52998224725]`, `[529 982 247 25]` |
| `cnpj` | o número | "CNPJ", razão social | `[12.345.678/0001-95]` |
| `rg` | o número, incluindo prefixo de UF colado ("MG-") | "RG", "SSP/SP", órgão emissor | `RG [12.345.678-9] SSP/SP`, `[MG-12.345.678]` |
| `cnh` | o número de registro | "CNH", categoria, validade | `CNH [04827163950], categoria B` |
| `pis` | PIS, PASEP, NIT ou NIS | a sigla | `NIT [123.45678.90-1]` |
| `titulo_eleitor` | o número do título | zona e seção | `título [1234 5678 9012]` |
| `cns` | o número do cartão SUS | "CNS", "cartão SUS" | `[898 0012 3456 7890]` |
| `processo_cnj` | o número completo NNNNNNN-DD.AAAA.J.TR.OOOO | "processo", "autos nº" | `autos nº [0001234-56.2024.8.26.0100]` |
| `oab` | **sigla + UF + número**, o trecho inteiro | o nome do advogado | `[OAB/SP 123.456]`, `[OAB/RJ nº 98765]`, `[OAB 12.345/MG]` |
| `placa` | a placa | modelo, cor e ano do carro | `[ABC1D23]`, `[DKX-5539]` |
| `renavam` | o número | "RENAVAM" | `[00123456789]` |
| `chave_pix` | a chave, **qualquer que seja o formato** | "chave pix", "pix:" | `pix [3f2a…-uuid]`, `chave [529.982.247-25]` |
| `conta_bancaria` | **agência + conta juntas**, com as palavras do meio | nome do banco | `[ag. 1234 c/c 5678-9]`, `[agência 0001, conta 12345-6]` |
| `cep` | o número | "CEP" | `CEP [01310-100]` |

O `chave_pix` depende do **contexto**: se um CPF, e-mail ou telefone aparece **como chave PIX**
("faz o pix pra chave 529.982.247-25"), o rótulo é `chave_pix`, e não `cpf`. É o caso mais comum
de rótulo `gerador` que precisa ser trocado na revisão.

### PII genérica

| Rótulo | O que entra no span | O que fica de fora | Exemplos |
|---|---|---|---|
| `person` | o nome, completo ou parcial | títulos e tratamentos ("Dr.", "Sra.", "dona") | `Dra. [Ana Souza]`, `a [Rosa] da frente` |
| `address` | logradouro + número + complemento | bairro, cidade, UF, CEP | `[Rua das Flores, 42, apto 71], Jardim X, Campinas` |
| `phone` | o número, com DDD, +55 e parênteses | "tel.", "cel.", "zap" | `[(11) 91234-5678]`, `[+55 21 98765-4321]` |
| `email` | o endereço inteiro | "e-mail:" | `[ana.souza@gmail.com]` |
| `birth_date` | **só data de nascimento**, em qualquer formato | outras datas (consulta, vencimento, emissão) | `nascida em [14/03/1988]`, `DN [3 de maio de 1990]` |

## Casos difíceis: o que **não** marcar

| Caso | Exemplo | Por quê |
|---|---|---|
| Número com cara de documento, mas que é outra coisa | "Pedido 987.654.321-00", "protocolo 12345678901", "NF 000.123.456" | É o negativo difícil que o teste precisa ter. O contexto manda, não o formato. |
| Parentesco, papel ou palavra comum | "meu pai", "a cliente", "o responsável", "gente", "o gato" | Não identificam ninguém. |
| Nome de empresa ou instituição | "Alfa Soluções Ltda", "Hospital São Lucas", "Banco do Brasil" | Não é pessoa física. |
| Nome de rua, praça ou prédio | "Rua Castro Alves" | É `address` (com número) ou nada (sem número). |
| Telefone ou e-mail **de empresa** | "0800 123 4567", "SAC 4004-0001", "sac@loja.com.br" | Não identificam uma pessoa. *(decisão sugerida; mude aqui se preferir)* |
| Datas que não são nascimento | "consulta 15/12", "vence 10/01/2025" | Só `birth_date` é sensível. |
| Logradouro **sem** número | "moro na Rua das Flores" | O treino sempre tem logradouro + número. *(decisão sugerida)* |
| Fora dos 19 rótulos da v1 | cartão de crédito, passaporte, CTPS, matrícula, idade ("47 anos") | Fora do escopo da v1; o teste checa só que o modelo não os confunde com CPF ou CNH. |
| Cidade, bairro, estado | "Campinas", "Jardim Paulista", "SP" | Sozinhos não identificam uma pessoa. |

## Quando descartar o texto

Marque **descartar** se o texto:

- **não faz sentido**, ou usa o dado como se fosse o nome dele ("Meu 152.769.489-50 tá aqui, mas
  não encontro a 850 498 977 81", "Meu Dante Fonseca Carvalho era o…");
- **tem placeholder sobrando** (`{NOME_1}`) ou um valor claramente quebrado;
- **parece ter dado real** de alguém (na dúvida, descarte);
- **está cortado** no meio de forma que muda o sentido.

Erros pequenos de português ("portador" para uma mulher, uma vírgula estranha) **não** são motivo
para descartar: texto real também tem isso. O Label Studio não deixa editar o texto, só as
marcações.

## Dúvidas novas

Se aparecer um caso que este guia não cobre, decida, **anote a decisão aqui** e use a mesma regra
até o fim. Consistência vale mais que a "resposta certa": se você mudar a regra no texto 200,
volte aos anteriores.

| Caso | Decisão |
|---|---|
| | |
