"""O LLM local (via Ollama) escreve textos com placeholders; os geradores preenchem os valores.

O LLM nunca escreve um dado sensível: ele só decide *onde* cada dado aparece e *como* o texto em
volta fala dele ("inscrito no CPF sob o nº {CPF_1}", "meu cpf é {CPF_1}"). É esse contexto que o
GLiNER vai aprender a ler.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass

import ollama

from brgliner.labels import ALL_LABELS
from brgliner_data import negatives
from brgliner_data.generators import ValueGenerator, ascii_fold
from brgliner_data.negatives import DESCRIPTIONS as NEGATIVE_DESCRIPTIONS
from brgliner_data.negatives import NEGATIVES
from brgliner_data.placeholders import PLACEHOLDER

DESCRIPTIONS: dict[str, str] = {
    "person": "nome completo de uma pessoa",
    "cpf": "número de CPF",
    "cnpj": "número de CNPJ de uma empresa",
    "rg": "número de RG (carteira de identidade)",
    "cnh": "número de registro da CNH (carteira de motorista)",
    "pis": "número do PIS/PASEP/NIT",
    "titulo_eleitor": "número do título de eleitor",
    "cns": "número do Cartão Nacional de Saúde (cartão do SUS)",
    "processo_cnj": "número de um processo judicial",
    "oab": "inscrição de advogado na OAB, já com a sigla (ex.: o texto 'OAB/SP 123.456' inteiro)",
    "placa": "placa de um veículo",
    "renavam": "número do RENAVAM de um veículo",
    "chave_pix": "uma chave PIX",
    "conta_bancaria": "agência e conta juntas (ex.: o texto 'ag. 1234 c/c 5678-9' inteiro)",
    "cep": "CEP",
    "address": "logradouro e número (ex.: 'Rua das Flores, 42'), sem bairro, cidade nem CEP",
    "phone": "número de telefone",
    "email": "endereço de e-mail",
    "birth_date": "data de nascimento",
}
assert set(DESCRIPTIONS) == set(ALL_LABELS)


@dataclass(frozen=True, slots=True)
class Genre:
    name: str
    formal: bool
    labels: tuple[str, ...]  # rótulos que fazem sentido nesse tipo de texto


GENRES: tuple[Genre, ...] = (
    # formais
    Genre("contrato de locação residencial", True,
          ("person", "cpf", "rg", "address", "cep", "conta_bancaria", "chave_pix", "email")),
    Genre("petição inicial de uma ação de cobrança", True,
          ("person", "cpf", "rg", "cnpj", "address", "cep", "oab", "processo_cnj")),
    Genre("procuração particular", True,
          ("person", "cpf", "rg", "address", "cep", "birth_date", "oab")),
    Genre("boletim de ocorrência de furto de veículo", True,
          ("person", "cpf", "rg", "cnh", "placa", "renavam", "address", "phone")),
    Genre("contrato de compra e venda de veículo usado", True,
          ("person", "cpf", "rg", "cnh", "placa", "renavam", "address", "chave_pix")),
    Genre("ficha cadastral de cliente em um banco", True,
          ("person", "cpf", "rg", "birth_date", "address", "cep", "phone", "email",
           "conta_bancaria")),
    Genre("termo de rescisão de contrato de trabalho", True,
          ("person", "cpf", "pis", "cnpj", "conta_bancaria", "address", "birth_date")),
    Genre("atestado médico", True, ("person", "cpf", "cns", "birth_date")),
    Genre("requerimento a um órgão público", True,
          ("person", "cpf", "rg", "titulo_eleitor", "address", "cep", "phone", "email")),
    Genre("notificação extrajudicial de cobrança", True,
          ("person", "cpf", "cnpj", "address", "cep", "processo_cnj", "oab")),
    # informais
    Genre("conversa de WhatsApp entre dois amigos", False,
          ("person", "phone", "chave_pix", "address", "email", "cpf")),
    Genre("mensagem para o RH pedindo correção de cadastro", False,
          ("person", "cpf", "pis", "conta_bancaria", "phone", "email", "birth_date")),
    Genre("e-mail para o suporte de uma loja online", False,
          ("person", "cpf", "email", "phone", "address", "cep")),
    Genre("anúncio de venda de carro num grupo de Facebook", False,
          ("person", "phone", "placa", "renavam", "chave_pix")),
    Genre("transcrição de atendimento telefônico de um plano de saúde", False,
          ("person", "cpf", "cns", "birth_date", "phone", "address")),
    Genre("chat com atendente de banco", False,
          ("person", "cpf", "conta_bancaria", "chave_pix", "phone", "birth_date")),
)  # fmt: skip


NEGATIVE_GENRES: tuple[Genre, ...] = (
    Genre("e-mail de confirmação de pedido de uma loja online", False,
          ("PEDIDO", "VALOR", "DATA", "RASTREIO", "NOTA_FISCAL", "CHAVE_NFE")),
    Genre("aviso de atualização de rastreio de encomenda", False, ("RASTREIO", "DATA", "HORA")),
    Genre("lembrete de vencimento de boleto", False, ("BOLETO", "VALOR", "DATA", "PROTOCOLO")),
    Genre("resposta de SAC a uma reclamação", False, ("PROTOCOLO", "PEDIDO", "DATA", "HORA")),
    Genre("despacho em processo administrativo de órgão público", True,
          ("SEI", "DATA", "VALOR", "PROTOCOLO")),
    Genre("cláusula de contrato social de uma empresa", True, ("CNAE", "VALOR", "DATA")),
    Genre("chamado técnico de suporte de TI", False,
          ("NUMERO_SERIE", "PROTOCOLO", "DATA", "HORA")),
    Genre("nota de devolução de produto com defeito", False,
          ("NOTA_FISCAL", "CODIGO_BARRAS", "NUMERO_SERIE", "VALOR", "PEDIDO")),
)  # fmt: skip


def _tone(genre: Genre) -> str:
    if genre.formal:
        return "formal, como um documento de verdade"
    return (
        "informal, do jeito que as pessoas escrevem no celular (abreviações e pontuação "
        "imperfeita são bem-vindas)"
    )


def _negative_list(names: list[str] | None = None) -> str:
    names = names or list(NEGATIVE_DESCRIPTIONS)
    return "\n".join(f"   - {{{name}_1}}: {NEGATIVE_DESCRIPTIONS[name]}" for name in names)


_COMMON_RULES = """\
   Fora dessas listas, não crie placeholder: o que não é dado pessoal (prazos, nomes de empresas,
   cidades, bairros) você escreve por extenso, inventando à vontade. Uma empresa nunca é
   {{PERSON_1}}. Errado: "em {{CIDADE_1}}", "a empresa {{EMPRESA_1}}". Certo: "em Campinas",
   "a empresa Alfa Logística".
4. O placeholder é o próprio VALOR do dado, não o nome dele. Certo: "meu CPF é {{CPF_1}}",
   "pedido {{PEDIDO_1}}". Errado: "qual o seu {{CPF_1}}?", "atualizar meu {{PIS_1}}".
5. Separe o placeholder das palavras vizinhas com espaço ou pontuação: "CPF {{CPF_1}}", nunca
   "CPF{{CPF_1}}".
6. Entre 40 e 120 palavras. Responda só com o texto: sem título, sem comentários, sem markdown."""


def build_prompt(
    genre: Genre, rng: random.Random, labels: list[str] | None = None
) -> tuple[str, list[str]]:
    """Prompt pedindo um texto do gênero com dados pessoais em placeholders.

    Sem `labels`, sorteia de 2 a 5 rótulos do gênero (a montagem do dataset passa os rótulos
    escolhidos, para equilibrar os raros). Devolve (prompt, rótulos pedidos).
    """
    if labels is None:
        k = min(len(genre.labels), rng.randint(2, 5))
        labels = rng.sample(genre.labels, k)
        if "person" in genre.labels and "person" not in labels and rng.random() < 0.8:
            labels[0] = "person"
    required = "\n".join(f"   - {{{label.upper()}_1}}: {DESCRIPTIONS[label]}" for label in labels)
    allowed = ", ".join(f"{{{label.upper()}_1}}" for label in ALL_LABELS)
    # Uma lista longa de placeholders "liberados" faz o LLM inventar outros; por isso só alguns
    # negativos, e em 60% dos prompts.
    negatives = "3. Não use outros placeholders.\n"
    if rng.random() < 0.6:
        names = rng.sample(list(NEGATIVE_DESCRIPTIONS), 3)
        negatives = (
            "3. Estes números NÃO são dados pessoais e têm placeholder próprio; use se combinarem\n"
            f"   com o texto:\n{_negative_list(names)}\n"
        )
    tone = _tone(genre)
    prompt = f"""Escreva um(a) {genre.name} realista, em português do Brasil, num tom {tone}.

Regras:
1. Dados pessoais aparecem como placeholder: o tipo em maiúsculas + número, como {{CPF_1}}.
   Nunca escreva nome de pessoa, número de documento, endereço, telefone ou e-mail por extenso.
   Use obrigatoriamente estes placeholders:
{required}
2. Os tipos de dado pessoal são só estes: {allowed}. Para outra pessoa ou outro documento do mesmo
   tipo, troque o 1 por 2, 3… ({{PERSON_2}}, {{CPF_2}}); repita o mesmo placeholder quando for o
   mesmo dado. Varie a forma de citar os documentos ("CPF nº", "inscrito no CPF sob o número",
   "meu cpf é") e às vezes cite o dado sem dizer o tipo, deixando o contexto deixar claro.
{negatives}{_COMMON_RULES.format()}"""
    return prompt, labels


def build_negative_prompt(genre: Genre, rng: random.Random) -> tuple[str, list[str]]:
    """Prompt para um negativo difícil: texto cheio de números, mas sem nenhum dado pessoal."""
    names = rng.sample(genre.labels, min(len(genre.labels), rng.randint(2, 4)))
    required = "\n".join(f"   - {{{name}_1}}: {NEGATIVE_DESCRIPTIONS[name]}" for name in names)
    tone = _tone(genre)
    prompt = f"""Escreva um(a) {genre.name} realista, em português do Brasil, num tom {tone}.

Regras:
1. O texto NÃO tem nenhum dado pessoal: nenhum nome de pessoa (use "o cliente", "a atendente",
   "o servidor responsável"), CPF, RG, telefone, e-mail ou endereço.
2. Use obrigatoriamente estes placeholders, que são números comuns (não pessoais):
{required}
3. Você também pode usar estes, se combinarem com o texto:
{_negative_list()}
{_COMMON_RULES.format()}"""
    return prompt, [name.lower() for name in names]


@dataclass(frozen=True, slots=True)
class LLMOutput:
    text: str
    seconds: float
    tokens: int

    @property
    def tokens_per_second(self) -> float:
        return self.tokens / self.seconds if self.seconds else 0.0


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```\w*\n?|\n?```$")


def clean(text: str) -> str:
    """Tira raciocínio (<think>), cercas de markdown e espaços das pontas."""
    return _FENCE.sub("", _THINK.sub("", text).strip()).strip()


def generate(model: str, prompt: str, *, seed: int, temperature: float = 0.8) -> LLMOutput:
    """Uma geração no Ollama local. `think=False` desliga o "modo raciocínio" do qwen3."""
    options = {"seed": seed, "temperature": temperature, "num_predict": 600}
    messages = [{"role": "user", "content": prompt}]
    start = time.perf_counter()
    try:
        response = ollama.chat(model=model, messages=messages, think=False, options=options)
    except ollama.ResponseError as error:  # modelos sem modo raciocínio recusam o parâmetro
        if "think" not in str(error).lower():
            raise
        response = ollama.chat(model=model, messages=messages, options=options)
    seconds = time.perf_counter() - start
    return LLMOutput(clean(response.message.content), seconds, response.eval_count or 0)


# --- Resgate de placeholders não sensíveis -------------------------------------------------------
# Mesmo com a regra 3, o LLM às vezes cria {DATA_1} ou {VALOR_1}. Esses viram um valor por extenso
# (sem rótulo). Qualquer outro placeholder desconhecido fica onde está e reprova o texto.
_ANY_BRACES = re.compile(r"\{([^{}]+)\}")
_SENSITIVE_HINT = re.compile(
    r"NASC|BIRTH|NOME|NAME|CPF|(?<![A-Z])RG(?![A-Z])|DOC|TEL|FONE|MAIL|ENDERE|RESPONS|ATENDENTE|CLIENTE|RUA|PACIENTE"
)


CITIES = (
    "São Paulo", "Rio de Janeiro", "Belo Horizonte", "Salvador", "Fortaleza", "Recife", "Curitiba",
    "Porto Alegre", "Manaus", "Belém", "Goiânia", "Brasília", "Campinas", "Florianópolis",
    "Vitória", "Natal", "João Pessoa", "Maceió", "Teresina", "São Luís", "Cuiabá", "Campo Grande",
    "Londrina", "Ribeirão Preto", "Uberlândia", "Joinville", "Santos", "Niterói", "Sorocaba",
)  # fmt: skip


_VARAS = ("Cível", "Criminal", "do Trabalho", "de Família", "da Fazenda Pública", "Federal")
_CARS = ("Fiat Argo", "VW Gol", "Chevrolet Onix", "Hyundai HB20", "Toyota Corolla", "Honda Civic",
         "Renault Kwid", "Jeep Renegade", "Fiat Strada", "VW Polo")  # fmt: skip
_ORGS = ("Hospital Santa Luzia", "Clínica Vida Plena", "Prefeitura Municipal", "Banco do Brasil",
         "Caixa Econômica Federal", "INSS", "Receita Federal", "Detran", "Escola Estadual Rui "
         "Barbosa", "Universidade Federal", "Hospital São Lucas", "Defensoria Pública")  # fmt: skip

_FILLERS = (
    (re.compile(r"DATA|DATE|^DIA|DAY"), negatives.data),
    (re.compile(r"VALOR|VALUE|PRECO|QUANTIA|MONTANTE"), negatives.valor),
    (re.compile(r"HORA|TIME"), negatives.hora),
    (re.compile(r"CIDADE|CITY|MUNICIPIO"), lambda g: g.rng.choice(CITIES)),
    (re.compile(r"BAIRRO"), lambda g: g.fake.bairro()),
    (re.compile(r"ESTADO|^UF"), lambda g: g.fake.estado_sigla()),
    (re.compile(r"EMPRESA|COMPANY|RAZAO|LOJA"), lambda g: g.fake.company()),
    (re.compile(r"NUMERO_D|QTD|QUANTIDADE"), lambda g: str(g.rng.choice((2, 3, 5, 10, 15, 30)))),
    (re.compile(r"PRAZO"), lambda g: f"{g.rng.choice((5, 10, 15, 30, 60, 90))} dias"),
    (re.compile(r"^ANO"), lambda g: str(g.rng.randint(2015, 2026))),
    (re.compile(r"VARA|JUIZ"), lambda g: f"{g.rng.randint(1, 12)}ª Vara {g.rng.choice(_VARAS)}"),
    (re.compile(r"MARCA|MODELO|VEICULO"), lambda g: g.rng.choice(_CARS)),
    (re.compile(r"INSTITUI|CLINICA|HOSPITAL|ORGAO|ESCOLA|BANCO"), lambda g: g.rng.choice(_ORGS)),
)


def fill_non_sensitive(template: str, generator: ValueGenerator) -> str:
    """Troca {DATA_1}, {VALOR_1}, {CIDADE_1}… por valores por extenso; o resto fica intacto."""

    def replace(match: re.Match[str]) -> str:
        ours = PLACEHOLDER.fullmatch(match.group(0))
        if ours and (ours.group(1).lower() in ALL_LABELS or ours.group(1) in NEGATIVES):
            return match.group(0)  # um placeholder nosso: quem preenche é o fill()
        name = "_".join(ascii_fold(part) for part in match.group(1).split("_")).upper()
        if _SENSITIVE_HINT.search(name):
            return match.group(0)
        for pattern, make in _FILLERS:
            if pattern.search(name):
                return make(generator)
        return match.group(0)

    # "R$ {VALOR_1}" viraria "R$ R$ 1.500,00"
    return re.sub(r"R\$\s*R\$", "R$", _ANY_BRACES.sub(replace, template))
