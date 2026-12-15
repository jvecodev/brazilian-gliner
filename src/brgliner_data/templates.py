"""Templates escritos à mão (~35% dos dados): o que o LLM raramente produz bem ou com variedade.

Três famílias, todas com partes sorteadas para não repetir o mesmo texto:

- **qualificação**: o parágrafo jurídico "FULANO, brasileiro, casado, portador do RG…";
- **formulário**: "Nome: … / CPF: … / Tel.: …", às vezes com campos negativos misturados;
- **frases**: frases curtas, formais e informais, inclusive com contexto implícito.

Concordância de gênero: "[o|a]" vira "o" ou "a" conforme o gênero sorteado para {PERSON_1}
("brasileir[o|a]" → "brasileira"), e o mesmo gênero vai para o `fill()`.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from brgliner_data.llm import CITIES
from brgliner_data.negatives import DESCRIPTIONS as NEGATIVE_DESCRIPTIONS

UFS = ("SP", "RJ", "MG", "RS", "PR", "SC", "BA", "PE", "CE", "GO", "DF", "ES", "PA", "AM")


@dataclass(frozen=True, slots=True)
class Template:
    text: str
    genders: dict[str, str] = field(default_factory=dict)  # {"PERSON_1": "f"}
    family: str = ""


_INFLECTION = re.compile(r"\[([^|\]]*)\|([^|\]]*)\]")


def inflect(text: str, gender: str) -> str:
    """'brasileir[o|a]' → 'brasileiro' (m) ou 'brasileira' (f)."""
    return _INFLECTION.sub(lambda m: m.group(1) if gender == "m" else m.group(2), text)


# --- Qualificação jurídica -----------------------------------------------------------------------

CIVIL_STATUS = ("solteir[o|a]", "casad[o|a]", "divorciad[o|a]", "viúv[o|a]", "em união estável")
PROFESSIONS = (
    "engenheir[o|a] civil", "professor[|a]", "comerciante", "autônom[o|a]", "aposentad[o|a]",
    "motorista", "enfermeir[o|a]", "analista de sistemas", "vendedor[|a]", "médic[o|a]",
    "estudante", "empresári[o|a]", "advogad[o|a]", "contador[|a]", "servidor[|a] públic[o|a]",
)  # fmt: skip

# Cada documento, do jeito que aparece numa qualificação.
QUALIFICATION_DOCS: dict[str, tuple[str, ...]] = {
    "cpf": ("inscrit[o|a] no CPF sob o nº {CPF_1}", "inscrit[o|a] no CPF/MF sob o nº {CPF_1}",
            "CPF nº {CPF_1}", "portador[|a] do CPF {CPF_1}"),
    "rg": ("portador[|a] da cédula de identidade RG nº {RG_1} SSP/{UF}", "RG nº {RG_1}",
           "RG {RG_1} - SSP/{UF}", "carteira de identidade nº {RG_1}"),
    "cnh": ("CNH nº {CNH_1}", "habilitad[o|a] sob o registro nº {CNH_1}",
            "portador[|a] da CNH {CNH_1}"),
    "pis": ("PIS/PASEP nº {PIS_1}", "inscrit[o|a] no PIS sob o nº {PIS_1}", "NIT {PIS_1}"),
    "titulo_eleitor": ("título de eleitor nº {TITULO_ELEITOR_1}",),
    "cns": ("Cartão Nacional de Saúde nº {CNS_1}", "CNS {CNS_1}"),
    "birth_date": ("nascid[o|a] em {BIRTH_DATE_1}", "data de nascimento {BIRTH_DATE_1}"),
    "email": ("e-mail {EMAIL_1}", "endereço eletrônico {EMAIL_1}"),
    "phone": ("telefone {PHONE_1}", "celular {PHONE_1}", "tel. {PHONE_1}"),
}  # fmt: skip


def doc_phrase(doc: str, gender: str, rng: random.Random) -> str:
    """Um jeito de citar o documento, já flexionado e com a UF sorteada ("RG nº {RG_1} SSP/MG")."""
    phrase = inflect(rng.choice(QUALIFICATION_DOCS[doc]), gender)
    return phrase.replace("{UF}", rng.choice(UFS))


RESIDENCE = (
    "residente e domiciliad[o|a] na {ADDRESS_1}",
    "com endereço na {ADDRESS_1}",
    "residente na {ADDRESS_1}",
)

QUALIFICATION_OPENINGS = (
    "OUTORGANTE: {Q}.",
    "LOCADOR[|A]: {Q}.",
    "LOCATÁRI[O|A]: {Q}.",
    "CONTRATANTE: {Q}.",
    "Pelo presente instrumento particular, {Q}, doravante denominad[o|a] VENDEDOR[|A], e",
    "{Q}, vem, respeitosamente, à presença de Vossa Excelência, por seu advogado infra-assinado "
    "({OAB_1}), propor a presente AÇÃO DE COBRANÇA.",
    "EXEQUENTE: {Q}.",
    "Compareceu a este cartório {Q}, que declarou, sob as penas da lei, ser verdade o que segue.",
    "{Q}, doravante denominad[o|a] CONTRATAD[O|A], firma o presente termo.",
)


def qualification(rng: random.Random) -> Template:
    gender = rng.choice("mf")
    docs = rng.sample(list(QUALIFICATION_DOCS), rng.randint(1, 4))
    if "cpf" not in docs and rng.random() < 0.7:
        docs.insert(0, "cpf")
    parts = ["{PERSON_1}", "brasileir[o|a]"]
    if rng.random() < 0.8:
        parts.append(rng.choice(CIVIL_STATUS))
    if rng.random() < 0.7:
        parts.append(rng.choice(PROFESSIONS))
    parts += [rng.choice(QUALIFICATION_DOCS[doc]) for doc in docs]
    if rng.random() < 0.85:
        residence = rng.choice(RESIDENCE)
        city = f"{rng.choice(CITIES)}/{rng.choice(UFS)}"
        residence += rng.choice((f", {city}", f", em {city}", ""))
        if rng.random() < 0.6:
            residence += ", CEP {CEP_1}"
        parts.append(residence)
    q = ", ".join(parts)
    text = rng.choice(QUALIFICATION_OPENINGS).replace("{Q}", q)
    text = text.replace("{UF}", rng.choice(UFS))
    return Template(inflect(text, gender), {"PERSON_1": gender}, "qualificação")


# --- Formulários ---------------------------------------------------------------------------------

FIELD_NAMES: dict[str, tuple[str, ...]] = {
    "person": ("Nome", "Nome completo", "NOME", "Cliente", "Titular", "Requerente", "Paciente",
               "Segurado(a)", "Responsável"),
    "cpf": ("CPF", "C.P.F.", "Nº do CPF", "CPF/MF", "cpf"),
    "cnpj": ("CNPJ", "C.N.P.J.", "CNPJ/MF", "CNPJ da empresa"),
    "rg": ("RG", "R.G.", "Identidade", "Carteira de identidade", "Doc. identidade"),
    "cnh": ("CNH", "Nº da CNH", "Registro CNH", "Habilitação", "Nº registro habilitação"),
    "pis": ("PIS", "PIS/PASEP", "NIT", "Nº PIS", "NIS"),
    "titulo_eleitor": ("Título de eleitor", "Título eleitoral", "Nº do título"),
    "cns": ("CNS", "Cartão SUS", "Cartão Nacional de Saúde", "Nº cartão SUS"),
    "processo_cnj": ("Processo", "Processo nº", "Autos nº", "Nº do processo"),
    "oab": ("Inscrição", "Advogado responsável", "Registro profissional"),
    "placa": ("Placa", "Placa do veículo", "PLACA"),
    "renavam": ("RENAVAM", "Renavam", "Cód. RENAVAM"),
    "chave_pix": ("Chave PIX", "Pix", "Chave pix para pagamento"),
    "conta_bancaria": ("Dados bancários", "Conta para depósito", "Dados para crédito"),
    "cep": ("CEP", "C.E.P."),
    "address": ("Endereço", "End.", "Logradouro", "Endereço residencial"),
    "phone": ("Telefone", "Tel.", "Celular", "Cel.", "WhatsApp", "Fone", "Contato"),
    "email": ("E-mail", "Email", "e-mail", "Correio eletrônico"),
    "birth_date": ("Data de nascimento", "Nascimento", "Data nasc.", "Nasc.", "DN"),
}  # fmt: skip

NEGATIVE_FIELD_NAMES: dict[str, tuple[str, ...]] = {
    "PROTOCOLO": ("Protocolo", "Nº protocolo"),
    "PEDIDO": ("Pedido", "Nº do pedido", "Pedido nº"),
    "NOTA_FISCAL": ("NF", "Nota fiscal", "NF-e nº"),
    "CHAVE_NFE": ("Chave de acesso",),
    "RASTREIO": ("Rastreio", "Código de rastreamento"),
    "BOLETO": ("Linha digitável",),
    "VALOR": ("Valor", "Total", "Valor total"),
    "DATA": ("Data", "Data do atendimento", "Emissão", "Vencimento"),
    "HORA": ("Horário", "Hora"),
    "CNAE": ("CNAE", "Atividade (CNAE)"),
    "SEI": ("Processo SEI", "Processo administrativo"),
    "CODIGO_BARRAS": ("EAN", "Código de barras"),
    "NUMERO_SERIE": ("Nº de série", "Serial"),
}

FORM_HEADERS = ("FICHA CADASTRAL", "DADOS DO CLIENTE", "Cadastro de paciente", "Dados do segurado",
                "CADASTRO", "Ficha de atendimento", "Dados pessoais", "")  # fmt: skip


def form(rng: random.Random, *, negative_only: bool = False) -> Template:
    """Formulário com campos sorteados; `negative_only` gera um sem nenhum dado pessoal."""
    fields: list[tuple[str, str]] = []
    if not negative_only:
        labels = rng.sample([la for la in FIELD_NAMES if la != "person"], rng.randint(1, 5))
        if rng.random() < 0.85:
            labels.insert(0, "person")
        fields += [(rng.choice(FIELD_NAMES[la]), f"{{{la.upper()}_1}}") for la in labels]
    n_negative = rng.randint(2, 5) if negative_only else rng.choice((0, 0, 1, 2))
    for name in rng.sample(list(NEGATIVE_FIELD_NAMES), n_negative):
        fields.append((rng.choice(NEGATIVE_FIELD_NAMES[name]), f"{{{name}_1}}"))
    if rng.random() < 0.3:
        rng.shuffle(fields)

    sep = rng.choice((": ", ": ", " - ", ": ", " = "))
    joiner = rng.choice(("\n", "\n", "\n", " | ", "; ", " / "))
    body = joiner.join(f"{name}{sep}{value}" for name, value in fields)
    header = "" if negative_only else rng.choice(FORM_HEADERS)
    if negative_only:
        header = rng.choice(("RESUMO DO PEDIDO", "Comprovante", "Dados do atendimento", ""))
    text = f"{header}\n{body}" if header else body
    return Template(text, {}, "formulário negativo" if negative_only else "formulário")


# --- Frases escritas à mão ---------------------------------------------------------------------
# Cada frase usa [o|a] para concordar com {PERSON_1}. Algumas não dizem o tipo do documento:
# o contexto ("carteira de motorista", "documento do carro") é que deixa claro.

SENTENCES: tuple[str, ...] = (
    # formais
    "Declaro, para os devidos fins, que {PERSON_1}, CPF {CPF_1}, é meu/minha dependente.",
    "Certifico que {PERSON_1}, portador[|a] do RG {RG_1}, compareceu a esta repartição em "
    "{DATA_1}.",
    "Fica [o|a] Sr[.|a.] {PERSON_1} intimad[o|a] a comparecer à audiência dos autos nº "
    "{PROCESSO_CNJ_1}.",
    "O veículo de placa {PLACA_1}, RENAVAM {RENAVAM_1}, encontra-se registrado em nome de "
    "{PERSON_1}.",
    "A empresa inscrita no CNPJ sob o nº {CNPJ_1} declara que {PERSON_1} prestou serviços entre "
    "{DATA_1} e {DATA_2}.",
    "Solicito a transferência do valor de R$ {VALOR_1} para a {CONTA_BANCARIA_1}, de "
    "titularidade de {PERSON_1}.",
    "Atesto, para fins de afastamento, que [o|a] paciente {PERSON_1}, CNS {CNS_1}, esteve sob meus "
    "cuidados nesta data.",
    "Nomeio como procurador[|a] {PERSON_2}, inscrit[o|a] no CPF sob o nº {CPF_2}.",
    "Recebi de {PERSON_1} a importância de {VALOR_1}, referente ao aluguel do imóvel situado na "
    "{ADDRESS_1}.",
    "O requerente, {PERSON_1}, nascid[o|a] em {BIRTH_DATE_1}, solicita a segunda via do título "
    "eleitoral nº {TITULO_ELEITOR_1}.",
    "Assina a presente {PERSON_1}, advogad[o|a] inscrit[o|a] na {OAB_1}.",
    "Conforme o protocolo {PROTOCOLO_1}, o benefício de {PERSON_1} (NIT {PIS_1}) foi concedido.",
    "Notificamos [o|a] Sr[.|a.] {PERSON_1}, residente na {ADDRESS_1}, CEP {CEP_1}, acerca do "
    "débito.",
    "Comunicamos que o cadastro de {PERSON_1} foi atualizado com o novo e-mail {EMAIL_1}.",
    "Em caso de dúvidas, entre em contato com {PERSON_1} pelo telefone {PHONE_1}.",
    "A carteira de habilitação de nº {CNH_1}, em nome de {PERSON_1}, venceu em {DATA_1}.",
    "O pagamento poderá ser feito via PIX, chave {CHAVE_PIX_1}, até {DATA_1}.",
    "{PERSON_1}, filh[o|a] de {PERSON_2} e {PERSON_3}, nasceu em {BIRTH_DATE_1}.",
    "Consta em nossos registros o número de inscrição no PIS {PIS_1} para [o|a] colaborador[|a] "
    "{PERSON_1}.",
    "O imóvel localizado na {ADDRESS_1}, CEP {CEP_1}, foi vistoriado em {DATA_1}.",
    # nascimento ao lado de outras datas: só o contexto diz qual é qual (v2)
    "{PERSON_1}, nascid[o|a] em {BIRTH_DATE_1}, foi admitid[o|a] em {DATA_1} e desligad[o|a] em "
    "{DATA_2}.",
    "Certidão emitida em {DATA_1}: {PERSON_1}, nascid[o|a] em {BIRTH_DATE_1}, filh[o|a] de "
    "{PERSON_2}.",
    "Informamos que [o|a] paciente {PERSON_1}, data de nascimento {BIRTH_DATE_1}, foi "
    "internad[o|a] em {DATA_1} e recebeu alta em {DATA_2}.",
    "Contrato firmado em {DATA_1} com {PERSON_1}, nascid[o|a] em {BIRTH_DATE_1}, CPF {CPF_1}.",
    # informais
    "oi, meu cpf é {CPF_1}, pode conferir pra mim?",
    "me passa teu pix? o meu é {CHAVE_PIX_1}",
    "anota aí meu cel: {PHONE_1}",
    "manda o comprovante pro meu email {EMAIL_1} por favor",
    "o número da minha carteira de motorista é {CNH_1}, tá na foto que mandei",
    "o documento do carro tá aqui: renavam {RENAVAM_1}, placa {PLACA_1}",
    "boa tarde! sou [o|a] {PERSON_1}, queria saber do meu pedido {PEDIDO_1}",
    "meu número do cartão do sus é {CNS_1}, a moça do posto pediu",
    "fala com [o|a] {PERSON_1} no zap {PHONE_1}, el[e|a] resolve",
    "pode depositar na {CONTA_BANCARIA_1}, tá no nome da minha mãe, {PERSON_2}",
    "meu rg é {RG_1} e o cpf {CPF_1}, precisa de mais alguma coisa?",
    "eu moro na {ADDRESS_1}, perto da padaria, cep {CEP_1}",
    "minha data de nascimento é {BIRTH_DATE_1}, o sistema tá dizendo que é outra",
    "o PIS que aparece no meu holerite é {PIS_1}, tá certo?",
    "alguém achou um documento no nome de {PERSON_1}? CPF {CPF_1}",
    "vendo carro, placa final {PLACA_1}, documento ok. chama no {PHONE_1}",
    "oi {PERSON_1}! o boleto vence {DATA_1}, valor {VALOR_1}. se preferir faz pix na chave "
    "{CHAVE_PIX_1}",
    "galera, o email d[o|a] {PERSON_1} mudou, agora é {EMAIL_1}",
    "o advogado é o dr. {PERSON_2}, {OAB_1}, qualquer coisa liga pra ele",
    "o cnpj da loja é {CNPJ_1}, pode emitir a nota com ele",
    "o aniversário d[o|a] {PERSON_1} é {BIRTH_DATE_1}, mas a festa vai ser {DATA_1}",
    "nasci em {BIRTH_DATE_1} e me formei em {DATA_1}, quer mais o quê kkk",
)  # fmt: skip

NEGATIVE_SENTENCES: tuple[str, ...] = (
    "Seu pedido {PEDIDO_1} foi enviado! Código de rastreio: {RASTREIO_1}.",
    "O protocolo do seu atendimento é {PROTOCOLO_1}. Guarde este número.",
    "Nota fiscal nº {NOTA_FISCAL_1} emitida em {DATA_1}, no valor de {VALOR_1}.",
    "Chave de acesso da NF-e: {CHAVE_NFE_1}",
    "Pague até {DATA_1} usando a linha digitável {BOLETO_1}.",
    "Processo SEI {SEI_1}: encaminhe-se à unidade competente para análise.",
    "Atividade principal: CNAE {CNAE_1}. Capital social de {VALOR_1}.",
    "O equipamento de série {NUMERO_SERIE_1} foi enviado para a assistência em {DATA_1}.",
    "Produto com código de barras {CODIGO_BARRAS_1} fora de estoque até {DATA_1}.",
    "oi, meu pedido {PEDIDO_1} ainda não chegou, o rastreio {RASTREIO_1} tá parado desde {DATA_1}",
    "a reunião foi remarcada para {DATA_1} às {HORA_1}",
    "o chamado {PROTOCOLO_1} continua aberto, o técnico vem {DATA_1} às {HORA_1}",
    "Conforme a Lei nº 13.709/2018, o prazo para resposta é de 15 dias, contados de {DATA_1}.",
    "Valor total do pedido {PEDIDO_1}: {VALOR_1}, em 3 parcelas sem juros.",
    "Devolução autorizada: NF {NOTA_FISCAL_1}, pedido {PEDIDO_1}, crédito de {VALOR_1}.",
    # datas de qualquer época que não são nascimento (v2)
    "A empresa foi fundada em {DATA_1} e o estatuto foi registrado em {DATA_2}.",
    "Ata da assembleia realizada em {DATA_1}, aprovada por unanimidade.",
    "O prédio foi construído em {DATA_1} e reformado em {DATA_2}.",
    "a escritura foi lavrada em {DATA_1}, no cartório do centro",
    "Vistoria do imóvel realizada no dia {DATA_1}, sem pendências.",
)


def sentence(rng: random.Random) -> Template:
    gender = rng.choice("mf")
    return Template(inflect(rng.choice(SENTENCES), gender), {"PERSON_1": gender}, "frase")


def negative_sentence(rng: random.Random) -> Template:
    return Template(rng.choice(NEGATIVE_SENTENCES), {}, "frase negativa")


def positive_template(rng: random.Random) -> Template:
    """Um template com dados pessoais: qualificação, formulário ou frase."""
    family = rng.choices((qualification, form, sentence), weights=(3, 3, 4))[0]
    return family(rng)


def negative_template(rng: random.Random) -> Template:
    """Um template sem nenhum dado pessoal (negativo difícil)."""
    if rng.random() < 0.5:
        return form(rng, negative_only=True)
    return negative_sentence(rng)


assert set(NEGATIVE_FIELD_NAMES) == set(NEGATIVE_DESCRIPTIONS)
