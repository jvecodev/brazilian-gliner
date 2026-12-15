"""Fusão regex + modelo: os casos da tabela do README e os erros vistos na v1. Sem GPU: o
"modelo" aqui é só uma lista de spans escrita à mão."""

from __future__ import annotations

from brgliner.fusion import fuse
from brgliner.spans import Span


def model(text: str, *items: tuple[str, str, float]) -> list[Span]:
    """Spans do modelo a partir de (trecho, rótulo, confiança); o trecho é achado no texto."""
    spans = []
    for piece, label, score in items:
        start = text.index(piece)
        spans.append(Span(start, start + len(piece), label, piece, score))
    return spans


def labels(spans: list[Span]) -> list[tuple[str, str]]:
    return [(s.label, s.text) for s in spans]


# --- Tabela do README ---------------------------------------------------------------------------


def test_readme_person_and_cpf():  # 4a + 4c
    text = "Maria, cpf 12345678909"
    out = fuse(text, model(text, ("Maria", "person", 0.9), ("12345678909", "cpf", 0.8)))
    assert labels(out) == [("person", "Maria"), ("cpf", "12345678909")]
    assert out[1].checksum_valid is True


def test_readme_model_label_with_regex_borders():  # 4c
    text = "CNH nº 12345678900"
    out = fuse(text, model(text, ("2345678900", "cnh", 0.8)))  # o modelo errou a borda
    assert labels(out) == [("cnh", "12345678900")]
    assert out[0].score == 0.8


def test_readme_typo_keeps_label_and_flags_dv():  # 4c com DV errado e palavra-chave
    text = "meu CPF é 123.456.789-00"
    out = fuse(text, model(text, ("123.456.789-00", "cpf", 0.9)))
    assert labels(out) == [("cpf", "123.456.789-00")]
    assert out[0].checksum_valid is False


def test_readme_regex_alone_is_kept():  # 4a: prioridade em recall
    text = "Pedido 123.456.789-09"
    assert labels(fuse(text, [])) == [("cpf", "123.456.789-09")]


def test_readme_model_alone_is_kept():  # 4a
    text = "Rua Augusta, 1500"
    assert labels(fuse(text, model(text, ("Rua Augusta, 1500", "address", 0.9)))) == [
        ("address", "Rua Augusta, 1500")
    ]


# --- Erros da v1 ----------------------------------------------------------------------------------


def test_dv_corrects_model_confusing_cnh_with_cpf():  # 4c: só o DV da CNH fecha
    text = "o número é 66048764770, confere?"
    out = fuse(text, model(text, ("66048764770", "cpf", 0.7)))
    assert labels(out) == [("cnh", "66048764770")]
    assert out[0].checksum_valid is True


def test_keyword_of_model_label_beats_other_dv():  # CPF com erro de digitação, dito como CPF
    text = "CPF: 66048764770"
    assert labels(fuse(text, model(text, ("66048764770", "cpf", 0.7)))) == [("cpf", "66048764770")]


def test_valid_regex_wins_when_model_label_is_not_a_candidate():  # 4d: CNS dito como título
    text = "cartão 700000000000005 do paciente"
    out = fuse(text, model(text, ("700000000000005", "titulo_eleitor", 0.8)))
    assert labels(out) == [("cns", "700000000000005")]


def test_model_wins_when_regex_has_no_dv():  # 4d: o contexto do modelo vale mais
    text = "Rua das Flores, 42, CEP 01310-100"
    out = fuse(text, model(text, ("Rua das Flores, 42, CEP 01310-100", "address", 0.9)))
    assert labels(out) == [("address", "Rua das Flores, 42, CEP 01310-100")]


def test_pix_is_a_role_not_a_format():  # 4b
    text = "faz o pix pra chave joao.silva@gmail.com hoje"
    out = fuse(text, model(text, ("joao.silva@gmail.com", "chave_pix", 0.8)))
    assert labels(out) == [("chave_pix", "joao.silva@gmail.com")]

    text = "chave pix 529.982.247-25"
    assert labels(fuse(text, model(text, ("529.982.247-25", "chave_pix", 0.8)))) == [
        ("chave_pix", "529.982.247-25")
    ]


# --- Mecânica -------------------------------------------------------------------------------------


def test_model_overlaps_keep_highest_confidence():
    text = "número 12345678909"
    out = fuse(text, model(text, ("12345678909", "cnh", 0.6), ("12345678909", "cpf", 0.9)))
    assert labels(out) == [("cpf", "12345678909")]


def test_regex_only_labels_survive():
    text = "Autos nº 0000001-91.2024.8.26.0100, autor Maria Souza"
    out = fuse(text, model(text, ("Maria Souza", "person", 0.9)))
    assert [s.label for s in out] == ["processo_cnj", "person"]


def test_model_only_ids_get_checksum():
    text = "documento 529982247 25"  # formato que a regex não pega
    out = fuse(text, model(text, ("529982247 25", "cpf", 0.8)))
    assert out[0].checksum_valid is not None


def test_output_is_sorted_and_without_overlaps():
    text = "Maria Souza, CPF 529.982.247-25, tel (11) 91234-5678, mora na Rua A, 10."
    out = fuse(
        text,
        model(
            text,
            ("Maria Souza", "person", 0.9),
            ("529.982.247-25", "cpf", 0.9),
            ("91234-5678", "phone", 0.7),
            ("Rua A, 10", "address", 0.8),
        ),
    )
    assert [s.start for s in out] == sorted(s.start for s in out)
    assert not any(a.overlaps(b) for a, b in zip(out, out[1:], strict=False))
    assert all(text[s.start : s.end] == s.text for s in out)
    assert ("phone", "(11) 91234-5678") in labels(out)  # bordas da regex


def test_weak_dv_does_not_overrule_the_model():  # PIS tem 1 dígito de DV: passa 1 vez em 11
    text = "me liga 43932105444 amanhã"
    out = fuse(text, model(text, ("43932105444", "phone", 0.8)))
    assert labels(out) == [("phone", "43932105444")]
