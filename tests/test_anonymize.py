"""Anonimizador: tag, mask e fake (DV válido, mesmo formato, troca consistente)."""

from __future__ import annotations

import re

import pytest

from brgliner import Anonymizer, Span
from brgliner.anonymize import FEMALE_NAMES, MALE_NAMES
from brgliner.validators import checksum_valid


def spans_of(text: str, *items: tuple[str, str]) -> list[Span]:
    out = []
    for piece, label in items:
        start = text.index(piece)
        out.append(Span(start, start + len(piece), label, piece))
    return out


def last_maria(text: str) -> Span:
    start = text.rindex("Maria")
    return Span(start, start + 5, "person", "Maria")


TEXT = "Eu, Maria Souza, CPF 529.982.247-25, moro na Rua das Acácias, 120. Maria assina."
SPANS = spans_of(
    TEXT,
    ("Maria Souza", "person"),
    ("529.982.247-25", "cpf"),
    ("Rua das Acácias, 120", "address"),
) + [last_maria(TEXT)]


def test_fixture():
    assert all(TEXT[s.start : s.end] == s.text for s in SPANS)


def test_tag():
    assert Anonymizer("tag").apply(TEXT, SPANS) == (
        "Eu, [PERSON], CPF [CPF], moro na [ADDRESS]. [PERSON] assina."
    )


def test_mask_follows_government_pattern_for_cpf():
    out = Anonymizer("mask").apply(TEXT, SPANS)
    assert "CPF ***.982.247-**," in out
    assert out.startswith("Eu, ***** *****, ")
    text = "cpf 52998224725"
    assert (
        Anonymizer("mask").apply(text, spans_of(text, ("52998224725", "cpf"))) == "cpf ***982247**"
    )


def test_fake_is_valid_keeps_format_and_hides_original():
    out = Anonymizer("fake", seed=1).apply(TEXT, SPANS)
    for s in SPANS:
        assert s.text not in out
    fake_cpf = re.search(r"CPF (\S+),", out).group(1)
    assert re.fullmatch(r"\d{3}\.\d{3}\.\d{3}-\d{2}", fake_cpf)
    assert checksum_valid("cpf", fake_cpf)


def test_fake_is_consistent_inside_a_document():
    text = "O CPF 529.982.247-25 (sem máscara: 52998224725) é de Maria Souza. Maria confirma."
    spans = spans_of(
        text, ("529.982.247-25", "cpf"), ("52998224725", "cpf"), ("Maria Souza", "person")
    ) + [last_maria(text)]
    out = Anonymizer("fake", seed=3).apply(text, spans)
    masked, bare = re.search(r"CPF (\S+) \(sem máscara: (\d+)\)", out).groups()
    assert masked.replace(".", "").replace("-", "") == bare  # mesmo CPF, dois formatos
    full_name = re.search(r"é de (\w+ \w+)\.", out).group(1)
    alone = re.search(r"\. (\w+) confirma", out).group(1)
    assert full_name.split()[0] == alone  # "Maria Souza" … "Maria" → "Ana Lima" … "Ana"


def test_fake_with_seed_is_reproducible():
    assert Anonymizer("fake", seed=7).apply(TEXT, SPANS) == Anonymizer("fake", seed=7).apply(
        TEXT, SPANS
    )


@pytest.mark.parametrize(
    ("value", "label"),
    [
        ("123.456.789-09", "cpf"),
        ("11.222.333/0001-81", "cnpj"),
        ("12345678900", "cnh"),
        ("120.12345.67-8", "pis"),
        ("0043 5687 0906", "titulo_eleitor"),
        ("700 0000 0000 0005", "cns"),
        ("0000001-91.2024.8.26.0100", "processo_cnj"),
        ("01234567897", "renavam"),
    ],
)
def test_fake_documents_have_valid_dv_and_same_mask(value, label):
    text = f"doc {value} fim"
    out = Anonymizer("fake", seed=0).apply(text, spans_of(text, (value, label)))
    fake = out[4:-4]
    assert fake != value
    assert re.sub(r"\d", "#", fake) == re.sub(r"\d", "#", value)
    assert checksum_valid(label, fake) is True


@pytest.mark.parametrize(
    ("value", "label", "shape"),
    [
        ("ABC1D23", "placa", r"[A-Z]{3}\d[A-Z]\d{2}"),
        ("01310-100", "cep", r"\d{5}-\d{3}"),
        ("+55 11 91234-5678", "phone", r"\+55 \d{2} \d{5}-\d{4}"),
        ("joao.silva@gmail.com", "email", r"[a-z]+\.[a-z]+@exemplo\.com\.br"),
        ("joao.silva@gmail.com", "chave_pix", r"[a-z]+\.[a-z]+@exemplo\.com\.br"),
        ("10/03/1961", "birth_date", r"\d{2}/\d{2}/\d{4}"),
        ("3 de maio de 1961", "birth_date", r"\d{1,2} de [a-zç]+ de \d{4}"),
        ("OAB/SP 123.456", "oab", r"OAB/SP \d{3}\.\d{3}"),
    ],
)
def test_fake_keeps_the_shape(value, label, shape):
    text = f"x {value} y"
    out = Anonymizer("fake", seed=0).apply(text, spans_of(text, (value, label)))
    fake = out[2:-2]
    assert fake != value
    assert re.fullmatch(shape, fake), fake


def test_rejects_unknown_strategy_and_bad_spans():
    with pytest.raises(ValueError, match="estratégia"):
        Anonymizer("apagar")
    with pytest.raises(ValueError, match="sobrepostos"):
        Anonymizer().apply("abcdef", [Span(0, 3, "cpf", "abc"), Span(2, 5, "cpf", "cde")])
    with pytest.raises(ValueError, match="não corresponde"):
        Anonymizer().apply("abcdef", [Span(0, 3, "cpf", "xyz")])


def test_no_spans_returns_text_unchanged():
    assert Anonymizer("fake").apply("nada aqui", []) == "nada aqui"


def test_fake_name_never_reuses_a_real_name_part():
    text = "Ana Souza Lima e Silva"
    span = [Span(0, len(text), "person", text)]
    for seed in range(200):
        fake = Anonymizer("fake", seed=seed).apply(text, span)
        assert not {w.casefold() for w in fake.split()} & {"ana", "souza", "lima", "silva"}


def test_fake_person_keeps_gender_when_known():
    for real, pool in (("Pedro Alves", MALE_NAMES), ("Carla Rocha", FEMALE_NAMES)):
        for seed in range(20):
            text = f"sou {real}"
            fake = Anonymizer("fake", seed=seed).apply(text, spans_of(text, (real, "person")))
            assert fake.split()[1] in pool


def test_fake_address_never_reuses_the_real_street():
    text = "moro na Rua das Flores, 42"
    for seed in range(50):
        spans = spans_of(text, ("Rua das Flores, 42", "address"))
        fake = Anonymizer("fake", seed=seed).apply(text, spans)
        assert "Flores" not in fake
